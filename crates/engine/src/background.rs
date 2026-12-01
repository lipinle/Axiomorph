//! Native, single-flight calculation. Only the UI thread can publish a completed snapshot.
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc::{self, Receiver, TryRecvError},
};

use gridcraft_calc::Calc;
use gridcraft_model::{CellStore, TensorStore, Workbook};

use crate::Session;

const MAX_CELLS: usize = 100_000;
const MAX_SHEETS: usize = 32;
const MAX_CELL_BYTES: usize = 64 * 1024 * 1024;
const MAX_INPUT_TENSOR_BYTES: usize = 128 * 1024 * 1024;

#[derive(Debug, PartialEq, Eq)]
pub enum CalculationOutcome {
    Published(usize),
    Cancelled,
    Stale,
    Refused,
    Failed,
}

enum WorkerResult {
    Complete(Box<(Calc, Workbook)>),
    Cancelled,
    Refused,
    Failed,
}

struct Job {
    uid: u64,
    revision: u64,
    source: Arc<Workbook>,
    tensors: TensorStore,
    command: &'static str,
    cancelled: Arc<AtomicBool>,
    receiver: Receiver<WorkerResult>,
}

impl Drop for Job {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

/// One outstanding worker including jobs awaiting cancellation. Dropping the owner requests
/// cancellation; detached computation never has a reference to the live session.
#[derive(Default)]
pub struct BackgroundCalculation {
    job: Option<Job>,
}

fn within_input_budget(wb: &Workbook, cancelled: &AtomicBool) -> bool {
    if wb.sheets.len() > MAX_SHEETS || wb.tensors.logical_payload_bytes() > MAX_INPUT_TENSOR_BYTES {
        return false;
    }
    let mut cells = 0usize;
    let mut bytes = 0usize;
    let empty = CellStore::new();
    for sheet in &wb.sheets {
        if cancelled.load(Ordering::Acquire) {
            return false;
        }
        cells = cells.saturating_add(sheet.cells.len()).saturating_add(sheet.spill.len());
        if cells > MAX_CELLS {
            return false;
        }
        bytes = bytes.saturating_add(sheet.cells.retained_bytes_against(&empty));
        if bytes > MAX_CELL_BYTES {
            return false;
        }
    }
    true
}

impl BackgroundCalculation {
    pub fn is_running(&self) -> bool {
        self.job.is_some()
    }

    pub fn is_cancelling(&self) -> bool {
        self.job.as_ref().is_some_and(|job| job.cancelled.load(Ordering::Acquire))
    }

    pub fn cancel(&self) {
        if let Some(job) = &self.job {
            job.cancelled.store(true, Ordering::Release);
        }
    }

    pub fn start(&mut self, session: &Session, command: &'static str) -> Result<(), String> {
        if self.is_running() {
            return Err("A calculation is already running".into());
        }
        if !matches!(command, "formulas.calculateNow" | "formulas.calculateSheet") {
            return Err("Unsupported background calculation command".into());
        }
        let doc = session.doc().map_err(|e| e.to_string())?;
        if session.in_group(doc.uid) || session.is_recording() {
            return Err("Background calculation is unavailable during an undo group or recording".into());
        }
        let source = doc.wb.clone();
        let tensors = source.tensors.clone();
        let seed = doc.calc.snapshot_seed();
        let cancelled = Arc::new(AtomicBool::new(false));
        let worker_source = source.clone();
        let worker_cancelled = cancelled.clone();
        let (sender, receiver) = mpsc::channel();
        let _worker = std::thread::Builder::new()
            .name("axiomorph-calculation".into())
            .spawn(move || {
                let stopped = || worker_cancelled.load(Ordering::Acquire);
                let result = if stopped() {
                    WorkerResult::Cancelled
                } else if !within_input_budget(&worker_source, &worker_cancelled) {
                    if stopped() { WorkerResult::Cancelled } else { WorkerResult::Refused }
                } else {
                    // The existing tensor algorithms use Rayon. Install this job in a private
                    // one-thread pool instead of competing for the application's whole pool.
                    match rayon::ThreadPoolBuilder::new().num_threads(1).build() {
                        Ok(pool) => match pool.install(|| seed.recalc_snapshot(&worker_source, &stopped)) {
                            Some(result) if !stopped() => WorkerResult::Complete(Box::new(result)),
                            _ if stopped() => WorkerResult::Cancelled,
                            _ => WorkerResult::Refused,
                        },
                        Err(_) => WorkerResult::Failed,
                    }
                };
                let _ = sender.send(result);
            })
            .map_err(|e| format!("Could not start background calculation: {e}"))?;
        self.job = Some(Job { uid: doc.uid, revision: doc.revision, source, tensors, command, cancelled, receiver });
        Ok(())
    }

    /// Check both revision and Arc identity. Non-undoable commands can replace the workbook
    /// without advancing its revision. Tensor queries can also mutate the store inside an Arc.
    fn current(job: &Job, session: &Session) -> bool {
        !session.in_group(job.uid)
            && !session.is_recording()
            && session.active().is_some_and(|doc| doc.uid == job.uid)
            && session
                .documents()
                .iter()
                .any(|doc| doc.uid == job.uid && doc.revision == job.revision && Arc::ptr_eq(&doc.wb, &job.source) && doc.wb.tensors == job.tensors)
    }

    pub fn poll(&mut self, session: &mut Session) -> Option<CalculationOutcome> {
        let job = self.job.as_ref()?;
        let current = Self::current(job, session);
        if !current {
            job.cancelled.store(true, Ordering::Release);
        }
        let result = match job.receiver.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => WorkerResult::Failed,
        };
        let job = self.job.take()?;
        if !current {
            return Some(CalculationOutcome::Stale);
        }
        if job.cancelled.load(Ordering::Acquire) {
            return Some(CalculationOutcome::Cancelled);
        }
        match result {
            WorkerResult::Complete(result) => {
                let (calc, wb) = *result;
                let doc = session.docs.iter_mut().find(|doc| doc.uid == job.uid)?;
                let count = calc.last_recalc_cells;
                // No collection here: the result owns its own store, and prior snapshots retain
                // their independent indexes. The ordinary quiescent command path may collect later.
                doc.wb = Arc::new(wb);
                doc.calc = calc;
                doc.revision = doc.revision.saturating_add(1);
                if session.journal_paused == 0 {
                    session.push_journal(job.command, serde_json::json!({}));
                }
                Some(CalculationOutcome::Published(count))
            }
            WorkerResult::Cancelled => Some(CalculationOutcome::Cancelled),
            WorkerResult::Refused => Some(CalculationOutcome::Refused),
            WorkerResult::Failed => Some(CalculationOutcome::Failed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn session() -> Session {
        let mut session = Session::new();
        session.new_workbook();
        session
    }

    // Drive publication deterministically without depending on scheduler timing.
    fn ready(session: &Session) -> Option<BackgroundCalculation> {
        let doc = session.active()?;
        let (sender, receiver) = mpsc::channel();
        let result = doc.calc.recalc_snapshot(&doc.wb, &|| false)?;
        sender.send(WorkerResult::Complete(Box::new(result))).ok()?;
        Some(BackgroundCalculation {
            job: Some(Job {
                uid: doc.uid,
                revision: doc.revision,
                source: doc.wb.clone(),
                tensors: doc.wb.tensors.clone(),
                command: "formulas.calculateNow",
                cancelled: Arc::new(AtomicBool::new(false)),
                receiver,
            }),
        })
    }

    #[test]
    fn cancelled_result_never_publishes() {
        let mut session = session();
        let before = session.active().map(|doc| doc.wb.clone());
        let prepared = ready(&session);
        assert!(prepared.is_some());
        let Some(mut calc) = prepared else { return };
        calc.cancel();
        assert_eq!(calc.poll(&mut session), Some(CalculationOutcome::Cancelled));
        assert!(session.active().zip(before).is_some_and(|(doc, before)| Arc::ptr_eq(&doc.wb, &before)));
    }

    #[test]
    fn stale_revision_and_replaced_snapshot_never_publish() {
        let mut session = session();
        let prepared = ready(&session);
        assert!(prepared.is_some());
        let Some(mut calc) = prepared else { return };
        if let Some(doc) = session.active_mut() {
            doc.revision += 1;
        }
        assert_eq!(calc.poll(&mut session), Some(CalculationOutcome::Stale));
        let prepared = ready(&session);
        assert!(prepared.is_some());
        let Some(mut calc) = prepared else { return };
        if let Some(doc) = session.active_mut() {
            doc.wb = Arc::new((*doc.wb).clone());
        }
        assert_eq!(calc.poll(&mut session), Some(CalculationOutcome::Stale));
    }

    #[test]
    fn closed_document_never_receives_result() {
        let mut session = session();
        let prepared = ready(&session);
        assert!(prepared.is_some());
        let Some(mut calc) = prepared else { return };
        session.close_document(0);
        session.new_workbook();
        assert_eq!(calc.poll(&mut session), Some(CalculationOutcome::Stale));
    }

    #[test]
    fn mutated_tensor_index_never_gets_replaced() {
        let mut session = session();
        let prepared = ready(&session);
        assert!(prepared.is_some());
        let Some(mut calc) = prepared else { return };
        let payload = gridcraft_core::TensorBuffer::new(vec![1], vec![42.0]);
        assert!(payload.is_ok());
        let Ok(payload) = payload else { return };
        let Some(doc) = session.active() else { return };
        let key = doc.wb.tensors.insert(Arc::new(payload));
        assert!(key.is_ok());
        let Ok(key) = key else { return };
        assert_eq!(calc.poll(&mut session), Some(CalculationOutcome::Stale));
        assert!(session.active().is_some_and(|doc| doc.wb.tensors.get(&key).is_some()));
    }

    #[test]
    fn worker_is_single_flight_and_publishes() {
        let mut session = session();
        let mut calc = BackgroundCalculation::default();
        assert!(calc.start(&session, "formulas.calculateNow").is_ok());
        assert!(calc.start(&session, "formulas.calculateNow").is_err());
        let started = web_time::Instant::now();
        let outcome = loop {
            if let Some(outcome) = calc.poll(&mut session) {
                break Some(outcome);
            }
            if started.elapsed() > Duration::from_secs(10) {
                break None;
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(outcome, Some(CalculationOutcome::Published(0)));
        assert!(!calc.is_running());
    }
}
