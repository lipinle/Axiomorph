//! Native, single-flight calculation. Only the UI thread can publish a completed snapshot.
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc::{self, Receiver, TryRecvError},
};

use gridcraft_calc::Calc;
use gridcraft_model::{CellStore, TensorStore, Workbook};

use crate::{DocState, HistoryEntry, Selection, Session, Trust};
use serde_json::Value as Json;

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
    EditFailed(String),
}

enum WorkerResult {
    Complete(Box<(Calc, Workbook)>),
    Edited(Box<Edited>),
    EditFailed(String),
    Cancelled,
    Refused,
    Failed,
}

#[derive(Clone)]
struct EditContext {
    params: Json,
    selection: Selection,
    unlocked_ranges: Vec<(String, String)>,
    pins: Vec<String>,
    trust: Trust,
    refresh: Option<crate::tensor_workspace::RefreshPlan>,
}

struct Edited {
    calc: Calc,
    wb: Arc<Workbook>,
    selection: Selection,
    retained_bytes: usize,
}

struct Job {
    uid: u64,
    sheet: usize,
    window: Option<u64>,
    edit: Option<EditContext>,
    revision: u64,
    source: Arc<Workbook>,
    tensors: TensorStore,
    trust: Trust,
    pins: Vec<String>,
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
    let mut bytes = wb.tensor_link_metadata_bytes();
    if bytes > MAX_CELL_BYTES {
        return false;
    }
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
        bytes = bytes.saturating_add(crate::sheet_text_bytes(sheet));
        if bytes > MAX_CELL_BYTES {
            return false;
        }
    }
    true
}

fn pins(session: &Session, uid: u64) -> Vec<String> {
    session.tensor_links.iter().filter(|link| link.target_doc == uid).filter_map(|link| link.snapshot_key().map(str::to_owned)).collect()
}

// Finalize full recalculation in the worker, not on the UI thread. The
// captured pins must still match the live session before publication.
fn stage_recalc(source: &Workbook, seed: &Calc, token: &AtomicBool, pins: &[String]) -> WorkerResult {
    let stopped = || token.load(Ordering::Acquire);
    if !within_input_budget(source, token) {
        return if stopped() { WorkerResult::Cancelled } else { WorkerResult::Refused };
    }
    let Some((calc, mut wb)) = seed.recalc_snapshot(source, &stopped) else {
        return if stopped() { WorkerResult::Cancelled } else { WorkerResult::Refused };
    };
    if stopped() {
        return WorkerResult::Cancelled;
    }
    let pin_refs: Vec<&str> = pins.iter().map(String::as_str).collect();
    if let Some(roots) = wb.tensor_gc_roots_until(&pin_refs, &stopped) {
        let _ = wb.tensors.retain_reachable(&roots);
    }
    if !within_input_budget(&wb, token) {
        return if stopped() { WorkerResult::Cancelled } else { WorkerResult::Refused };
    }
    if stopped() {
        return WorkerResult::Cancelled;
    }
    WorkerResult::Complete(Box::new((calc, wb)))
}

fn stage_edit(source: &Workbook, mut seed: Calc, context: EditContext, command: &str, token: Arc<AtomicBool>, sheet: usize) -> WorkerResult {
    let stopped = || token.load(Ordering::Acquire);
    if stopped() {
        return WorkerResult::Cancelled;
    }
    if !within_input_budget(source, &token) {
        return if stopped() { WorkerResult::Cancelled } else { WorkerResult::Refused };
    }
    let wb = source.clone();
    wb.set_active_sheet(sheet);
    seed.rebuild(&wb);
    if stopped() {
        return WorkerResult::Cancelled;
    }
    let mut doc = DocState::with_calc(wb, seed, None, String::new(), context.trust);
    doc.selection = context.selection;
    doc.unlocked_ranges = context.unlocked_ranges;
    doc.background_cancel = Some(token.clone());
    let mut staging = Session::new();
    staging.add_document(doc);
    let applied = match &context.refresh {
        Some(plan) => plan.apply(&mut staging),
        None => staging.execute(command, context.params).map(|_| ()),
    };
    if let Err(error) = applied {
        return if stopped() { WorkerResult::Cancelled } else { WorkerResult::EditFailed(error.to_string()) };
    }
    let Some(mut doc) = staging.docs.pop() else { return WorkerResult::Failed };
    if stopped() {
        return WorkerResult::Cancelled;
    }
    // The staging session has no live cross-file link registry. Use the captured pins instead;
    // if root enumeration is incomplete, retain the entire independent tensor index.
    // The persistent records are serialized GC roots. The replaced link's previous key
    // is retained by the undo snapshot, not by the newly staged workbook.
    let old_key = context.refresh.as_ref().and_then(|plan| plan.old_key());
    let mut replaced_pin = false;
    let pin_refs: Vec<&str> = context
        .pins
        .iter()
        .map(String::as_str)
        .filter(|key| {
            if !replaced_pin && Some(*key) == old_key {
                replaced_pin = true;
                false
            } else {
                true
            }
        })
        .collect();
    if let Some(roots) = doc.wb.tensor_gc_roots_until(&pin_refs, &stopped) {
        let _ = Arc::make_mut(&mut doc.wb).tensors.retain_reachable(&roots);
    }
    if !within_input_budget(&doc.wb, &token) {
        return if stopped() { WorkerResult::Cancelled } else { WorkerResult::Refused };
    }
    let retained_bytes = crate::history_retained_bytes(source, &doc.wb);
    if stopped() {
        return WorkerResult::Cancelled;
    }
    WorkerResult::Edited(Box::new(Edited { calc: doc.calc, wb: doc.wb, selection: doc.selection, retained_bytes }))
}

impl BackgroundCalculation {
    /// The native UI uses this for automatic formula-bearing cell edits; small constant-only
    /// workbooks keep the original immediate command path.
    pub fn needs_background_edit(session: &Session, input: &str) -> bool {
        session.active().is_some_and(|doc| {
            doc.wb.calc.mode != gridcraft_model::CalcMode::Manual
                && !session.in_group(doc.uid)
                && !session.is_recording()
                && (!doc.calc.graph.is_empty() || !doc.wb.tensors.is_empty() || gridcraft_core::parse::starts_formula(input))
        })
    }

    /// Run the original edit command and its incremental recalculation in an isolated session.
    /// The UI retains the draft until publication, so a refused or cancelled edit loses no input.
    pub fn start_edit(&mut self, session: &Session, command: &'static str, params: Json) -> Result<(), String> {
        if self.is_running() {
            return Err("A calculation is already running".into());
        }
        if !matches!(command, "cell.set" | "range.fill") {
            return Err("Unsupported background edit".into());
        }
        let doc = session.doc().map_err(|e| e.to_string())?;
        if session.in_group(doc.uid) || session.is_recording() || session.macro_debug.is_some() {
            return Err("Background editing is unavailable during an undo group or recording".into());
        }
        if command == "range.fill" || params.get("array").and_then(Json::as_bool) == Some(true) {
            let selected = doc.selection.ranges.iter().fold(0u64, |sum, range| sum.saturating_add(range.count()));
            if selected > MAX_CELLS as u64 {
                return Err("Selection exceeds the background edit budget".into());
            }
        }
        self.start_edit_for(session, doc, command, params, None)
    }

    /// Start a single automatic refresh against its own destination, without changing UI focus.
    pub fn start_auto_refresh(&mut self, session: &mut Session) -> Result<bool, String> {
        if self.is_running() {
            return Ok(false);
        }
        let Some(plan) = crate::tensor_workspace::next_auto_refresh(session).map_err(|e| e.to_string())? else { return Ok(false) };
        let result = session
            .documents()
            .iter()
            .find(|d| d.uid == plan.target_doc())
            .ok_or_else(|| "Destination workbook closed".to_owned())
            .and_then(|doc| self.start_edit_for(session, doc, "workspace.tensorRefresh", serde_json::json!({}), Some(plan.clone())));
        if result.is_err() {
            plan.pause(session);
        }
        result.map(|()| true)
    }

    fn start_edit_for(
        &mut self,
        session: &Session,
        doc: &DocState,
        command: &'static str,
        params: Json,
        refresh: Option<crate::tensor_workspace::RefreshPlan>,
    ) -> Result<(), String> {
        let context = EditContext {
            params,
            selection: doc.selection.clone(),
            unlocked_ranges: doc.unlocked_ranges.clone(),
            pins: pins(session, doc.uid),
            trust: doc.trust,
            refresh,
        };
        let source = doc.wb.clone();
        let tensors = source.tensors.clone();
        let seed = doc.calc.snapshot_seed();
        let sheet = source.active_sheet();
        let cancelled = Arc::new(AtomicBool::new(false));
        let worker_source = source.clone();
        let worker_context = context.clone();
        let worker_cancelled = cancelled.clone();
        let (sender, receiver) = mpsc::channel();
        let _worker = std::thread::Builder::new()
            .name("axiomorph-edit".into())
            .spawn(move || {
                let result = match rayon::ThreadPoolBuilder::new().num_threads(1).build() {
                    Ok(pool) => pool.install(|| stage_edit(&worker_source, seed, worker_context, command, worker_cancelled, sheet)),
                    Err(_) => WorkerResult::Failed,
                };
                let _ = sender.send(result);
            })
            .map_err(|e| format!("Could not start background edit: {e}"))?;
        self.job = Some(Job {
            uid: doc.uid,
            sheet,
            window: session.active_window(),
            pins: context.pins.clone(),
            trust: doc.trust,
            edit: Some(context),
            revision: doc.revision,
            source,
            tensors,
            command,
            cancelled,
            receiver,
        });
        Ok(())
    }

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
        if session.in_group(doc.uid) || session.is_recording() || session.macro_debug.is_some() {
            return Err("Background calculation is unavailable during an undo group, recording or macro debugging".into());
        }
        let source = doc.wb.clone();
        let tensors = source.tensors.clone();
        let seed = doc.calc.snapshot_seed();
        let cancelled = Arc::new(AtomicBool::new(false));
        let worker_source = source.clone();
        let worker_cancelled = cancelled.clone();
        let captured_pins = pins(session, doc.uid);
        let worker_pins = captured_pins.clone();
        let (sender, receiver) = mpsc::channel();
        let _worker = std::thread::Builder::new()
            .name("axiomorph-calculation".into())
            .spawn(move || {
                // Keep numerical work in the existing private single-thread pool.
                let result = if worker_cancelled.load(Ordering::Acquire) {
                    WorkerResult::Cancelled
                } else {
                    match rayon::ThreadPoolBuilder::new().num_threads(1).build() {
                        Ok(pool) => pool.install(|| stage_recalc(&worker_source, &seed, &worker_cancelled, &worker_pins)),
                        Err(_) => WorkerResult::Failed,
                    }
                };
                let _ = sender.send(result);
            })
            .map_err(|e| format!("Could not start background calculation: {e}"))?;
        self.job = Some(Job {
            uid: doc.uid,
            sheet: source.active_sheet(),
            window: session.active_window(),
            edit: None,
            revision: doc.revision,
            source,
            tensors,
            trust: doc.trust,
            pins: captured_pins,
            command,
            cancelled,
            receiver,
        });
        Ok(())
    }

    /// Check both revision and Arc identity. Non-undoable commands can replace the workbook
    /// without advancing its revision. Tensor queries can also mutate the store inside an Arc.
    fn current(job: &Job, session: &Session) -> bool {
        let refresh = job.edit.as_ref().and_then(|edit| edit.refresh.as_ref());
        let destination = if refresh.is_some() { session.documents().iter().find(|d| d.uid == job.uid) } else { session.active() };
        !session.in_group(job.uid)
            && !session.is_recording()
            && session.macro_debug.is_none()
            && (refresh.is_some() || session.active_window() == job.window)
            && refresh.is_none_or(|plan| plan.current(session))
            && destination.is_some_and(|doc| {
                doc.uid == job.uid
                    && doc.revision == job.revision
                    && doc.wb.active_sheet() == job.sheet
                    && Arc::ptr_eq(&doc.wb, &job.source)
                    && doc.wb.tensors == job.tensors
                    && doc.trust == job.trust
                    && pins(session, job.uid) == job.pins
                    && job.edit.as_ref().is_none_or(|edit| doc.selection == edit.selection && doc.unlocked_ranges == edit.unlocked_ranges)
            })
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
        let refresh = job.edit.as_ref().and_then(|edit| edit.refresh.as_ref());
        let cancelled = job.cancelled.load(Ordering::Acquire);
        if let Some(plan) = refresh
            && (!current || cancelled || !matches!(&result, WorkerResult::Edited(_)))
        {
            plan.pause(session);
        }
        if !current {
            return Some(CalculationOutcome::Stale);
        }
        if cancelled {
            return Some(CalculationOutcome::Cancelled);
        }
        match result {
            WorkerResult::Complete(result) => {
                let (calc, wb) = *result;
                let doc = session.docs.iter_mut().find(|doc| doc.uid == job.uid)?;
                let count = calc.last_recalc_cells;
                // The worker has already checked output limits and collected safe roots.
                // Other snapshots keep independent indexes and shared immutable payloads.
                doc.wb = Arc::new(wb);
                doc.calc = calc;
                doc.revision = doc.revision.saturating_add(1);
                if session.journal_paused == 0 {
                    session.push_journal(job.command, serde_json::json!({}));
                }
                Some(CalculationOutcome::Published(count))
            }
            WorkerResult::Edited(result) => {
                let edit = job.edit.as_ref()?;
                let Edited { calc, wb, selection, retained_bytes } = *result;
                let doc = session.docs.iter_mut().find(|doc| doc.uid == job.uid)?;
                let count = calc.last_recalc_cells;
                let label = match job.command {
                    "cell.set" => "Enter Cell",
                    "workspace.tensorRefresh" => "Refresh Tensor Snapshot",
                    _ => "Fill Range With Input",
                };
                doc.undo.push(HistoryEntry { label: label.into(), wb: job.source.clone(), selection: edit.selection.clone(), retained_bytes });
                doc.redo.clear();
                doc.wb = wb;
                doc.calc = calc;
                doc.selection = selection;
                doc.revision = doc.revision.saturating_add(1);
                if let Some(plan) = refresh {
                    plan.published(session);
                }
                session.trim_history();
                if session.journal_paused == 0 && refresh.is_none() {
                    session.push_journal(job.command, crate::cmd::journal_params(&edit.params));
                    crate::recent::note(&mut session.prefs.recent_functions, job.command, &edit.params);
                }
                Some(CalculationOutcome::Published(count))
            }
            WorkerResult::EditFailed(error) => Some(CalculationOutcome::EditFailed(error)),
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
                sheet: doc.wb.active_sheet(),
                window: session.active_window(),
                edit: None,
                revision: doc.revision,
                source: doc.wb.clone(),
                tensors: doc.wb.tensors.clone(),
                trust: doc.trust,
                pins: pins(session, doc.uid),
                command: "formulas.calculateNow",
                cancelled: Arc::new(AtomicBool::new(false)),
                receiver,
            }),
        })
    }

    #[test]
    fn dropping_pending_job_releases_staged_payload_and_requests_cancel() {
        let session = session();
        let mut calc = ready(&session).unwrap();
        let job = calc.job.as_mut().unwrap();
        let token = job.cancelled.clone();
        let result = job.receiver.try_recv().unwrap();
        let WorkerResult::Complete(result) = result else { panic!("expected completed calculation") };
        let (state, wb) = *result;
        let data = Arc::new(gridcraft_core::TensorBuffer::new(vec![2], vec![11., 12.]).unwrap());
        let weak = Arc::downgrade(&data);
        wb.tensors.insert(data).unwrap();
        let (sender, receiver) = mpsc::channel();
        assert!(sender.send(WorkerResult::Complete(Box::new((state, wb)))).is_ok());
        job.receiver = receiver;
        drop(sender);
        assert!(weak.upgrade().is_some());
        drop(calc);
        assert!(weak.upgrade().is_none());
        assert!(token.load(Ordering::Acquire));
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
    fn trust_change_invalidates_completed_snapshot() {
        let mut session = session();
        let mut calc = ready(&session).unwrap();
        session.active_mut().unwrap().trust = Trust::FromFile;
        assert_eq!(calc.poll(&mut session), Some(CalculationOutcome::Stale));
    }

    #[test]
    fn full_recalc_collects_dead_tensors_but_keeps_pins() {
        let mut session = session();
        session.execute("cell.set", serde_json::json!({"cell":"A1","input":"=TENSOR(7)"})).unwrap();
        let doc = session.active().unwrap();
        let at = gridcraft_core::CellRef::new(0, 0);
        let value = doc.wb.sheet(0).unwrap().value(at);
        let live = value.as_text().unwrap().to_owned();
        let pinned = doc.wb.tensors.insert(Arc::new(gridcraft_core::TensorBuffer::new(vec![1], vec![8.]).unwrap())).unwrap();
        let dead = doc.wb.tensors.insert(Arc::new(gridcraft_core::TensorBuffer::new(vec![1], vec![9.]).unwrap())).unwrap();
        let token = AtomicBool::new(false);
        let result = stage_recalc(&doc.wb, &doc.calc.snapshot_seed(), &token, std::slice::from_ref(&pinned));
        let WorkerResult::Complete(result) = result else { panic!("expected completed calculation") };
        let (_, wb) = *result;
        assert!(wb.tensors.get(&live).is_some());
        assert!(wb.tensors.get(&pinned).is_some());
        assert!(wb.tensors.get(&dead).is_none());
        assert!(doc.wb.tensors.get(&dead).is_some(), "worker must not mutate the source index");
        token.store(true, Ordering::Release);
        assert!(matches!(stage_recalc(&doc.wb, &doc.calc.snapshot_seed(), &token, &[]), WorkerResult::Cancelled));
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
    fn staged_cell_edit_is_atomic_and_undoable() {
        let mut session = session();
        assert!(session.run("cell.set", serde_json::json!({"cell": "A1", "input": "2"})).is_ok());
        assert!(session.run("cell.set", serde_json::json!({"cell": "B1", "input": "=A1*3"})).is_ok());
        let mut calc = BackgroundCalculation::default();
        assert!(calc.start_edit(&session, "cell.set", serde_json::json!({"cell": "A1", "input": "7"})).is_ok());
        let b1 = gridcraft_core::CellRef::new(0, 1);
        assert_eq!(session.active().and_then(|doc| doc.wb.active()).map(|sheet| sheet.value(b1)), Some(gridcraft_core::Value::Number(6.0)));
        let outcome = wait_for(&mut calc, &mut session);
        assert!(matches!(outcome, Some(CalculationOutcome::Published(_))));
        assert_eq!(session.active().and_then(|doc| doc.wb.active()).map(|sheet| sheet.value(b1)), Some(gridcraft_core::Value::Number(21.0)));
        assert!(session.run("edit.undo", serde_json::json!({})).is_ok());
        assert_eq!(session.active().and_then(|doc| doc.wb.active()).map(|sheet| sheet.value(b1)), Some(gridcraft_core::Value::Number(6.0)));
        assert!(session.run("edit.redo", serde_json::json!({})).is_ok());
        assert_eq!(session.active().and_then(|doc| doc.wb.active()).map(|sheet| sheet.value(b1)), Some(gridcraft_core::Value::Number(21.0)));
    }

    #[test]
    fn cancelled_staged_edit_keeps_the_live_workbook() {
        let mut session = session();
        let before = session.active().map(|doc| doc.wb.clone());
        let mut calc = BackgroundCalculation::default();
        assert!(calc.start_edit(&session, "cell.set", serde_json::json!({"cell": "A1", "input": "=1+2"})).is_ok());
        calc.cancel();
        assert_eq!(wait_for(&mut calc, &mut session), Some(CalculationOutcome::Cancelled));
        assert!(session.active().zip(before).is_some_and(|(doc, before)| Arc::ptr_eq(&doc.wb, &before)));
        assert!(session.active().is_some_and(|doc| doc.undo.is_empty()));
    }

    fn wait_for(calc: &mut BackgroundCalculation, session: &mut Session) -> Option<CalculationOutcome> {
        (0..10_000).find_map(|_| {
            let outcome = calc.poll(session);
            if outcome.is_none() {
                std::thread::sleep(Duration::from_millis(1));
            }
            outcome
        })
    }

    fn stale_link_session() -> Session {
        let mut session = session();
        let source = session.doc().unwrap().uid;
        session.execute("cell.set", serde_json::json!({"cell":"A1","input":"=TENSOR(1)"})).unwrap();
        session.new_workbook();
        session
            .execute(
                "workspace.tensorLink",
                serde_json::json!({
                    "sourceDoc":source,"sourceSheet":"Sheet1","sourceCell":"A1",
                    "targetSheet":"Sheet1","targetCell":"A1","name":"InputTensor"
                }),
            )
            .unwrap();
        session.execute("cell.set", serde_json::json!({"cell":"B1","input":"=TENSOR.SUM(InputTensor)"})).unwrap();
        session.execute("workspace.tensorAutoRefresh", serde_json::json!({"name":"InputTensor","enabled":true})).unwrap();
        session.set_active(0);
        session.execute("cell.set", serde_json::json!({"cell":"A1","input":"=TENSOR(2)"})).unwrap();
        session
    }

    fn linked_sum(session: &Session) -> Option<gridcraft_core::Value> {
        session.documents().get(1)?.wb.sheet(0).map(|sh| sh.value(gridcraft_core::CellRef::new(0, 1)))
    }

    #[test]
    fn automatic_refresh_publishes_to_inactive_destination_and_is_undoable() {
        let mut session = stale_link_session();
        let mut calc = BackgroundCalculation::default();
        assert_eq!(linked_sum(&session), Some(gridcraft_core::Value::number(1.)));
        assert_eq!(calc.start_auto_refresh(&mut session), Ok(true));
        assert_eq!(calc.start_auto_refresh(&mut session), Ok(false));
        assert_eq!(linked_sum(&session), Some(gridcraft_core::Value::number(1.)));
        assert!(matches!(wait_for(&mut calc, &mut session), Some(CalculationOutcome::Published(_))));
        assert_eq!(session.active_index(), 0);
        assert_eq!(linked_sum(&session), Some(gridcraft_core::Value::number(2.)));
        assert_eq!(calc.start_auto_refresh(&mut session), Ok(false));
        session.set_active(1);
        session.execute("edit.undo", serde_json::json!({})).unwrap();
        assert_eq!(linked_sum(&session), Some(gridcraft_core::Value::number(1.)));
        assert_eq!(calc.start_auto_refresh(&mut session), Ok(false));
    }

    #[test]
    fn automatic_refresh_rejects_source_revision_and_pauses_cancelled_link() {
        let mut session = stale_link_session();
        let mut calc = BackgroundCalculation::default();
        assert_eq!(calc.start_auto_refresh(&mut session), Ok(true));
        session.execute("cell.set", serde_json::json!({"cell":"A1","input":"=TENSOR(3)"})).unwrap();
        assert_eq!(wait_for(&mut calc, &mut session), Some(CalculationOutcome::Stale));
        assert_eq!(linked_sum(&session), Some(gridcraft_core::Value::number(1.)));
        assert_eq!(calc.start_auto_refresh(&mut session), Ok(false));
        session.set_active(1);
        session.execute("workspace.tensorAutoRefresh", serde_json::json!({"name":"InputTensor","enabled":true})).unwrap();
        assert_eq!(calc.start_auto_refresh(&mut session), Ok(true));
        calc.cancel();
        assert_eq!(wait_for(&mut calc, &mut session), Some(CalculationOutcome::Cancelled));
        assert_eq!(linked_sum(&session), Some(gridcraft_core::Value::number(1.)));
        assert_eq!(calc.start_auto_refresh(&mut session), Ok(false));
    }

    #[test]
    fn worker_is_single_flight_and_publishes() {
        let mut session = session();
        let mut calc = BackgroundCalculation::default();
        assert!(calc.start(&session, "formulas.calculateNow").is_ok());
        assert!(calc.start(&session, "formulas.calculateNow").is_err());
        let outcome = wait_for(&mut calc, &mut session);
        assert_eq!(outcome, Some(CalculationOutcome::Published(0)));
        assert!(!calc.is_running());
    }
}
