//! Conservative tracing of workbook-owned tensor handles at settled edit boundaries.
//! AXT2 handles are opaque references, not durable identifiers outside a workbook snapshot.
//! Because text expressions can reconstruct handles, only a strictly traceable subset permits GC.
use crate::{TensorStore, Workbook};
use gridcraft_core::TENSOR_REFERENCE_PREFIX;
use gridcraft_formula::{BinOp, Expr, parse_name};
use serde::Serialize;
use std::{collections::BTreeSet, io};

const KEY_LEN: usize = 69;
// Bound scan work, including unusual documents with embedded binary content. On any failure
// keep the entire pool: never make a decision using a partially scanned workbook.
const MAX_SCAN_BYTES: usize = 64 * 1024 * 1024;

struct Scan<'a> {
    cancelled: &'a dyn Fn() -> bool,
    known: BTreeSet<String>,
    live: BTreeSet<String>,
    key: [u8; KEY_LEN],
    len: usize,
    bytes: usize,
}

impl<'a> Scan<'a> {
    fn new(store: &TensorStore, cancelled: &'a dyn Fn() -> bool) -> Self {
        Self { cancelled, known: store.keys(), live: BTreeSet::new(), key: [0; KEY_LEN], len: 0, bytes: 0 }
    }

    fn feed(&mut self, b: u8) {
        let prefix = TENSOR_REFERENCE_PREFIX.as_bytes();
        if self.len < prefix.len() {
            if b == prefix[self.len] {
                self.key[self.len] = b;
                self.len += 1;
            } else {
                self.len = usize::from(b == prefix[0]);
                self.key[0] = prefix[0];
            }
        } else if b.is_ascii_digit() || (b'a'..=b'f').contains(&b) {
            self.key[self.len] = b;
            self.len += 1;
            if self.len == KEY_LEN {
                if let Ok(key) = std::str::from_utf8(&self.key)
                    && self.known.contains(key)
                {
                    self.live.insert(key.to_owned());
                }
                self.len = 0;
            }
        } else {
            self.len = usize::from(b == prefix[0]);
            self.key[0] = prefix[0];
        }
    }

    fn scan<T: Serialize>(&mut self, content: &T) -> Option<()> {
        self.len = 0;
        serde_json::to_writer(self, content).ok()
    }
}

impl io::Write for Scan<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if (self.cancelled)() {
            return Err(io::Error::other("tensor GC scan cancelled"));
        }
        self.bytes = self.bytes.saturating_add(buf.len());
        if self.bytes > MAX_SCAN_BYTES {
            return Err(io::Error::other("tensor GC scan budget"));
        }
        // A serializer can pass a large string in one write.
        for chunk in buf.chunks(8192) {
            if (self.cancelled)() {
                return Err(io::Error::other("tensor GC scan cancelled"));
            }
            for &b in chunk {
                self.feed(b);
            }
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(crate) fn referenced_keys<T: Serialize>(store: &TensorStore, content: &T) -> Option<BTreeSet<String>> {
    let mut scan = Scan::new(store, &|| false);
    scan.scan(content)?;
    Some(scan.live)
}

// AXT2 is currently a text value. Arbitrary string construction, Python and dynamic calls
// can reconstruct an otherwise invisible key. A whitelist (not a blacklist of known string
// functions) makes unsupported and future formula nodes fail closed.
fn traceable(expr: &Expr, remaining: &mut usize) -> bool {
    let mut safe = true;
    expr.walk(&mut |node| {
        if *remaining == 0 {
            safe = false;
            return;
        }
        *remaining -= 1;
        safe &= match node {
            Expr::Number(_) | Expr::Text(_) | Expr::Bool(_) | Expr::Error(_) | Expr::Ref(_) | Expr::Name(_) | Expr::Missing => true,
            Expr::Array(_) | Expr::Paren(_) => true,
            Expr::Binary(op, ..) => matches!(
                op,
                BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::Pow
                    | BinOp::Eq
                    | BinOp::Ne
                    | BinOp::Lt
                    | BinOp::Gt
                    | BinOp::Le
                    | BinOp::Ge
            ),
            Expr::Call(name, _) => matches!(
                name.as_str(),
                "TENSOR"
                    | "TENSOR.FULL"
                    | "TENSOR.SHAPE"
                    | "TENSOR.RANK"
                    | "TENSOR.GET"
                    | "TENSOR.ARRAY"
                    | "TENSOR.VALUES"
                    | "TENSOR.RESHAPE"
                    | "TENSOR.SLICE"
                    | "TENSOR.TRANSPOSE"
                    | "TENSOR.PERMUTE"
                    | "TENSOR.BROADCAST"
                    | "TENSOR.ADD"
                    | "TENSOR.SUB"
                    | "TENSOR.MUL"
                    | "TENSOR.DIV"
                    | "TENSOR.POW"
                    | "TENSOR.SQRT"
                    | "TENSOR.SUM"
                    | "TENSOR.MEAN"
                    | "TENSOR.MATMUL"
                    | "TENSOR.EINSUM"
                    | "TENSOR.INVERSE"
                    | "TENSOR.DET"
                    | "TENSOR.SOLVE"
                    | "TENSOR.ABS"
                    | "TENSOR.SQUARE"
                    | "TENSOR.EXP"
                    | "TENSOR.LN"
                    | "TENSOR.SIN"
                    | "TENSOR.COS"
                    | "TENSOR.TAN"
                    | "TENSOR.NEGATE"
                    | "TENSOR.FLOOR"
                    | "TENSOR.CEIL"
                    | "TENSOR.ROUND"
                    | "TENSOR.MIN"
                    | "TENSOR.MAX"
                    | "TENSOR.IDENTITY"
                    | "TENSOR.DIAGONAL"
                    | "TENSOR.TRACE"
                    | "TENSOR.FLATTEN"
                    | "TENSOR.CHOLESKY"
                    | "TENSOR.PINV"
                    | "TENSOR.QR"
                    | "TENSOR.SVD"
                    | "TENSOR.MATRIXRANK"
                    | "TENSOR.NORM"
                    | "TENSOR.RCOND"
            ),
            _ => false,
        };
    });
    safe
}

fn traceable_workbook(wb: &Workbook, cancelled: &dyn Fn() -> bool) -> bool {
    // These features can evaluate expressions outside the ordinary cell/name formula graph.
    // Do not guess which of their serialized fields are executable.
    if !wb.macros.is_empty() || !wb.macros_read.is_empty() {
        return false;
    }
    let mut remaining = 1_000_000usize;
    for sheet in &wb.sheets {
        if cancelled()
            || !sheet.cond_formats.is_empty()
            || !sheet.validations.is_empty()
            || !sheet.tables.is_empty()
            || !sheet.charts.is_empty()
            || !sheet.pivots.is_empty()
            || !sheet.controls.is_empty()
            || !sheet.shapes.is_empty()
        {
            return false;
        }
        for (_, cell) in sheet.cells.iter() {
            if cancelled() || remaining == 0 || cell.py.is_some() {
                return false;
            }
            remaining -= 1;
            if let Some(formula) = &cell.formula
                && formula.with_expr(|expr| traceable(expr, &mut remaining)) != Some(true)
            {
                return false;
            }
        }
    }
    wb.names.iter().all(|name| {
        if cancelled() || remaining == 0 {
            return false;
        }
        remaining -= 1;
        parse_name(&name.formula).is_ok_and(|expr| traceable(&expr, &mut remaining))
    })
}

impl Workbook {
    /// Complete serialized model plus runtime spills, Python cached values, defined names and
    /// session pins. Opaque legacy parts cannot be traced safely and disable automatic sweeping.
    /// The caller must run this only after all temporary calculation values have been committed.
    /// Returns None if no sweep is needed or a complete scan cannot be made.
    pub fn tensor_gc_roots(&self, pins: &[&str]) -> Option<BTreeSet<String>> {
        self.tensor_gc_roots_until(pins, &|| false)
    }

    /// The same fail-closed root scan, with cooperative cancellation for staged work.
    /// Never returns a partial root set when cancellation is observed.
    pub fn tensor_gc_roots_until(&self, pins: &[&str], cancelled: &dyn Fn() -> bool) -> Option<BTreeSet<String>> {
        if cancelled()
            || self.tensors.is_empty()
            || self.preserved.is_some()
            || self.vba_project.is_some()
            || !self.macros_unread.is_empty()
            || self.sheets.iter().any(|sheet| sheet.preserved.is_some())
            || !self.valid_tensor_links()
            || !traceable_workbook(self, cancelled)
        {
            return None;
        }
        let mut scan = Scan::new(&self.tensors, cancelled);
        // The shallow copy shares sheets/payloads. Never serialize the numerical pool itself.
        let mut metadata = self.clone();
        metadata.tensors = TensorStore::default();
        scan.scan(&metadata)?;
        // Spill values are intentionally not serialized by Sheet.
        for sheet in &self.sheets {
            for value in sheet.spill.values() {
                scan.scan(value)?;
            }
        }
        for &key in pins {
            if cancelled() {
                return None;
            }
            if key.starts_with(TENSOR_REFERENCE_PREFIX) {
                if !scan.known.contains(key) {
                    // The caller's root set is inconsistent with this index.
                    // Do not collect unrelated entries using incomplete pins.
                    return None;
                }
                scan.live.insert(key.to_owned());
            } else if !key.starts_with("AXT1|") {
                return None;
            }
        }
        (!cancelled() && scan.live.len() < scan.known.len()).then_some(scan.live)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cell, DefinedName, Formula, PyCode};
    use gridcraft_core::{CellRef, TensorBuffer, Value};
    use std::sync::Arc;

    fn add(wb: &Workbook, n: f64) -> String {
        wb.tensors.insert(Arc::new(TensorBuffer::new(vec![2], vec![n; 2]).unwrap())).unwrap()
    }

    #[test]
    fn traces_cached_values_names_spills_and_pins() {
        let mut wb = Workbook::new();
        let cell = add(&wb, 1.);
        let name = add(&wb, 2.);
        let spill = add(&wb, 3.);
        let pin = add(&wb, 4.);
        let dead = add(&wb, 5.);
        let sh = wb.sheet_mut(0).unwrap();
        sh.cells.set(CellRef::new(100, 100), Cell::value(Value::from(cell.clone())));
        sh.spill.insert(CellRef::new(101, 100), Value::from(spill.clone()));
        wb.names.push(DefinedName { name: "Kept".into(), scope: None, formula: format!("=\"{name}\""), comment: String::new(), hidden: true });
        let roots = wb.tensor_gc_roots(&[pin.as_str()]).unwrap();
        assert_eq!(roots, BTreeSet::from([cell, name, spill, pin]));
        assert_eq!(wb.tensors.retain_reachable(&roots).unwrap(), 1);
        assert!(wb.tensors.get(&dead).is_none());
    }

    #[test]
    fn missing_runtime_pin_disables_collection() {
        let mut wb = Workbook::new();
        let kept = add(&wb, 1.);
        let other = Workbook::new();
        let missing = add(&other, 2.);
        assert!(wb.tensor_gc_roots(&[&missing]).is_none());
        assert!(wb.tensor_gc_roots(&["malformed pin"]).is_none());
        assert!(wb.tensors.get(&kept).is_some());
        // Inline legacy envelopes have no AXT2 pool allocation.
        assert_eq!(wb.tensor_gc_roots(&["AXT1||3ff0000000000000"]).unwrap(), BTreeSet::new());
        assert_eq!(wb.tensors.retain_reachable(&BTreeSet::new()).unwrap(), 1);
    }

    #[test]
    fn dynamic_formulas_and_python_fail_closed() {
        let mut wb = Workbook::new();
        let key = add(&wb, 7.);
        let (prefix, digest) = key.split_at(5);
        for expression in [
            format!("=\"{prefix}\"&\"{digest}\""),
            format!("=TENSOR.SUM(CONCAT(\"{prefix}\",\"{digest}\"))"),
            "=INDIRECT(A1)".into(),
            "=IF(FALSE,A1,0)".into(),
        ] {
            wb.sheet_mut(0).unwrap().cells.set(CellRef::new(0, 0), Cell::formula(Formula::new(&expression)));
            assert!(wb.tensor_gc_roots(&[]).is_none());
            assert!(wb.tensors.get(&key).is_some());
        }
        let python = Cell { py: Some(Arc::new(PyCode::new("1"))), ..Cell::default() };
        wb.sheet_mut(0).unwrap().cells.set(CellRef::new(0, 0), python);
        assert!(wb.tensor_gc_roots(&[]).is_none());
        let _ = wb.sheet_mut(0).unwrap().cells.remove(CellRef::new(0, 0));
        wb.names.push(DefinedName {
            name: "Dynamic".into(),
            scope: None,
            formula: format!("\"{prefix}\"&\"{digest}\""),
            comment: String::new(),
            hidden: false,
        });
        assert!(wb.tensor_gc_roots(&[]).is_none());
        wb.names.clear();
        assert_eq!(wb.tensor_gc_roots(&[]).unwrap().len(), 0);
    }

    #[test]
    fn extended_numeric_formulas_allow_sweep_without_losing_live_payloads() {
        let mut wb = Workbook::new();
        let live = add(&wb, 7.);
        let formulas = [
            "=TENSOR.QR(A1,\"Q\")",
            "=TENSOR.SVD(A1,\"S\")",
            "=TENSOR.MATRIXRANK(A1,0.001)",
            "=TENSOR.NORM(A1)",
            "=TENSOR.RCOND(A1)",
            "=TENSOR.CHOLESKY(A1)",
            "=TENSOR.PINV(A1,0.001)",
            "=TENSOR.TRACE(A1)",
            "=TENSOR.ABS(A1)",
            "=TENSOR.MIN(A1,1)",
            "=TENSOR.FLATTEN(A1)",
        ];
        let sh = wb.sheet_mut(0).unwrap();
        sh.cells.set(CellRef::new(0, 0), Cell::value(Value::from(live.clone())));
        for (i, formula) in formulas.iter().enumerate() {
            sh.cells.set(CellRef::new(i as u32 + 1, 0), Cell::formula(Formula::new(formula)));
        }
        // Repeat in one workbook, with no restart or allocator/RSS assumptions.
        for i in 0..64 {
            let data = Arc::new(TensorBuffer::new(vec![2], vec![f64::from(i + 100); 2]).unwrap());
            let weak = Arc::downgrade(&data);
            let dead = wb.tensors.insert(data).unwrap();
            let roots = wb.tensor_gc_roots(&[]).unwrap();
            assert_eq!(roots, BTreeSet::from([live.clone()]));
            assert_eq!(wb.tensors.retain_reachable(&roots).unwrap(), 1);
            assert!(wb.tensors.get(&dead).is_none());
            assert!(weak.upgrade().is_none());
            assert!(wb.tensors.get(&live).is_some());
            assert_eq!(wb.tensors.len(), 1);
        }
        // A future/unknown function is not automatically trusted.
        wb.sheet_mut(0).unwrap().cells.set(CellRef::new(30, 0), Cell::formula(Formula::new("=TENSOR.FUTURE(A1)")));
        let _ = add(&wb, 999.);
        assert!(wb.tensor_gc_roots(&[]).is_none());
    }

    #[test]
    fn cancelled_gc_scan_never_supplies_partial_roots() {
        let mut wb = Workbook::new();
        let live = add(&wb, 1.);
        let dead = add(&wb, 2.);
        wb.sheet_mut(0).unwrap().cells.set(CellRef::new(0, 0), Cell::value(Value::from(live.clone())));
        let calls = std::cell::Cell::new(0);
        let stop = || {
            calls.set(calls.get() + 1);
            calls.get() >= 12
        };
        assert!(wb.tensor_gc_roots_until(&[], &stop).is_none());
        assert!(calls.get() >= 12);
        assert!(wb.tensors.get(&live).is_some());
        assert!(wb.tensors.get(&dead).is_some());
        let roots = wb.tensor_gc_roots(&[]).unwrap();
        assert_eq!(roots, BTreeSet::from([live]));
        assert_eq!(wb.tensors.retain_reachable(&roots).unwrap(), 1);
    }

    #[test]
    fn imports_shared_payload_from_clipboard_content() {
        let source = Workbook::new();
        let dest = Workbook::new();
        let key = add(&source, 1.);
        dest.tensors.import_referenced(&source.tensors, &Cell::value(Value::from(key.clone()))).unwrap();
        assert!(Arc::ptr_eq(&source.tensors.get(&key).unwrap(), &dest.tensors.get(&key).unwrap()));
    }

    #[test]
    #[ignore = "explicit release memory benchmark"]
    fn tensor_gc_benchmark() {
        let mut wb = Workbook::new();
        for i in 0..128_u32 {
            let data = Arc::new(TensorBuffer::new(vec![32_768], vec![f64::from(i); 32_768]).unwrap());
            let key = wb.tensors.insert(data).unwrap();
            if i < 32 {
                let cell = Cell { value: Value::from(key), ..Cell::formula(Formula::new("=TENSOR.FULL(\"32768\",1)")) };
                wb.sheet_mut(0).unwrap().cells.set(CellRef::new(i, 0), cell);
            }
        }
        let before = wb.tensors.logical_payload_bytes();
        for _ in 0..100 {
            let mut snapshot = wb.clone();
            let roots = snapshot.tensor_gc_roots(&[]).unwrap();
            assert_eq!(snapshot.tensors.retain_reachable(&roots).unwrap(), 96);
            assert_eq!(snapshot.tensors.logical_payload_bytes(), before / 4);
            std::hint::black_box(snapshot);
        }
        println!("100 sweeps; logical bytes before={before}, after={}", before / 4);
    }
}
