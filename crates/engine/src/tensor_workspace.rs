//! Persistent, inert snapshot links between up to three explicitly connected open workbooks.
//! No formula or automatic refresh opens files. Session binding and refresh consent are never saved.
use crate::cmd::{CommandSpec, cmd, edit, has_doc, str_param};
use crate::{DocState, EngineError, Result, Session};
use gridcraft_core::{CellRef, MAX_COLS, MAX_ROWS, TensorBuffer, Value};
use gridcraft_model::{CalcMode, Cell, DefinedName, MAX_TENSOR_LINKS, TensorLinkRecord, TensorStore, Workbook};
use serde_json::{Value as Json, json};
use std::{collections::HashSet, sync::Arc};

const MAX_DOCUMENTS: usize = 3;
const SNAPSHOT_COMMENT: &str = "Axiomorph tensor snapshot; source binding and auto refresh require explicit session approval.";

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TensorLink {
    source_doc: u64,
    pub(crate) target_doc: u64,
    record: TensorLinkRecord,
    auto: bool,
}

impl TensorLink {
    pub(crate) fn snapshot_key(&self) -> Option<&str> {
        self.record.snapshot.as_text()
    }
}

pub(crate) fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!("file.tensorImport", "Import NumPy Tensor", [], None, "{path, sheet, cell, doc?}", has_doc, import_tensor),
        cmd!(noundo "file.tensorExportValues", "Export Tensor Numeric Snapshot", [], None, "{path, sheet, cell, doc?}", has_doc, export_values),
        cmd!(noundo "file.tensorExport", "Export NumPy Tensor", [], None, "{path, sheet, cell, doc?, name?, count?}", has_doc, export_tensor),
        cmd!(query "workspace.tensorDocuments", "Tensor Workspace Documents", [], None, "{} -> open workbook IDs and titles", has_doc, documents),
        cmd!(query "workspace.tensorLinks", "Tensor Workspace Links", [], None, "{} -> persistent destination links and status", has_doc, links),
        cmd!(
            "workspace.tensorLink",
            "Link Tensor Snapshot",
            [],
            None,
            "{sourceDoc, sourceSheet, sourceCell, targetSheet, targetCell, name}",
            has_doc,
            connect
        ),
        cmd!("workspace.tensorRefresh", "Refresh Tensor Snapshot", [], None, "{name}", has_doc, refresh),
        cmd!("workspace.tensorRebind", "Reconnect Tensor Snapshot", [], None, "{name, sourceDoc, replaceSource?}", has_doc, rebind),
        cmd!(noundo "workspace.tensorAutoRefresh", "Set Tensor Auto Refresh", [], None, "{name, enabled}", has_doc, auto_refresh),
        cmd!("workspace.tensorUnlink", "Disconnect Tensor Snapshot", [], None, "{name} (keeps cell and defined name)", has_doc, unlink),
    ]
}

fn error(s: impl Into<String>) -> EngineError {
    EngineError::Other(s.into())
}

fn required<'a>(p: &'a Json, name: &str) -> Result<&'a str> {
    str_param(p, name).filter(|s| !s.is_empty()).ok_or_else(|| error(format!("Missing {name}")))
}

fn cell(p: &Json, key: &str) -> Result<CellRef> {
    CellRef::parse(required(p, key)?).filter(|c| c.row < MAX_ROWS && c.col < MAX_COLS).ok_or_else(|| error("Invalid cell address"))
}

fn doc(s: &Session, uid: u64) -> Option<&DocState> {
    s.document_index(uid).and_then(|i| s.documents().get(i))
}

fn source_path(d: &DocState) -> Option<String> {
    d.path.as_deref().and_then(crate::io::source_path).and_then(|p| p.to_str().map(str::to_owned))
}

fn top_level(s: &Session) -> Result<()> {
    if s.depth() != 1 {
        return Err(error("Tensor workspace changes require a top-level command"));
    }
    if s.active().is_some_and(|d| s.in_group(d.uid)) {
        return Err(error("Finish the current undo group first"));
    }
    Ok(())
}

fn source(s: &Session, link: &TensorLink) -> Result<Value> {
    let d = doc(s, link.source_doc).ok_or_else(|| error("Source workbook is closed"))?;
    let r = &link.record;
    if s.in_group(d.uid) || d.wb.calc.mode != CalcMode::Automatic {
        return Err(error("Source must be in Automatic calculation mode with no open undo group"));
    }
    if r.source_path.is_some() && source_path(d) != r.source_path {
        return Err(error("Source path changed; reconnect explicitly"));
    }
    let i = d.wb.sheet_index(&r.source_sheet).ok_or_else(|| error("Source sheet no longer exists"))?;
    let v = d.wb.sheet(i).ok_or_else(|| error("Source sheet no longer exists"))?.value(r.source_cell);
    if !v.as_text().is_some_and(|key| d.wb.tensors.get(key).is_some() || gridcraft_functions::valid_tensor_payload(key)) {
        return Err(error("Source cell must contain a valid Axiomorph tensor payload"));
    }
    Ok(v)
}

fn record_matches(d: &DocState, r: &TensorLinkRecord) -> bool {
    let Some(sh) = d.wb.sheet_index(&r.target_sheet).and_then(|i| d.wb.sheet(i)) else { return false };
    let mut names = d.wb.names.iter().filter(|n| n.name.eq_ignore_ascii_case(&r.alias));
    let name_matches = names.next().is_some_and(|n| n.scope.is_none() && n.formula == r.name_formula);
    let name_ok = name_matches && names.next().is_none() && d.wb.table(&r.alias).is_none();
    let payload_ok = r.snapshot.as_text().is_some_and(|key| {
        d.wb.tensors.get(key).is_some() || gridcraft_functions::valid_tensor_payload(key)
    });
    name_ok && payload_ok && sh.cell(r.target_cell).is_some_and(|c| c.formula.is_none() && c.py.is_none() && c.value == r.snapshot)
}

fn binding_present(s: &Session, link: &TensorLink) -> bool {
    doc(s, link.target_doc).is_some_and(|d| d.wb.tensor_links.contains(&link.record))
}

fn target_matches(s: &Session, link: &TensorLink) -> bool {
    doc(s, link.target_doc).is_some_and(|d| d.wb.tensor_links.contains(&link.record) && record_matches(d, &link.record))
}

/// History restores inert workbook data, never session authorization. Drop
/// bindings whose exact destination record/payload no longer matches. Redo
/// can restore the snapshot, but cannot resurrect a discarded binding.
pub(crate) fn reconcile_history(s: &mut Session, uid: u64) {
    s.tensor_links = s.tensor_links.iter().filter(|link| link.target_doc != uid || target_matches(s, link)).cloned().collect();
}

fn binding<'a>(s: &'a Session, uid: u64, record: &TensorLinkRecord) -> Option<&'a TensorLink> {
    s.tensor_links.iter().find(|link| link.target_doc == uid && &link.record == record)
}

fn reaches(links: &[&TensorLink], from: u64, goal: u64, seen: &mut HashSet<u64>) -> bool {
    if from == goal {
        return true;
    }
    if !seen.insert(from) {
        return false;
    }
    links.iter().filter(|l| l.source_doc == from).any(|l| reaches(links, l.target_doc, goal, seen))
}

fn validate_graph(s: &Session, link: &TensorLink) -> Result<()> {
    let existing: Vec<_> = s
        .tensor_links
        .iter()
        .filter(|l| binding_present(s, l) && !(l.target_doc == link.target_doc && l.record.alias.eq_ignore_ascii_case(&link.record.alias)))
        .collect();
    if link.source_doc == link.target_doc || reaches(&existing, link.target_doc, link.source_doc, &mut HashSet::new()) {
        return Err(error("Cross-workbook dependency cycle refused"));
    }
    if existing.len() >= MAX_TENSOR_LINKS {
        return Err(error("Tensor workspace link budget exceeded"));
    }
    let mut participants = HashSet::from([link.source_doc, link.target_doc]);
    for l in existing {
        participants.insert(l.source_doc);
        participants.insert(l.target_doc);
    }
    if participants.len() > MAX_DOCUMENTS {
        return Err(error("This workspace supports at most three participating workbooks"));
    }
    Ok(())
}

/// Conservative document-level dependency graph: a disconnected or stale upstream link
/// prevents publication downstream, even when the exported cell might not use that link.
fn status(s: &Session, link: &TensorLink, depth: usize) -> &'static str {
    if depth > MAX_DOCUMENTS {
        return "cycle";
    }
    if !target_matches(s, link) {
        return "destination_changed";
    }
    let Some(d) = doc(s, link.source_doc) else { return "source_closed" };
    if link.record.source_path.is_some() && source_path(d) != link.record.source_path {
        return "source_changed";
    }
    if !d.wb.tensor_links.iter().all(|r| binding(s, d.uid, r).is_some_and(|l| status(s, l, depth + 1) == "current")) {
        return "upstream_stale";
    }
    match source(s, link) {
        Ok(v) if v == link.record.snapshot => "current",
        Ok(_) => "stale",
        Err(_) => "source_unavailable",
    }
}

fn upstream_ready(s: &Session, uid: u64) -> Result<()> {
    let d = doc(s, uid).ok_or_else(|| error("Source workbook is closed"))?;
    if d.wb.tensor_links.iter().any(|r| binding(s, uid, r).is_none_or(|l| status(s, l, 0) != "current")) {
        return Err(error("Reconnect and refresh upstream links before exporting this tensor"));
    }
    Ok(())
}

fn documents(s: &mut Session, _: &Json) -> Result<Json> {
    Ok(json!(
        s.documents()
            .iter()
            .map(|d| json!({"id":d.uid,"title":d.display_title(),"active":s.active().is_some_and(|x|x.uid==d.uid)}))
            .collect::<Vec<_>>()
    ))
}

fn links(s: &mut Session, _: &Json) -> Result<Json> {
    let d = s.doc()?;
    Ok(json!(
        d.wb.tensor_links
            .iter()
            .map(|r| {
                let bound = binding(s, d.uid, r);
                let state = if !record_matches(d, r) { "destination_changed" } else { bound.map_or("reconnect_required", |l| status(s, l, 0)) };
                json!({
                    "name":r.alias,"sourceDoc":bound.map(|l|l.source_doc),"sourcePath":r.source_path,
                    "sourceSheet":r.source_sheet,"sourceCell":r.source_cell.a1(),
                    "targetSheet":r.target_sheet,"targetCell":r.target_cell.a1(),"status":state,
                    "mode":if bound.is_some_and(|l|l.auto) {"auto_refresh"} else {"manual_snapshot"}
                })
            })
            .collect::<Vec<_>>()
    ))
}

fn ensure_destination(d: &DocState, sheet: usize, at: CellRef, empty: bool) -> Result<()> {
    let sh = d.wb.sheet(sheet).ok_or_else(|| error("Destination sheet is missing"))?;
    if d.wb.calc.mode != CalcMode::Automatic {
        return Err(error("Destination calculation mode must be Automatic"));
    }
    if sh.is_protected() || d.wb.protected_structure || d.wb.structure_password.is_some() || d.read_only_source.is_some() {
        return Err(error("Tensor snapshots cannot modify a protected or read-only workbook or sheet"));
    }
    if sh.merges.iter().any(|r| r.contains(at))
        || sh.spill_ranges.values().any(|r| r.contains(at))
        || sh.table_at(at).is_some()
        || sh.cell_pictures.contains_key(&at)
    {
        return Err(error("Choose an ordinary cell outside tables, merges, pictures and array spills"));
    }
    if empty && (!sh.value(at).is_empty() || sh.cell(at).is_some_and(|c| c.formula.is_some() || c.py.is_some())) {
        return Err(error("Destination cell is occupied; no existing data was overwritten"));
    }
    Ok(())
}

// Explicit file interchange never participates in automatic link refresh.
const MAX_NUMPY_FILE_BYTES: u64 = 66 * 1024 * 1024;

fn tensor_file_kind(path: &str) -> Result<bool> {
    match std::path::Path::new(path).extension().and_then(|ext| ext.to_str()).map(str::to_ascii_lowercase).as_deref() {
        Some("npy") => Ok(false),
        Some("npz") => Ok(true),
        _ => Err(error("Use an explicit .npy or .npz filename")),
    }
}

fn tensor_file_target(s: &Session, p: &Json) -> Result<(usize, CellRef)> {
    top_level(s)?;
    let d = s.doc()?;
    if let Some(uid) = p.get("doc")
        && uid.as_u64() != Some(d.uid)
    {
        return Err(error("The original workbook is no longer active"));
    }
    let si = d.wb.sheet_index(required(p, "sheet")?).ok_or_else(|| error("Worksheet is missing"))?;
    Ok((si, cell(p, "cell")?))
}

fn ensure_import_destination(d: &DocState, si: usize, at: CellRef) -> Result<()> {
    ensure_destination(d, si, at, true)?;
    let sh = d.wb.sheet(si).ok_or_else(|| error("Destination sheet is missing"))?;
    if sh.validations.iter().any(|v| v.ranges.iter().any(|r| r.contains(at))) {
        return Err(error("Choose cells without data validation; tensor imports do not bypass validation"));
    }
    if d.wb.tensor_links.iter().any(|link| link.target_sheet.eq_ignore_ascii_case(&sh.name) && link.target_cell == at) {
        return Err(error("Disconnect the existing tensor link before importing into its destination"));
    }
    Ok(())
}

fn import_tensor(s: &mut Session, p: &Json) -> Result<Json> {
    let (si, start) = tensor_file_target(s, p)?;
    let path = required(p, "path")?;
    let archive = tensor_file_kind(path)?;
    ensure_import_destination(s.doc()?, si, start)?;
    let bytes = crate::io::read_file_limited(path, MAX_NUMPY_FILE_BYTES)?;
    let tensors = if archive {
        axiomorph_tensor::decode_npz(&bytes).map_err(|e| error(e.to_string()))?
    } else {
        vec![("array".to_owned(), axiomorph_tensor::decode_npy(&bytes).map_err(|e| error(e.to_string()))?)]
    };
    drop(bytes);
    // Preflight all cells; NPZ entry names occupy the column next to the tensor handles.
    let mut targets = Vec::with_capacity(tensors.len());
    for (i, _) in tensors.iter().enumerate() {
        let at = start.offset(i as i64, 0).ok_or_else(|| error("Tensor import exceeds the worksheet boundary"))?;
        ensure_import_destination(s.doc()?, si, at)?;
        let name_at = if archive {
            let name_at = at.offset(0, 1).ok_or_else(|| error("NPZ import needs one adjacent column for entry names"))?;
            ensure_import_destination(s.doc()?, si, name_at)?;
            Some(name_at)
        } else {
            None
        };
        targets.push((at, name_at));
    }
    let count = tensors.len();
    edit(s, |cx| {
        for ((name, tensor), (at, name_at)) in tensors.into_iter().zip(targets) {
            let key = cx.wb.tensors.insert(tensor.buffer()).map_err(|e| error(e.to_string()))?;
            let sh = cx.sheet_mut(si)?;
            let mut c = Cell::value(Value::from(key));
            c.style = sh.style_id(at);
            sh.cells.set(at, c);
            if let Some(name_at) = name_at {
                let mut name_cell = Cell::value(Value::from(name));
                name_cell.style = sh.style_id(name_at);
                sh.cells.set(name_at, name_cell);
                cx.touch(si, name_at);
            }
            cx.touch(si, at);
        }
        Ok(())
    })?;
    Ok(json!({"imported":count,"firstCell":start.a1(),"archiveNamesInNextColumn":archive}))
}

fn export_tensor(s: &mut Session, p: &Json) -> Result<Json> {
    let (si, at) = tensor_file_target(s, p)?;
    let path = required(p, "path")?;
    let archive = tensor_file_kind(path)?;
    let d = s.doc()?;
    let sheet = d.wb.sheet(si).ok_or_else(|| error("Worksheet is missing"))?;
    let count = match p.get("count") {
        Some(n) => n.as_u64().filter(|&n| (1..=32).contains(&n)).ok_or_else(|| error("Export count must be 1 to 32"))?,
        None => 1,
    };
    if count > 1 && !archive {
        return Err(error("Multiple tensors require an .npz file"));
    }
    let mut tensors = Vec::with_capacity(count as usize);
    for i in 0..count {
        let cell = at.offset(i as i64, 0).ok_or_else(|| error("Export range exceeds worksheet bounds"))?;
        let value = sheet.value(cell);
        let data =
            value.as_text().and_then(|key| d.wb.tensors.get(key)).ok_or_else(|| error(format!("{} is not a native tensor cell", cell.a1())))?;
        let name = if count == 1 {
            match str_param(p, "name") {
                Some(name) => name.to_owned(),
                None => "array".to_owned(),
            }
        } else {
            let name_cell = cell.offset(0, 1).ok_or_else(|| error("NPZ export requires entry names in the next column"))?;
            sheet.value(name_cell).as_text().filter(|name| !name.is_empty()).ok_or_else(|| error("Missing NPZ entry name"))?.to_owned()
        };
        tensors.push((name, axiomorph_tensor::Tensor::from_buffer(data)));
    }
    let bytes = if archive {
        let named: Vec<_> = tensors.iter().map(|(name, tensor)| (name.as_str(), tensor)).collect();
        axiomorph_tensor::encode_npz(&named)
    } else {
        axiomorph_tensor::encode_npy(&tensors[0].1)
    }
    .map_err(|e| error(e.to_string()))?;
    crate::io::write_new_file(path, &bytes)?;
    Ok(json!({"exported":true,"count":count,"bytes":bytes.len()}))
}

/// Explicitly export an independent, ordinary workbook containing only numeric values.
const MAX_SNAPSHOT_CELLS: usize = 100_000;

fn export_values(s: &mut Session, p: &Json) -> Result<Json> {
    let (si, at) = tensor_file_target(s, p)?;
    let path = required(p, "path")?;
    let ext = std::path::Path::new(path).extension().and_then(|ext| ext.to_str()).map(str::to_ascii_lowercase);
    if !matches!(ext.as_deref(), Some("xlsx" | "csv" | "tsv" | "html")) {
        return Err(error("Numeric snapshots require .xlsx, .csv, .tsv or .html"));
    }
    let d = s.doc()?;
    let source = d.wb.sheet(si).ok_or_else(|| error("Worksheet is missing"))?;
    let value = source.value(at);
    let tensor = value.as_text().and_then(|key| d.wb.tensors.get(key)).ok_or_else(|| error("Choose a native tensor cell"))?;
    let (rows, cols) = match tensor.shape() {
        [] => (1, 1),
        [n] => (*n, 1),
        [r, c] => (*r, *c),
        _ => return Err(error("Numeric snapshots require rank 0–2; reshape or slice explicitly first")),
    };
    if rows > MAX_ROWS as usize || cols > MAX_COLS as usize || tensor.len() > MAX_SNAPSHOT_CELLS {
        return Err(error("Numeric snapshot exceeds worksheet bounds or 100,000 cells; use NPY/NPZ or export a smaller slice"));
    }
    let mut wb = Workbook::new();
    if ext.as_deref() == Some("tsv") {
        wb.csv_delimiter = Some(b'\t');
    }
    let sheet = wb.sheet_mut(0).ok_or_else(|| error("Cannot create snapshot worksheet"))?;
    for (i, &v) in tensor.values().iter().enumerate() {
        sheet.set_cell(CellRef::new((i / cols) as u32, (i % cols) as u32), Cell::value(Value::number(v)));
    }
    let bytes = match ext.as_deref() {
        Some("csv" | "tsv") => crate::io::csv_values_bytes(&wb)?,
        _ => crate::io::save_bytes(&wb, path)?,
    };
    crate::io::write_new_file(path, &bytes)?;
    Ok(json!({"exported":true,"rows":rows,"columns":cols,"bytes":bytes.len(),"valuesOnly":true}))
}

fn selected_source(p: &Json) -> Result<u64> {
    p.get("sourceDoc").and_then(Json::as_u64).ok_or_else(|| error("Choose an open source workbook ID"))
}

fn install_binding(s: &mut Session, link: TensorLink) {
    s.tensor_links.retain(|l| l.target_doc != link.target_doc || !l.record.alias.eq_ignore_ascii_case(&link.record.alias));
    // Removed links and undone edits cannot accumulate an unbounded session registry.
    let live: Vec<_> = s.tensor_links.iter().filter(|l| binding_present(s, l)).cloned().collect();
    s.tensor_links = live;
    s.tensor_links.push(link);
}

fn connect(s: &mut Session, p: &Json) -> Result<Json> {
    top_level(s)?;
    let source_doc = selected_source(p)?;
    let target_doc = s.doc()?.uid;
    let source_sheet = required(p, "sourceSheet")?.to_owned();
    let source_cell = cell(p, "sourceCell")?;
    let target_sheet = required(p, "targetSheet")?;
    let target_cell = cell(p, "targetCell")?;
    let alias = required(p, "name")?.to_owned();
    if alias.len() > 64
        || !alias.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
        || !alias.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        || !crate::cmd::formulas::valid_name(&alias)
    {
        return Err(error("Use a valid workbook name of up to 64 ASCII characters"));
    }
    let d = s.doc()?;
    let si = d.wb.sheet_index(target_sheet).ok_or_else(|| error("Destination sheet is missing"))?;
    ensure_destination(d, si, target_cell, true)?;
    if d.wb.names.iter().any(|n| n.name.eq_ignore_ascii_case(&alias))
        || d.wb.table(&alias).is_some()
        || d.wb
            .tensor_links
            .iter()
            .any(|r| r.alias.eq_ignore_ascii_case(&alias) || (r.target_sheet.eq_ignore_ascii_case(target_sheet) && r.target_cell == target_cell))
    {
        return Err(error("Name or destination is already used"));
    }
    let actual_sheet = d.wb.sheet(si).ok_or_else(|| error("Destination sheet is missing"))?.name.clone();
    let name_formula =
        format!("{}!${}${}", gridcraft_formula::quote_sheet(&actual_sheet), gridcraft_core::col_to_letters(target_cell.col), target_cell.row + 1);
    let mut link = TensorLink {
        source_doc,
        target_doc,
        auto: false,
        record: TensorLinkRecord {
            source_path: doc(s, source_doc).and_then(source_path),
            source_sheet,
            source_cell,
            target_sheet: actual_sheet,
            target_cell,
            alias,
            name_formula,
            snapshot: Value::Empty,
        },
    };
    validate_graph(s, &link)?;
    upstream_ready(s, source_doc)?;
    link.record.snapshot = source(s, &link)?;
    let r = &link.record;
    let payload = r.snapshot.as_text().and_then(|key| doc(s, source_doc)?.wb.tensors.get(key));
    edit(s, |cx| {
        if let Some(data) = payload {
            cx.wb.tensors.insert(data).map_err(|e| error(e.to_string()))?;
        }
        let sh = cx.sheet_mut(si)?;
        let mut c = Cell::value(r.snapshot.clone());
        c.style = sh.style_id(target_cell);
        sh.cells.set(target_cell, c);
        cx.touch(si, target_cell);
        cx.wb.names.push(DefinedName {
            name: r.alias.clone(),
            scope: None,
            formula: r.name_formula.clone(),
            comment: SNAPSHOT_COMMENT.into(),
            hidden: false,
        });
        cx.wb.tensor_links.push(r.clone());
        if !cx.wb.valid_tensor_links() {
            return Err(error("Invalid tensor link metadata or link budget exceeded"));
        }
        cx.recalc_all = true;
        Ok(())
    })?;
    let name = r.alias.clone();
    install_binding(s, link);
    Ok(json!({"name":name,"status":"current","mode":"manual_snapshot"}))
}

fn find_record(s: &Session, p: &Json) -> Result<TensorLinkRecord> {
    let name = required(p, "name")?;
    s.doc()?.wb.tensor_links.iter().find(|r| r.alias.eq_ignore_ascii_case(name)).cloned().ok_or_else(|| error("No persistent link with that name"))
}

fn find_link(s: &Session, p: &Json) -> Result<usize> {
    let uid = s.doc()?.uid;
    let record = find_record(s, p)?;
    s.tensor_links.iter().position(|l| l.target_doc == uid && l.record == record).ok_or_else(|| error("Reconnect this saved tensor link first"))
}

fn rebind(s: &mut Session, p: &Json) -> Result<Json> {
    top_level(s)?;
    let record = find_record(s, p)?;
    let d = s.doc()?;
    if !record_matches(d, &record) {
        return Err(error("Destination cell or name changed; reconnect refused"));
    }
    let source_doc = selected_source(p)?;
    let source_state = doc(s, source_doc).ok_or_else(|| error("Source workbook is closed"))?;
    let path = source_path(source_state);
    if record.source_path.is_some() && record.source_path != path && p.get("replaceSource").and_then(Json::as_bool) != Some(true) {
        return Err(error("Source path differs; select the original file or explicitly replace the source"));
    }
    let mut link = TensorLink { source_doc, target_doc: d.uid, record: record.clone(), auto: false };
    link.record.source_path = path;
    validate_graph(s, &link)?;
    upstream_ready(s, source_doc)?;
    let _ = source(s, &link)?;
    let si = d.wb.sheet_index(&record.target_sheet).ok_or_else(|| error("Destination sheet is missing"))?;
    ensure_destination(d, si, record.target_cell, false)?;
    if link.record != record {
        edit(s, |cx| {
            let saved = cx.wb.tensor_links.iter_mut().find(|r| **r == record).ok_or_else(|| error("Saved link changed"))?;
            *saved = link.record.clone();
            if !cx.wb.valid_tensor_links() {
                return Err(error("Invalid replacement source metadata"));
            }
            Ok(())
        })?;
    }
    let state = status(s, &link, 0);
    let name = link.record.alias.clone();
    install_binding(s, link);
    Ok(json!({"name":name,"status":state,"mode":"manual_snapshot"}))
}

fn auto_refresh(s: &mut Session, p: &Json) -> Result<Json> {
    top_level(s)?;
    let i = find_link(s, p)?;
    let enabled = p.get("enabled").and_then(Json::as_bool).ok_or_else(|| error("Missing enabled boolean"))?;
    if enabled && !matches!(status(s, &s.tensor_links[i], 0), "current" | "stale" | "upstream_stale") {
        return Err(error("Reconnect an intact link before enabling automatic refresh"));
    }
    s.tensor_links[i].auto = enabled;
    Ok(json!({"name":s.tensor_links[i].record.alias,"enabled":enabled}))
}

fn unlink(s: &mut Session, p: &Json) -> Result<Json> {
    top_level(s)?;
    let record = find_record(s, p)?;
    let uid = s.doc()?.uid;
    if s.doc()?.read_only_source.is_some() || s.doc()?.wb.protected_structure || s.doc()?.wb.structure_password.is_some() {
        return Err(error("Cannot modify link metadata in a protected or read-only workbook"));
    }
    edit(s, |cx| {
        cx.wb.tensor_links.retain(|r| r != &record);
        if let Some(name) = cx.wb.names.iter_mut().find(|n| {
            n.scope.is_none() && n.name.eq_ignore_ascii_case(&record.alias) && n.formula == record.name_formula && n.comment == SNAPSHOT_COMMENT
        }) {
            name.comment = "Axiomorph tensor snapshot; disconnected.".into();
        }
        Ok(())
    })?;
    s.tensor_links.retain(|l| l.target_doc != uid || !l.record.alias.eq_ignore_ascii_case(&record.alias));
    Ok(json!({"name":record.alias,"disconnected":true,"snapshotRetained":true}))
}

/// A worker receives only the captured immutable value/payload and target snapshot.
/// Source identity, revision, tensor index, upstream freshness and the exact live binding
/// must still match before its result may be published.
#[derive(Clone)]
pub(crate) struct RefreshPlan {
    link: TensorLink,
    value: Value,
    payload: Option<Arc<TensorBuffer>>,
    source_wb: Arc<Workbook>,
    source_tensors: TensorStore,
    source_revision: u64,
}

impl RefreshPlan {
    fn prepare(s: &Session, link: &TensorLink) -> Result<Self> {
        if !target_matches(s, link) {
            return Err(error("Destination cell or name changed; refresh refused"));
        }
        upstream_ready(s, link.source_doc)?;
        let value = source(s, link)?;
        let d = doc(s, link.target_doc).ok_or_else(|| error("Destination workbook closed"))?;
        let si = d.wb.sheet_index(&link.record.target_sheet).ok_or_else(|| error("Destination sheet is missing"))?;
        ensure_destination(d, si, link.record.target_cell, false)?;
        let src = doc(s, link.source_doc).ok_or_else(|| error("Source workbook is closed"))?;
        let payload = value.as_text().and_then(|key| src.wb.tensors.get(key));
        Ok(Self {
            link: link.clone(),
            value,
            payload,
            source_wb: src.wb.clone(),
            source_tensors: src.wb.tensors.clone(),
            source_revision: src.revision,
        })
    }

    pub(crate) fn target_doc(&self) -> u64 {
        self.link.target_doc
    }

    pub(crate) fn current(&self, s: &Session) -> bool {
        let r = &self.link.record;
        let ready = doc(s, self.link.target_doc)
            .is_some_and(|d| d.wb.sheet_index(&r.target_sheet).is_some_and(|si| ensure_destination(d, si, r.target_cell, false).is_ok()));
        ready
            && s.tensor_links.contains(&self.link)
            && status(s, &self.link, 0) == "stale"
            && doc(s, self.link.source_doc)
                .is_some_and(|d| d.revision == self.source_revision && Arc::ptr_eq(&d.wb, &self.source_wb) && d.wb.tensors == self.source_tensors)
            && source(s, &self.link).is_ok_and(|v| v == self.value)
    }

    pub(crate) fn apply(&self, s: &mut Session) -> Result<()> {
        let r = &self.link.record;
        let d = s.doc()?;
        if !d.wb.tensor_links.contains(r) || !record_matches(d, r) {
            return Err(error("Destination link changed"));
        }
        let si = d.wb.sheet_index(&r.target_sheet).ok_or_else(|| error("Destination sheet is missing"))?;
        ensure_destination(d, si, r.target_cell, false)?;
        edit(s, |cx| {
            if let Some(data) = &self.payload {
                cx.wb.tensors.insert(data.clone()).map_err(|e| error(e.to_string()))?;
            }
            let sh = cx.sheet_mut(si)?;
            let mut c = Cell::value(self.value.clone());
            c.style = sh.style_id(r.target_cell);
            sh.cells.set(r.target_cell, c);
            cx.touch(si, r.target_cell);
            let saved = cx.wb.tensor_links.iter_mut().find(|x| **x == *r).ok_or_else(|| error("Saved link changed"))?;
            saved.snapshot = self.value.clone();
            Ok(())
        })
    }

    pub(crate) fn published(&self, s: &mut Session) {
        if let Some(link) = s.tensor_links.iter_mut().find(|l| **l == self.link) {
            link.record.snapshot = self.value.clone();
        }
    }

    pub(crate) fn pause(&self, s: &mut Session) {
        if let Some(link) = s.tensor_links.iter_mut().find(|l| **l == self.link) {
            link.auto = false;
        }
    }

    pub(crate) fn old_key(&self) -> Option<&str> {
        self.link.snapshot_key()
    }
}

/// A single ready edge is selected in dependency order. Blocked links do not spin or read disk.
pub(crate) fn next_auto_refresh(s: &mut Session) -> Result<Option<RefreshPlan>> {
    if s.depth() != 0 || s.is_recording() || s.macro_debug.is_some() {
        return Ok(None);
    }
    let candidate = s.tensor_links.iter().find(|l| l.auto && !s.in_group(l.target_doc) && status(s, l, 0) == "stale").cloned();
    let Some(link) = candidate else { return Ok(None) };
    match RefreshPlan::prepare(s, &link) {
        Ok(plan) => Ok(Some(plan)),
        Err(e) => {
            if let Some(bound) = s.tensor_links.iter_mut().find(|l| **l == link) {
                bound.auto = false;
            }
            Err(e)
        }
    }
}

fn refresh(s: &mut Session, p: &Json) -> Result<Json> {
    top_level(s)?;
    let i = find_link(s, p)?;
    let plan = RefreshPlan::prepare(s, &s.tensor_links[i])?;
    let name = plan.link.record.alias.clone();
    if plan.value == plan.link.record.snapshot {
        return Ok(json!({"name":name,"status":"current","changed":false}));
    }
    plan.apply(s)?;
    plan.published(s);
    Ok(json!({"name":name,"status":"current","changed":true}))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn set(s: &mut Session, cell: &str, input: &str) {
        s.execute("cell.set", json!({"cell":cell,"input":input})).unwrap();
    }
    fn book(s: &mut Session) -> u64 {
        s.new_workbook();
        s.doc().unwrap().uid
    }
    fn connect_params(uid: u64, src: &str, dst: &str, name: &str) -> Json {
        json!({"sourceDoc":uid,"sourceSheet":"Sheet1","sourceCell":src,"targetSheet":"Sheet1","targetCell":dst,"name":name})
    }
    fn state(s: &mut Session) -> String {
        s.execute("workspace.tensorLinks", json!({})).unwrap()[0]["status"].as_str().unwrap().to_owned()
    }

    #[test]
    fn numpy_import_is_transactional_and_export_refuses_overwrite() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("input.npz");
        let output = dir.path().join("output.npy");
        let archive = dir.path().join("output.npz");
        let t = axiomorph_tensor::Tensor::from_values(&[2], vec![3., 7.]).unwrap();
        std::fs::write(&source, axiomorph_tensor::encode_npz(&[("first", &t), ("second", &t)]).unwrap()).unwrap();
        let mut s = Session::new();
        book(&mut s);
        set(&mut s, "B2", "occupied");
        let params = json!({"path":source,"sheet":"Sheet1","cell":"A1"});
        assert!(s.execute("file.tensorImport", params.clone()).is_err());
        assert!(s.doc().unwrap().wb.tensors.is_empty());
        assert!(s.doc().unwrap().wb.sheet(0).unwrap().value(CellRef::new(0, 0)).is_empty());
        set(&mut s, "B2", "");
        assert_eq!(s.execute("file.tensorImport", params).unwrap()["imported"], 2);
        let sh = s.doc().unwrap().wb.sheet(0).unwrap();
        assert_eq!(sh.value(CellRef::new(0, 1)).as_text(), Some("first"));
        let params = json!({"path":output,"sheet":"Sheet1","cell":"A1"});
        s.execute("file.tensorExport", params.clone()).unwrap();
        assert!(s.execute("file.tensorExport", params).is_err());
        assert_eq!(axiomorph_tensor::decode_npy(&std::fs::read(output).unwrap()).unwrap().values(), vec![3., 7.]);
        s.execute("file.tensorExport", json!({"path":archive,"sheet":"Sheet1","cell":"A1","count":2})).unwrap();
        let exported = axiomorph_tensor::decode_npz(&std::fs::read(archive).unwrap()).unwrap();
        assert_eq!(exported.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>(), vec!["first", "second"]);
        s.execute("edit.undo", json!({})).unwrap();
        assert!(s.doc().unwrap().wb.sheet(0).unwrap().value(CellRef::new(0, 0)).is_empty());
        s.execute("edit.redo", json!({})).unwrap();
        assert!(!s.doc().unwrap().wb.tensors.is_empty());
    }

    #[test]
    fn numeric_snapshot_is_independent_and_no_clobber() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("snapshot.xlsx");
        let mut s = Session::new();
        book(&mut s);
        set(&mut s, "A1", "=TENSOR.FULL(\"2,3\",7)");
        let before = s.doc().unwrap().wb.clone();
        let params = json!({"path":out,"sheet":"Sheet1","cell":"A1"});
        assert_eq!(s.execute("file.tensorExportValues", params.clone()).unwrap()["rows"], 2);
        assert!(s.execute("file.tensorExportValues", params).is_err());
        let (wb, _) = crate::io::open_bytes("snapshot.xlsx", &std::fs::read(&out).unwrap()).unwrap();
        assert!(wb.tensors.is_empty());
        assert_eq!(wb.sheet(0).unwrap().value(CellRef::new(1, 2)), Value::number(7.));
        let tsv = dir.path().join("snapshot.tsv");
        s.execute("file.tensorExportValues", json!({"path":tsv,"sheet":"Sheet1","cell":"A1"})).unwrap();
        let text = std::fs::read_to_string(tsv).unwrap();
        assert!(text.lines().any(|line| line == "7\t7\t7"));
        assert!(Arc::ptr_eq(&before, &s.doc().unwrap().wb));
    }

    #[test]
    fn gc_preserves_undo_redo_and_clipboard_snapshots() {
        let mut s = Session::new();
        book(&mut s);
        set(&mut s, "A1", "=TENSOR.FULL(\"2,2\",2)");
        let at = CellRef::parse("A1").unwrap();
        let old = s.doc().unwrap().wb.sheet(0).unwrap().value(at).as_text().unwrap().to_owned();
        s.execute("edit.copy", json!({"range":"A1"})).unwrap();
        set(&mut s, "A1", "=TENSOR.FULL(\"2,2\",3)");
        assert!(s.doc().unwrap().wb.tensors.get(&old).is_none());
        assert_eq!(s.doc().unwrap().wb.tensors.len(), 1);
        s.execute("edit.undo", json!({})).unwrap();
        assert_eq!(s.doc().unwrap().wb.tensors.get(&old).unwrap().values(), &[2.; 4]);
        s.execute("edit.redo", json!({})).unwrap();
        assert!(s.doc().unwrap().wb.tensors.get(&old).is_none());
        book(&mut s);
        s.execute("edit.pasteSpecial", json!({"what":"values","at":"A1"})).unwrap();
        assert_eq!(s.doc().unwrap().wb.tensors.get(&old).unwrap().values(), &[2.; 4]);
        assert_eq!(s.doc().unwrap().wb.sheet(0).unwrap().value(at), Value::from(old));
        set(&mut s, "B1", "=TENSOR.SUM(A1)");
        assert_eq!(s.doc().unwrap().wb.sheet(0).unwrap().value(CellRef::parse("B1").unwrap()), Value::number(8.));
    }

    #[test]
    fn repeated_tensor_recalculation_reclaims_intermediates() {
        let mut s = Session::new();
        book(&mut s);
        set(&mut s, "A1", "1");
        set(&mut s, "B1", "=TENSOR.ADD(TENSOR.FULL(\"2,2\",A1),TENSOR(1))");
        for i in 2..300 {
            set(&mut s, "A1", &i.to_string());
            let wb = &s.doc().unwrap().wb;
            let value = wb.sheet(0).unwrap().value(CellRef::parse("B1").unwrap());
            assert_eq!(wb.tensors.get(value.as_text().unwrap()).unwrap().values(), &[f64::from(i) + 1.; 4]);
            assert_eq!(wb.tensors.len(), 1);
        }
    }

    #[test]
    fn gc_keeps_a_tensor_needed_by_a_dormant_computed_handle() {
        let mut s = Session::new();
        book(&mut s);
        set(&mut s, "A1", "=TENSOR.FULL(\"2,2\",7)");
        let at = CellRef::parse("A1").unwrap();
        let key = s.doc().unwrap().wb.sheet(0).unwrap().value(at).as_text().unwrap().to_owned();
        let (prefix, digest) = key.split_at(5);
        set(&mut s, "B1", "0");
        set(&mut s, "C1", &format!("=IF(B1=1,TENSOR.SUM(\"{prefix}\"&\"{digest}\"),0)"));
        set(&mut s, "A1", "0");
        assert!(s.doc().unwrap().wb.tensors.get(&key).is_some());
        set(&mut s, "B1", "1");
        let c = CellRef::parse("C1").unwrap();
        assert_eq!(s.doc().unwrap().wb.sheet(0).unwrap().value(c), Value::number(28.));
        set(&mut s, "C1", "0");
        assert!(s.doc().unwrap().wb.tensors.is_empty());
    }

    #[test]
    fn cross_file_refresh_recalculates_named_tensor() {
        let mut s = Session::new();
        let a = book(&mut s);
        set(&mut s, "A1", "=TENSOR.FULL(\"2,2\",2)");
        book(&mut s);
        s.execute("workspace.tensorLink", connect_params(a, "A1", "A1", "InputTensor")).unwrap();
        set(&mut s, "B1", "=TENSOR.SUM(InputTensor)");
        assert_eq!(s.doc().unwrap().wb.sheet(0).unwrap().value(CellRef::parse("B1").unwrap()), Value::number(8.));
        s.set_active(0);
        set(&mut s, "A1", "=TENSOR.FULL(\"2,2\",3)");
        s.set_active(1);
        assert_eq!(state(&mut s), "stale");
        s.execute("workspace.tensorRefresh", json!({"name":"InputTensor"})).unwrap();
        assert_eq!(state(&mut s), "current");
        assert_eq!(s.doc().unwrap().wb.sheet(0).unwrap().value(CellRef::parse("B1").unwrap()), Value::number(12.));
    }

    #[test]
    fn three_file_chain_refuses_cycle_and_stale_upstream() {
        let mut s = Session::new();
        let a = book(&mut s);
        set(&mut s, "A1", "=TENSOR(1)");
        let b = book(&mut s);
        s.execute("workspace.tensorLink", connect_params(a, "A1", "A1", "FromFirst")).unwrap();
        let c = book(&mut s);
        s.execute("workspace.tensorLink", connect_params(b, "A1", "A1", "FromSecond")).unwrap();
        s.set_active(0);
        assert!(s.execute("workspace.tensorLink", connect_params(c, "A1", "A2", "CycleTensor")).is_err());
        set(&mut s, "A1", "=TENSOR(2)");
        s.set_active(2);
        assert_eq!(state(&mut s), "upstream_stale");
        assert!(s.execute("workspace.tensorRefresh", json!({"name":"FromSecond"})).is_err());
        s.set_active(1);
        s.execute("workspace.tensorRefresh", json!({"name":"FromFirst"})).unwrap();
        s.set_active(2);
        s.execute("workspace.tensorRefresh", json!({"name":"FromSecond"})).unwrap();
        assert_eq!(state(&mut s), "current");
    }

    #[test]
    fn occupied_destination_and_modified_snapshot_are_not_overwritten() {
        let mut s = Session::new();
        let a = book(&mut s);
        set(&mut s, "A1", "=TENSOR(1)");
        book(&mut s);
        set(&mut s, "A1", "original");
        assert!(s.execute("workspace.tensorLink", connect_params(a, "A1", "A1", "InputTensor")).is_err());
        s.execute("workspace.tensorLink", connect_params(a, "A1", "A2", "InputTensor")).unwrap();
        set(&mut s, "A2", "edited");
        assert_eq!(state(&mut s), "destination_changed");
        assert!(s.execute("workspace.tensorRefresh", json!({"name":"InputTensor"})).is_err());
        s.execute("workspace.tensorUnlink", json!({"name":"InputTensor"})).unwrap();
        assert_eq!(s.doc().unwrap().wb.sheet(0).unwrap().value(CellRef::parse("A2").unwrap()), Value::from("edited"));
    }

    #[test]
    fn persisted_link_requires_explicit_reconnection_and_retains_snapshot() {
        let mut s = Session::new();
        let a = book(&mut s);
        set(&mut s, "A1", "=TENSOR.FULL(\"2,2\",2)");
        book(&mut s);
        s.execute("workspace.tensorLink", connect_params(a, "A1", "A1", "InputTensor")).unwrap();
        s.execute("workspace.tensorAutoRefresh", json!({"name":"InputTensor","enabled":true})).unwrap();
        let bytes = crate::io::save_bytes(&s.doc().unwrap().wb, "target.json").unwrap();
        let (wb, _) = crate::io::open_bytes("target.json", &bytes).unwrap();
        assert_eq!(wb.tensor_links.len(), 1);
        s.close_document(1);
        s.add_document(DocState::from_saved(wb, None, "Reopened".into(), crate::Trust::Local));
        assert_eq!(state(&mut s), "reconnect_required");
        assert!(next_auto_refresh(&mut s).unwrap().is_none());
        assert!(s.execute("workspace.tensorRefresh", json!({"name":"InputTensor"})).is_err());
        s.execute("workspace.tensorRebind", json!({"name":"InputTensor","sourceDoc":a})).unwrap();
        assert_eq!(state(&mut s), "current");
        assert!(next_auto_refresh(&mut s).unwrap().is_none());
        s.execute("workspace.tensorUnlink", json!({"name":"InputTensor"})).unwrap();
        assert!(s.doc().unwrap().wb.tensor_links.is_empty());
        assert!(!s.doc().unwrap().wb.sheet(0).unwrap().value(CellRef::parse("A1").unwrap()).is_empty());
    }

    #[test]
    fn malformed_link_metadata_and_duplicate_destination_are_refused() {
        let mut s = Session::new();
        let a = book(&mut s);
        set(&mut s, "A1", "=TENSOR(1)");
        book(&mut s);
        s.execute("workspace.tensorLink", connect_params(a, "A1", "A1", "InputTensor")).unwrap();
        let mut wb = (*s.doc().unwrap().wb).clone();
        let original = wb.tensor_links[0].clone();
        wb.tensor_links[0].name_formula = "Sheet1!B2".into();
        assert!(crate::io::save_bytes(&wb, "target.json").is_err());
        let bytes = crate::macros::json_bytes(&wb).unwrap();
        assert!(crate::io::open_bytes("target.json", &bytes).is_err());
        wb.tensor_links[0] = original.clone();
        wb.tensor_links.push(original);
        assert!(crate::io::save_bytes(&wb, "target.json").is_err());
    }

    #[test]
    fn saved_path_mismatch_requires_explicit_replacement() {
        let mut s = Session::new();
        let a = book(&mut s);
        s.doc_mut().unwrap().path = Some("source.json".into());
        set(&mut s, "A1", "=TENSOR(1)");
        book(&mut s);
        s.execute("workspace.tensorLink", connect_params(a, "A1", "A1", "InputTensor")).unwrap();
        let bytes = crate::io::save_bytes(&s.doc().unwrap().wb, "target.json").unwrap();
        assert!(s.doc().unwrap().wb.tensor_links[0].source_path.is_some());
        let (wb, _) = crate::io::open_bytes("target.json", &bytes).unwrap();
        s.close_document(1);
        s.set_active(0);
        s.doc_mut().unwrap().path = Some("moved.json".into());
        s.add_document(DocState::from_saved(wb, None, "Reopened".into(), crate::Trust::Local));
        assert!(s.execute("workspace.tensorRebind", json!({"name":"InputTensor","sourceDoc":a})).is_err());
        s.execute("workspace.tensorRebind", json!({"name":"InputTensor","sourceDoc":a,"replaceSource":true})).unwrap();
        assert_eq!(state(&mut s), "current");
    }

    #[test]
    fn persistent_metadata_pins_snapshot_after_destination_edit() {
        let mut s = Session::new();
        let a = book(&mut s);
        set(&mut s, "A1", "=TENSOR(1)");
        book(&mut s);
        s.execute("workspace.tensorLink", connect_params(a, "A1", "A1", "InputTensor")).unwrap();
        let key = s.doc().unwrap().wb.tensor_links[0].snapshot.as_text().unwrap().to_owned();
        set(&mut s, "A1", "changed");
        assert!(s.doc().unwrap().wb.tensors.get(&key).is_some());
        let bytes = crate::io::save_bytes(&s.doc().unwrap().wb, "target.json").unwrap();
        let (mut wb, _) = crate::io::open_bytes("target.json", &bytes).unwrap();
        assert!(wb.tensors.get(&key).is_some());
        assert_eq!(wb.tensor_links.len(), 1);
        let unused = wb.tensors.insert(Arc::new(TensorBuffer::new(vec![1], vec![99.]).unwrap())).unwrap();
        let roots = wb.tensor_gc_roots(&[]).unwrap();
        assert!(roots.contains(&key));
        assert!(!roots.contains(&unused));
        wb.tensors.retain_reachable(&roots).unwrap();
        assert!(wb.tensors.get(&key).is_some());
    }

    #[test]
    fn auto_refresh_plan_rejects_changed_source_and_preserves_upstream_order() {
        let mut s = Session::new();
        let a = book(&mut s);
        set(&mut s, "A1", "=TENSOR(1)");
        let b = book(&mut s);
        s.execute("workspace.tensorLink", connect_params(a, "A1", "A1", "FromFirst")).unwrap();
        s.execute("workspace.tensorAutoRefresh", json!({"name":"FromFirst","enabled":true})).unwrap();
        book(&mut s);
        s.execute("workspace.tensorLink", connect_params(b, "A1", "A1", "FromSecond")).unwrap();
        s.execute("workspace.tensorAutoRefresh", json!({"name":"FromSecond","enabled":true})).unwrap();
        s.set_active(0);
        set(&mut s, "A1", "=TENSOR(2)");
        let plan = next_auto_refresh(&mut s).unwrap().unwrap();
        assert_eq!(plan.target_doc(), b);
        assert!(plan.current(&s));
        set(&mut s, "A1", "=TENSOR(3)");
        assert!(!plan.current(&s));
        let plan = next_auto_refresh(&mut s).unwrap().unwrap();
        s.set_active(1);
        plan.apply(&mut s).unwrap();
        plan.published(&mut s);
        let next = next_auto_refresh(&mut s).unwrap().unwrap();
        assert_ne!(next.target_doc(), b);
    }

    #[test]
    fn undo_redo_does_not_restore_auto_refresh_consent() {
        let mut s = Session::new();
        let a = book(&mut s);
        set(&mut s, "A1", "=TENSOR(1)");
        book(&mut s);
        s.execute("workspace.tensorLink", connect_params(a, "A1", "A1", "InputTensor")).unwrap();
        s.execute("workspace.tensorAutoRefresh", json!({"name":"InputTensor","enabled":true})).unwrap();
        s.execute("edit.undo", json!({})).unwrap();
        assert!(s.doc().unwrap().wb.tensor_links.is_empty());
        assert!(s.tensor_links.is_empty());
        s.set_active(0);
        set(&mut s, "A1", "=TENSOR(2)");
        s.set_active(1);
        s.execute("edit.redo", json!({})).unwrap();
        assert_eq!(state(&mut s), "reconnect_required");
        assert!(next_auto_refresh(&mut s).unwrap().is_none());
        assert!(s.execute("workspace.tensorRefresh", json!({"name":"InputTensor"})).is_err());
        s.execute("workspace.tensorRebind", json!({"name":"InputTensor","sourceDoc":a})).unwrap();
        assert_eq!(state(&mut s), "stale");
        assert!(next_auto_refresh(&mut s).unwrap().is_none());
        s.execute("workspace.tensorRefresh", json!({"name":"InputTensor"})).unwrap();
        assert_eq!(state(&mut s), "current");
    }

    #[test]
    fn missing_destination_payload_refuses_refresh() {
        let mut s = Session::new();
        let a = book(&mut s);
        set(&mut s, "A1", "=TENSOR(1)");
        book(&mut s);
        s.execute("workspace.tensorLink", connect_params(a, "A1", "A1", "InputTensor")).unwrap();
        s.set_active(0);
        set(&mut s, "A1", "=TENSOR(2)");
        s.set_active(1);
        let d = s.doc_mut().unwrap();
        let before = d.wb.sheet(0).unwrap().value(CellRef::new(0, 0));
        // Deliberately simulate a corrupt destination index in memory.
        Arc::make_mut(&mut d.wb).tensors = TensorStore::default();
        assert_eq!(state(&mut s), "destination_changed");
        assert!(s.execute("workspace.tensorRefresh", json!({"name":"InputTensor"})).is_err());
        assert!(s.execute("workspace.tensorAutoRefresh", json!({"name":"InputTensor","enabled":true})).is_err());
        assert_eq!(s.doc().unwrap().wb.sheet(0).unwrap().value(CellRef::new(0, 0)), before);
    }

    #[test]
    fn closing_source_never_reopens_it() {
        let mut s = Session::new();
        let a = book(&mut s);
        set(&mut s, "A1", "=TENSOR(1)");
        book(&mut s);
        s.execute("workspace.tensorLink", connect_params(a, "A1", "A1", "InputTensor")).unwrap();
        s.close_document(0);
        assert_eq!(state(&mut s), "source_closed");
        assert!(s.execute("workspace.tensorRefresh", json!({"name":"InputTensor"})).is_err());
        assert_eq!(s.documents().len(), 1);
    }
}

#[cfg(test)]
#[test]
fn large_tensor_snapshot_transfers_payload_and_json_roundtrips() {
    let mut s = Session::new();
    s.new_workbook();
    let a = s.doc().unwrap().uid;
    s.execute("cell.set", json!({"cell":"A1","input":"=TENSOR.FULL(\"100,100\",7)"})).unwrap();
    s.new_workbook();
    s.execute(
        "workspace.tensorLink",
        json!({"sourceDoc":a,"sourceSheet":"Sheet1","sourceCell":"A1","targetSheet":"Sheet1","targetCell":"A1","name":"LargeTensor"}),
    )
    .unwrap();
    let wb = &s.doc().unwrap().wb;
    let v = wb.sheet(0).unwrap().value(CellRef::parse("A1").unwrap());
    assert_eq!(wb.tensors.get(v.as_text().unwrap()).unwrap().len(), 10_000);
    assert!(crate::io::save_bytes(wb, "large.xlsx").is_err());
    let bytes = crate::io::save_bytes(wb, "large.json").unwrap();
    let (reopened, _) = crate::io::open_bytes("large.json", &bytes).unwrap();
    assert_eq!(reopened.tensors.get(v.as_text().unwrap()).unwrap().values()[9999], 7.);
}
