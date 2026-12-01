//! Explicit snapshot links between up to three open workbooks.
//! The formula evaluator never opens files. Link metadata is session-only; snapshots
//! and normal defined names are workbook data and participate in ordinary undo.
use crate::cmd::{CommandSpec, cmd, edit, has_doc, str_param};
use crate::{DocState, EngineError, Result, Session};
use gridcraft_core::{CellRef, MAX_COLS, MAX_ROWS, Value};
use gridcraft_model::{CalcMode, Cell, DefinedName};
use serde_json::{Value as Json, json};
use std::collections::HashSet;

const MAX_LINKS: usize = 32;
const MAX_DOCUMENTS: usize = 3;
const SNAPSHOT_COMMENT: &str = "Axiomorph tensor snapshot; refresh requires an explicitly connected session link.";

#[derive(Clone, Debug)]
pub(crate) struct TensorLink {
    source_doc: u64,
    source_sheet: String,
    source_cell: CellRef,
    pub(crate) target_doc: u64,
    target_sheet: String,
    target_cell: CellRef,
    alias: String,
    name_formula: String,
    snapshot: Value,
}

impl TensorLink {
    pub(crate) fn snapshot_key(&self) -> Option<&str> {
        self.snapshot.as_text()
    }
}

pub(crate) fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(query "workspace.tensorDocuments", "Tensor Workspace Documents", [], None, "{} -> open workbook IDs and titles", has_doc, documents),
        cmd!(query "workspace.tensorLinks", "Tensor Workspace Links", [], None, "{} -> current destination links and status", has_doc, links),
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
        cmd!(noundo "workspace.tensorUnlink", "Disconnect Tensor Snapshot", [], None, "{name} (keeps cell and defined name)", has_doc, unlink),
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

/// These commands are explicit session operations, never an action embedded in a formula or
/// a nested workbook script. They may also be invoked by the user's trusted control client.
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
    if d.wb.calc.mode != CalcMode::Automatic {
        return Err(error("Source calculation mode must be Automatic"));
    }
    let i = d.wb.sheet_index(&link.source_sheet).ok_or_else(|| error("Source sheet no longer exists"))?;
    let v = d.wb.sheet(i).ok_or_else(|| error("Source sheet no longer exists"))?.value(link.source_cell);
    if !v.as_text().is_some_and(|key| d.wb.tensors.get(key).is_some() || gridcraft_functions::valid_tensor_payload(key)) {
        return Err(error("Source cell must contain a valid Axiomorph tensor payload"));
    }
    Ok(v)
}

fn target_matches(s: &Session, link: &TensorLink) -> bool {
    let Some(d) = doc(s, link.target_doc) else { return false };
    let Some(sh) = d.wb.sheet_index(&link.target_sheet).and_then(|i| d.wb.sheet(i)) else { return false };
    let name_ok = d.wb.names.iter().any(|n| n.scope.is_none() && n.name.eq_ignore_ascii_case(&link.alias) && n.formula == link.name_formula);
    name_ok && sh.cell(link.target_cell).is_some_and(|c| c.formula.is_none() && c.py.is_none() && c.value == link.snapshot)
}

fn reaches(links: &[TensorLink], from: u64, goal: u64, seen: &mut HashSet<u64>) -> bool {
    if from == goal {
        return true;
    }
    if !seen.insert(from) {
        return false;
    }
    links.iter().filter(|l| l.source_doc == from).any(|l| reaches(links, l.target_doc, goal, seen))
}

/// Conservative document-level dependency graph: any stale input to a source workbook
/// makes its exported tensors stale, even if a particular tensor does not use that input.
fn status(s: &Session, link: &TensorLink, depth: usize) -> &'static str {
    if depth > MAX_DOCUMENTS {
        return "cycle";
    }
    if !target_matches(s, link) {
        return "destination_changed";
    }
    if doc(s, link.source_doc).is_none() {
        return "source_closed";
    }
    if s.tensor_links.iter().filter(|x| x.target_doc == link.source_doc).any(|x| status(s, x, depth + 1) != "current") {
        return "upstream_stale";
    }
    match source(s, link) {
        Ok(v) if v == link.snapshot => "current",
        Ok(_) => "stale",
        Err(_) => "source_unavailable",
    }
}

fn upstream_ready(s: &Session, uid: u64) -> Result<()> {
    if s.tensor_links.iter().filter(|l| l.target_doc == uid).any(|l| status(s, l, 0) != "current") {
        return Err(error("Refresh upstream links in dependency order before exporting this tensor"));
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
    let uid = s.doc()?.uid;
    Ok(json!(
        s.tensor_links
            .iter()
            .filter(|l| l.target_doc == uid)
            .map(|l| json!({
                "name":l.alias,"sourceDoc":l.source_doc,"sourceSheet":l.source_sheet,"sourceCell":l.source_cell.a1(),
                "targetSheet":l.target_sheet,"targetCell":l.target_cell.a1(),"status":status(s,l,0),
                "mode":"manual_snapshot"
            }))
            .collect::<Vec<_>>()
    ))
}

fn ensure_destination(d: &DocState, sheet: usize, at: CellRef, empty: bool) -> Result<()> {
    let sh = d.wb.sheet(sheet).ok_or_else(|| error("Destination sheet is missing"))?;
    if d.wb.calc.mode != CalcMode::Automatic {
        return Err(error("Destination calculation mode must be Automatic"));
    }
    if sh.is_protected() || d.wb.structure_password.is_some() {
        return Err(error("Tensor snapshots cannot modify a protected workbook or sheet"));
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

fn connect(s: &mut Session, p: &Json) -> Result<Json> {
    top_level(s)?;
    let source_doc = p.get("sourceDoc").and_then(Json::as_u64).ok_or_else(|| error("Choose an open source workbook ID"))?;
    let target_doc = s.doc()?.uid;
    if source_doc == target_doc || reaches(&s.tensor_links, target_doc, source_doc, &mut HashSet::new()) {
        return Err(error("Cross-workbook dependency cycle refused"));
    }
    if s.tensor_links.len() >= MAX_LINKS {
        return Err(error("Tensor workspace link budget exceeded"));
    }
    let mut participants = HashSet::from([source_doc, target_doc]);
    for l in &s.tensor_links {
        participants.insert(l.source_doc);
        participants.insert(l.target_doc);
    }
    if participants.len() > MAX_DOCUMENTS {
        return Err(error("This workspace supports at most three participating workbooks"));
    }
    upstream_ready(s, source_doc)?;
    let source_sheet = required(p, "sourceSheet")?.to_owned();
    let source_cell = cell(p, "sourceCell")?;
    let target_sheet = required(p, "targetSheet")?.to_owned();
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
    let si = d.wb.sheet_index(&target_sheet).ok_or_else(|| error("Destination sheet is missing"))?;
    ensure_destination(d, si, target_cell, true)?;
    if d.wb.names.iter().any(|n| n.name.eq_ignore_ascii_case(&alias))
        || d.wb.table(&alias).is_some()
        || s.tensor_links.iter().any(|l| {
            l.target_doc == target_doc
                && (l.alias.eq_ignore_ascii_case(&alias) || (l.target_sheet.eq_ignore_ascii_case(&target_sheet) && l.target_cell == target_cell))
        })
    {
        return Err(error("Name or destination is already used"));
    }
    let actual_sheet = d.wb.sheet(si).ok_or_else(|| error("Destination sheet is missing"))?.name.clone();
    let name_formula =
        format!("{}!${}${}", gridcraft_formula::quote_sheet(&actual_sheet), gridcraft_core::col_to_letters(target_cell.col), target_cell.row + 1);
    let mut link = TensorLink {
        source_doc,
        source_sheet,
        source_cell,
        target_doc,
        target_sheet: actual_sheet,
        target_cell,
        alias,
        name_formula,
        snapshot: Value::Empty,
    };
    link.snapshot = source(s, &link)?;
    let payload = link.snapshot.as_text().and_then(|key| doc(s, link.source_doc)?.wb.tensors.get(key));
    edit(s, |cx| {
        if let Some(data) = payload {
            cx.wb.tensors.insert(data).map_err(|e| error(e.to_string()))?;
        }
        let sh = cx.sheet_mut(si)?;
        let mut c = Cell::value(link.snapshot.clone());
        c.style = sh.style_id(target_cell);
        sh.cells.set(target_cell, c);
        cx.touch(si, target_cell);
        cx.wb.names.push(DefinedName {
            name: link.alias.clone(),
            scope: None,
            formula: link.name_formula.clone(),
            comment: SNAPSHOT_COMMENT.into(),
            hidden: false,
        });
        cx.recalc_all = true;
        Ok(())
    })?;
    let name = link.alias.clone();
    s.tensor_links.push(link);
    Ok(json!({"name":name,"status":"current","mode":"manual_snapshot"}))
}

fn find_link(s: &Session, p: &Json) -> Result<usize> {
    let uid = s.doc()?.uid;
    let name = required(p, "name")?;
    s.tensor_links
        .iter()
        .position(|l| l.target_doc == uid && l.alias.eq_ignore_ascii_case(name))
        .ok_or_else(|| error("No session link with that name"))
}

fn refresh(s: &mut Session, p: &Json) -> Result<Json> {
    top_level(s)?;
    let i = find_link(s, p)?;
    let link = s.tensor_links[i].clone();
    if !target_matches(s, &link) {
        return Err(error("Destination cell or name changed; refresh refused"));
    }
    upstream_ready(s, link.source_doc)?;
    let value = source(s, &link)?;
    let d = s.doc()?;
    let si = d.wb.sheet_index(&link.target_sheet).ok_or_else(|| error("Destination sheet is missing"))?;
    ensure_destination(d, si, link.target_cell, false)?;
    if value == link.snapshot {
        return Ok(json!({"name":link.alias,"status":"current","changed":false}));
    }
    let payload = value.as_text().and_then(|key| doc(s, link.source_doc)?.wb.tensors.get(key));
    edit(s, |cx| {
        if let Some(data) = payload {
            cx.wb.tensors.insert(data).map_err(|e| error(e.to_string()))?;
        }
        let sh = cx.sheet_mut(si)?;
        let mut c = Cell::value(value.clone());
        c.style = sh.style_id(link.target_cell);
        sh.cells.set(link.target_cell, c);
        cx.touch(si, link.target_cell);
        Ok(())
    })?;
    s.tensor_links[i].snapshot = value;
    Ok(json!({"name":link.alias,"status":"current","changed":true}))
}

fn unlink(s: &mut Session, p: &Json) -> Result<Json> {
    top_level(s)?;
    let i = find_link(s, p)?;
    let link = s.tensor_links.remove(i);
    Ok(json!({"name":link.alias,"disconnected":true,"snapshotRetained":true}))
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
