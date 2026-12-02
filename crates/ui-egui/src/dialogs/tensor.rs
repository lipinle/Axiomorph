//! Bounded tensor inspector and explicit cross-workbook snapshot controls.
use super::{Dialog, Json, SheetApp, json};
use egui::{Color32, RichText, Ui};
use gridcraft_engine::core::{CellRef, TENSOR_REFERENCE_PREFIX, TensorBuffer};
use std::sync::Arc;

const PAGE_ROWS: usize = 12;
const PAGE_COLS: usize = 8;

pub(super) fn open(app: &SheetApp, workspace: bool) -> Option<Dialog> {
    let doc = app.session.active()?;
    let sheet = doc.wb.active()?.name.clone();
    let at = doc.selection.active.a1();
    let (name, title) = if workspace { ("tensorWorkspace", "Tensor Workspace") } else { ("tensorExplorer", "Tensor Explorer") };
    Some(Dialog::custom(
        name,
        title,
        json!({
            "doc":doc.uid,"sheet":sheet,"cell":at,"rowAxis":0,"colAxis":1,
            "coordinates":[],"rowPage":0,"colPage":0,"heatmap":false,
            "sourceDoc":0,"sourceSheet":"","sourceCell":"A1","targetCell":at,"alias":"InputTensor"
        }),
    ))
}

fn text(d: &Dialog, key: &str) -> String {
    d.values.get(key).and_then(Json::as_str).unwrap_or_default().to_owned()
}
fn number(d: &Dialog, key: &str) -> usize {
    d.values.get(key).and_then(Json::as_u64).and_then(|n| usize::try_from(n).ok()).unwrap_or(0)
}
fn set(d: &mut Dialog, key: &str, value: Json) {
    d.values.insert(key.into(), value);
}
fn close(ui: &mut Ui, open: &mut bool) {
    ui.separator();
    if ui.button("Close").clicked() {
        *open = false;
    }
}

fn doc_uid(d: &Dialog) -> Option<u64> {
    d.values.get("doc").and_then(Json::as_u64)
}
fn pinned_doc<'a>(app: &'a SheetApp, d: &Dialog) -> Option<&'a gridcraft_engine::DocState> {
    let uid = doc_uid(d)?;
    app.session.documents().iter().find(|x| x.uid == uid)
}
fn edit_field(ui: &mut Ui, d: &mut Dialog, key: &str, label: &str) {
    let mut value = text(d, key);
    ui.horizontal(|ui| {
        ui.label(label);
        ui.add(egui::TextEdit::singleline(&mut value).desired_width(180.).char_limit(255));
    });
    set(d, key, json!(value));
}
fn sheet_choice(ui: &mut Ui, d: &mut Dialog, key: &str, label: &str, names: &[String]) {
    let mut selected = text(d, key);
    if !names.contains(&selected) {
        selected = names.first().cloned().unwrap_or_default();
    }
    ui.horizontal(|ui| {
        ui.label(label);
        egui::ComboBox::from_id_salt(key).selected_text(&selected).show_ui(ui, |ui| {
            for n in names {
                ui.selectable_value(&mut selected, n.clone(), n);
            }
        });
    });
    set(d, key, json!(selected));
}

fn selected_tensor(app: &SheetApp, d: &Dialog) -> Option<(String, Arc<TensorBuffer>)> {
    let doc = pinned_doc(app, d)?;
    let sh = doc.wb.sheet(doc.wb.sheet_index(&text(d, "sheet"))?)?;
    let at = CellRef::parse(&text(d, "cell"))?;
    let value = sh.value(at);
    let key = value.as_text()?.to_owned();
    if !key.starts_with(TENSOR_REFERENCE_PREFIX) {
        return None;
    }
    Some((key.clone(), doc.wb.tensors.get(&key)?))
}

/// A rank-zero scalar has one cell; a vector is displayed as one column.
fn plane(shape: &[usize], row_axis: usize, col_axis: usize) -> Option<(usize, usize)> {
    match shape {
        [] => Some((1, 1)),
        [n] => Some((*n, 1)),
        _ if row_axis < shape.len() && col_axis < shape.len() && row_axis != col_axis => Some((shape[row_axis], shape[col_axis])),
        _ => None,
    }
}
fn index(shape: &[usize], coords: &[usize], row_axis: usize, col_axis: usize, row: usize, col: usize) -> Option<usize> {
    let (rows, cols) = plane(shape, row_axis, col_axis)?;
    if row >= rows || col >= cols || coords.len() != shape.len() {
        return None;
    }
    let mut offset = 0_usize;
    for (i, &dim) in shape.iter().enumerate() {
        let v = if shape.len() == 1 || i == row_axis {
            row
        } else if i == col_axis {
            col
        } else {
            coords[i]
        };
        if v >= dim {
            return None;
        }
        offset = offset.checked_mul(dim)?.checked_add(v)?;
    }
    Some(offset)
}

fn axis_choice(ui: &mut Ui, id: &str, label: &str, axis: &mut usize, rank: usize) {
    ui.label(label);
    egui::ComboBox::from_id_salt(id).selected_text(format!("Axis {}", *axis + 1)).show_ui(ui, |ui| {
        for i in 0..rank {
            ui.selectable_value(axis, i, format!("Axis {}", i + 1));
        }
    });
}
fn page_control(ui: &mut Ui, label: &str, page: &mut usize, n: usize, size: usize) {
    let pages = n.div_ceil(size).max(1);
    *page = (*page).min(pages - 1);
    ui.horizontal(|ui| {
        ui.label(label);
        let mut selected = *page + 1;
        ui.add(egui::DragValue::new(&mut selected).range(1..=pages).speed(1.));
        *page = selected.clamp(1, pages) - 1;
        ui.label(format!("/ {pages}"));
        if ui.add_enabled(*page > 0, egui::Button::new("‹")).clicked() {
            *page -= 1;
        }
        if ui.add_enabled(*page + 1 < pages, egui::Button::new("›")).clicked() {
            *page += 1;
        }
    });
}

// The clipboard contains only the displayed slice page, not the backing tensor.
fn page_tsv(rows: std::ops::Range<usize>, cols: std::ops::Range<usize>, value: impl Fn(usize, usize) -> Option<f64>) -> String {
    let mut result = String::new();
    for (i, r) in rows.enumerate() {
        if i != 0 {
            result.push('\n');
        }
        for (j, c) in cols.clone().enumerate() {
            if j != 0 {
                result.push('\t');
            }
            if let Some(v) = value(r, c) {
                result.push_str(&format!("{v:.17e}"));
            }
        }
    }
    result
}

// Normalize only when direct subtraction would overflow; preserve small differences.
fn plot_fraction(value: f64, lo: f64, hi: f64) -> f32 {
    let scale = lo.abs().max(hi.abs());
    if lo == hi || scale == 0. {
        return 0.5;
    }
    let direct_span = hi - lo;
    if direct_span.is_finite() && direct_span > 0. {
        return ((value - lo) / direct_span).clamp(0., 1.) as f32;
    }
    let span = hi / scale - lo / scale;
    if span == 0. {
        return 0.5;
    }
    ((value / scale - lo / scale) / span).clamp(0., 1.) as f32
}

fn visible_line(ui: &mut Ui, values: &[f64], label: &str, first: usize) {
    if values.is_empty() {
        return;
    }
    let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    ui.label(format!("{label} {}–{} · {lo:.6e} … {hi:.6e}", first + 1, first + values.len()));
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width().max(16.), 100.), egui::Sense::hover());
    let rect = rect.shrink(4.);
    let painter = ui.painter();
    let color = ui.visuals().text_color();
    let last = values.len().saturating_sub(1).max(1) as f32;
    let points: Vec<_> = values
        .iter()
        .enumerate()
        .map(|(i, &v)| egui::pos2(rect.left() + rect.width() * i as f32 / last, rect.bottom() - rect.height() * plot_fraction(v, lo, hi)))
        .collect();
    for pair in points.windows(2) {
        painter.line_segment([pair[0], pair[1]], egui::Stroke::new(1.5, color));
    }
    for point in points {
        painter.circle_filled(point, 2.5, color);
    }
    if lo <= 0. && hi >= 0. && lo != hi {
        let y = rect.bottom() - rect.height() * plot_fraction(0., lo, hi);
        painter.line_segment([egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)], egui::Stroke::new(0.5, color));
    }
}

const HISTOGRAM_BINS: usize = 12;

fn histogram(values: &[f64]) -> Option<([usize; HISTOGRAM_BINS], f64, f64)> {
    if values.is_empty() {
        return None;
    }
    let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut bins = [0; HISTOGRAM_BINS];
    for &value in values {
        let bin = ((plot_fraction(value, lo, hi) * HISTOGRAM_BINS as f32) as usize).min(HISTOGRAM_BINS - 1);
        bins[bin] += 1;
    }
    Some((bins, lo, hi))
}

fn visible_histogram(ui: &mut Ui, values: &[f64]) {
    let Some((bins, lo, hi)) = histogram(values) else { return };
    let max = bins.iter().copied().max().unwrap_or(1).max(1);
    ui.label(format!("Visible page histogram · {} values · {lo:.6e} … {hi:.6e}", values.len()));
    if lo == hi {
        ui.label("All displayed values are equal.");
        return;
    }
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width().max(16.), 104.), egui::Sense::hover());
    let rect = rect.shrink(4.);
    let width = rect.width() / HISTOGRAM_BINS as f32;
    let color = ui.visuals().text_color();
    for (i, count) in bins.into_iter().enumerate() {
        let left = rect.left() + i as f32 * width;
        let bar = egui::Rect::from_min_max(
            egui::pos2(left, rect.bottom() - rect.height() * count as f32 / max as f32),
            egui::pos2(left + width * 0.85, rect.bottom()),
        );
        ui.painter().rect_filled(bar, 0., color);
        let hover = egui::Rect::from_min_max(egui::pos2(left, rect.top()), egui::pos2(left + width, rect.bottom()));
        ui.interact(hover, ui.scope_id().with(("tensor_histogram", i)), egui::Sense::hover()).on_hover_text(format!("Bin {}: {count} values", i + 1));
    }
    ui.label(format!("Maximum bin count: {max} · 12 equal-width bins"));
}

fn page_plot(ui: &mut Ui, d: &mut Dialog, rows: std::ops::Range<usize>, cols: std::ops::Range<usize>, value: impl Fn(usize, usize) -> Option<f64>) {
    let mut mode = number(d, "plotMode").min(3);
    let labels = ["None", "Row profile", "Column profile", "Histogram"];
    ui.horizontal_wrapped(|ui| {
        ui.label("Scientific preview");
        egui::ComboBox::from_id_salt("tensor_plot_mode").selected_text(labels[mode]).show_ui(ui, |ui| {
            for (i, label) in labels.iter().enumerate() {
                ui.selectable_value(&mut mode, i, *label);
            }
        });
    });
    set(d, "plotMode", json!(mode));
    match mode {
        1 | 2 => {
            let range = if mode == 1 { &rows } else { &cols };
            let key = if mode == 1 { "plotRowIndex" } else { "plotColIndex" };
            let mut selected = number(d, key).clamp(range.start, range.end - 1) + 1;
            ui.horizontal(|ui| {
                ui.label(if mode == 1 { "Row" } else { "Column" });
                ui.add(egui::DragValue::new(&mut selected).range(range.start + 1..=range.end));
            });
            let selected = selected.clamp(range.start + 1, range.end) - 1;
            set(d, key, json!(selected));
            let (points, label, first): (Vec<_>, _, _) = if mode == 1 {
                (cols.clone().filter_map(|c| value(selected, c)).collect(), "Columns", cols.start)
            } else {
                (rows.clone().filter_map(|r| value(r, selected)).collect(), "Rows", rows.start)
            };
            let expected = if mode == 1 { cols.len() } else { rows.len() };
            if points.len() == expected {
                visible_line(ui, &points, label, first);
            }
        }
        3 => {
            let mut points = Vec::with_capacity(rows.len() * cols.len());
            for r in rows {
                for c in cols.clone() {
                    if let Some(v) = value(r, c) {
                        points.push(v);
                    }
                }
            }
            visible_histogram(ui, &points);
        }
        _ => {}
    }
}

fn stats(t: &TensorBuffer) -> Json {
    let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &x in t.values() {
        min = min.min(x);
        max = max.max(x);
    }
    // Scale before summing to avoid overflow from intermediate totals.
    let scale = min.abs().max(max.abs());
    let mean = if scale == 0. {
        0.
    } else {
        let sum = t.values().iter().map(|x| x / scale).sum::<f64>();
        (sum / t.len() as f64).clamp(-1., 1.) * scale
    };
    json!({"min":min,"max":max,"mean":mean})
}

fn heat_color(x: f64, lo: f64, hi: f64) -> Color32 {
    let p = plot_fraction(x, lo, hi);
    Color32::from_rgb((45. + 200. * p) as u8, (91. + 135. * p) as u8, (160. + 70. * p) as u8)
}

// Reuse a single scroll ID, resetting only when the page geometry changes.
fn preview_scroll_changed(d: &mut Dialog, key: Json) -> bool {
    if d.values.get("previewScrollKey") == Some(&key) {
        return false;
    }
    set(d, "previewScrollKey", key);
    true
}

pub(super) fn explorer(app: &mut SheetApp, ui: &mut Ui, d: &mut Dialog, open: &mut bool) {
    let Some(doc) = pinned_doc(app, d) else {
        ui.label("The original workbook is closed.");
        close(ui, open);
        return;
    };
    ui.strong(doc.display_title());
    let names: Vec<_> = doc.wb.sheets.iter().map(|s| s.name.clone()).collect();
    sheet_choice(ui, d, "sheet", "Worksheet", &names);
    edit_field(ui, d, "cell", "Tensor cell");
    if let Some(active) = app.session.active().filter(|x| Some(x.uid) == doc_uid(d))
        && ui.button("Use current selection").clicked()
    {
        set(d, "cell", json!(active.selection.active.a1()));
        if let Some(sh) = active.wb.active() {
            set(d, "sheet", json!(sh.name));
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    numpy_interchange(app, ui, d);
    let Some((key, t)) = selected_tensor(app, d) else {
        ui.label("Select a cell containing a native AXT2 tensor. Convert an old AXT1 tensor with =TENSOR(cell).");
        close(ui, open);
        return;
    };
    let shape = t.shape();
    let rank = shape.len();
    let shape_text = if rank == 0 { "scalar".to_owned() } else { shape.iter().map(usize::to_string).collect::<Vec<_>>().join(" × ") };
    ui.horizontal_wrapped(|ui| {
        ui.strong(format!("Shape: {shape_text}"));
        ui.label(format!("Rank: {rank}"));
        ui.label(format!("Elements: {}", t.len()));
        ui.label(format!("Float64 · {:.2} MiB", t.len() as f64 * 8. / 1048576.));
    });
    if text(d, "lastTensor") != key {
        set(d, "lastTensor", json!(key));
        set(d, "rowPage", json!(0));
        set(d, "colPage", json!(0));
        set(d, "coordinates", json!(vec![0_usize; rank]));
        d.result = None;
    }
    let mut ra = number(d, "rowAxis").min(rank.saturating_sub(1));
    let mut ca = number(d, "colAxis").min(rank.saturating_sub(1));
    if rank >= 2 {
        if ra == ca {
            ca = (ra + 1) % rank;
        }
        let old = (ra, ca);
        ui.horizontal(|ui| {
            axis_choice(ui, "rowAxis", "Rows", &mut ra, rank);
            if ra == ca {
                ca = old.0;
            }
            axis_choice(ui, "colAxis", "Columns", &mut ca, rank);
            if ra == ca {
                ra = old.1;
            }
            if ra == ca {
                ra = (ca + 1) % rank;
            }
        });
        if old != (ra, ca) {
            set(d, "rowPage", json!(0));
            set(d, "colPage", json!(0));
        }
    }
    set(d, "rowAxis", json!(ra));
    set(d, "colAxis", json!(ca));
    let mut coords: Vec<usize> = d
        .values
        .get("coordinates")
        .and_then(Json::as_array)
        .map(|a| a.iter().map(|v| v.as_u64().and_then(|n| usize::try_from(n).ok()).unwrap_or(0)).collect())
        .unwrap_or_default();
    coords.resize(rank, 0);
    if rank > 2 {
        ui.label("Fixed axes (one-based indices)");
        egui::ScrollArea::vertical().id_salt("tensor_axes").max_height(96.).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                for i in 0..rank {
                    if i == ra || i == ca {
                        continue;
                    }
                    let mut n = coords[i].min(shape[i] - 1) + 1;
                    ui.label(format!("Axis {}", i + 1));
                    ui.add(egui::DragValue::new(&mut n).range(1..=shape[i]));
                    coords[i] = n - 1;
                }
            });
        });
    }
    if rank > 2 && ui.button("Reset fixed coordinates").clicked() {
        coords.fill(0);
    }
    set(d, "coordinates", json!(coords));
    let Some((rows, cols)) = plane(shape, ra, ca) else {
        close(ui, open);
        return;
    };
    let mut rp = number(d, "rowPage");
    let mut cp = number(d, "colPage");
    ui.horizontal_wrapped(|ui| {
        page_control(ui, "Row page", &mut rp, rows, PAGE_ROWS);
        page_control(ui, "Column page", &mut cp, cols, PAGE_COLS);
    });
    set(d, "rowPage", json!(rp));
    set(d, "colPage", json!(cp));
    let mut heat = d.values.get("heatmap").and_then(Json::as_bool).unwrap_or(false);
    let mut full_precision = d.values.get("fullPrecision").and_then(Json::as_bool).unwrap_or(false);
    ui.horizontal_wrapped(|ui| {
        ui.checkbox(&mut heat, "Heatmap (visible page range)");
        ui.checkbox(&mut full_precision, "Full precision");
    });
    set(d, "heatmap", json!(heat));
    set(d, "fullPrecision", json!(full_precision));
    let r0 = rp * PAGE_ROWS;
    let r1 = (r0 + PAGE_ROWS).min(rows);
    let c0 = cp * PAGE_COLS;
    let c1 = (c0 + PAGE_COLS).min(cols);
    let value = |r, c| index(shape, &coords, ra, ca, r, c).and_then(|i| t.values().get(i)).copied();
    ui.horizontal_wrapped(|ui| {
        ui.label(format!("Rows {}–{} of {rows} · Columns {}–{} of {cols}", r0 + 1, r1, c0 + 1, c1));
        if ui.button("Copy visible values (TSV)").on_hover_text("Full precision; no headers or hidden values").clicked() {
            ui.ctx().copy_text(page_tsv(r0..r1, c0..c1, value));
        }
    });
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    if heat {
        for r in r0..r1 {
            for c in c0..c1 {
                if let Some(v) = value(r, c) {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
        }
    }
    let reset_scroll = preview_scroll_changed(d, json!([key, ra, ca, rp, cp, full_precision]));
    ui.scope(|ui| {
        // Read-only preview: follow mouse drags without rubber banding or inertia.
        ui.spacing_mut().scroll.kinetic.decay_time = 0.0;
        ui.spacing_mut().scroll.kinetic.rubber_band = false;
        let mut area = egui::ScrollArea::both()
            .id_salt("tensor_page")
            .max_height(300.)
            .auto_shrink([false, true])
            .animated(false)
            .scroll_source(egui::scroll_area::ScrollSource::ALL)
            .horizontal_scroll_bar_label("Tensor columns")
            .vertical_scroll_bar_label("Tensor rows");
        if reset_scroll {
            area = area.scroll_offset(egui::Vec2::ZERO);
        }
        area.show(ui, |ui| {
            egui::Grid::new("tensor_values").min_col_width(if full_precision { 220. } else { 120. }).striped(!heat).show(ui, |ui| {
                ui.strong("Row / Col");
                for c in c0..c1 {
                    ui.strong((c + 1).to_string());
                }
                ui.end_row();
                for r in r0..r1 {
                    ui.strong((r + 1).to_string());
                    for c in c0..c1 {
                        if let Some(v) = value(r, c) {
                            let shown = if full_precision { format!("{v:.17e}") } else { format!("{v:.6e}") };
                            let label = RichText::new(shown).monospace();
                            let label = if heat { label.background_color(heat_color(v, lo, hi)).color(Color32::BLACK) } else { label };
                            ui.label(label).on_hover_text(format!("Full value: {v:.17e}"));
                        } else {
                            ui.label("—");
                        }
                    }
                    ui.end_row();
                }
            });
        });
    });
    if heat {
        ui.label(format!("Page range: {lo:.6e} … {hi:.6e}"));
    }
    page_plot(ui, d, r0..r1, c0..c1, value);
    if ui.button("Calculate full tensor statistics").clicked() {
        d.result = Some(stats(&t));
    }
    if let Some(s) = &d.result {
        ui.horizontal_wrapped(|ui| {
            for (label, key) in [("Min", "min"), ("Max", "max"), ("Mean", "mean")] {
                if let Some(x) = s.get(key).and_then(Json::as_f64) {
                    ui.label(format!("{label}: {x:.8e}"));
                }
            }
        });
    }
    ui.label("Read-only preview · only the visible page is rendered.");
    close(ui, open);
}

#[cfg(not(target_arch = "wasm32"))]
fn numpy_interchange(app: &mut SheetApp, ui: &mut Ui, d: &mut Dialog) {
    ui.separator();
    ui.label("NumPy interchange: .npy or .npz (finite Float64, C order)");
    let mut path_text = text(d, "numpyPath");
    ui.horizontal(|ui| {
        ui.label("File path");
        ui.add(egui::TextEdit::singleline(&mut path_text).desired_width(280.).char_limit(4096));
    });
    ui.horizontal_wrapped(|ui| {
        if let Some(pick) = &app.services.pick_tensor
            && ui.button("Browse input").clicked()
            && let Some(path) = pick()
        {
            path_text = path;
        }
        if let Some(pick) = &app.services.pick_tensor_save {
            for (label, suggested) in [("Save NPY…", "Tensor.npy"), ("Save NPZ…", "Tensors.npz"), ("Save XLSX…", "Tensor.xlsx")] {
                if ui.button(label).clicked()
                    && let Some(path) = pick(suggested)
                {
                    path_text = path;
                }
            }
        }
    });
    set(d, "numpyPath", json!(path_text));
    let path = text(d, "numpyPath");
    let active = app.session.active().is_some_and(|doc| Some(doc.uid) == doc_uid(d));
    let ready = active && !path.trim().is_empty() && !app.background_calc.is_running();
    let ext = std::path::Path::new(path.trim()).extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
    let numpy = matches!(ext.as_deref(), Some("npy" | "npz"));
    let snapshot = matches!(ext.as_deref(), Some("xlsx" | "csv" | "tsv" | "html"));
    let has_tensor = selected_tensor(app, d).is_some();
    let mut count = number(d, "numpyCount").clamp(1, 32);
    ui.horizontal(|ui| {
        ui.label("NPZ export rows");
        ui.add(egui::DragValue::new(&mut count).range(1..=32));
    });
    set(d, "numpyCount", json!(count));
    let params = json!({"path":path.trim(),"sheet":text(d,"sheet"),"cell":text(d,"cell"),"doc":doc_uid(d)});
    let mut export_params = params.clone();
    export_params["count"] = json!(count);
    ui.horizontal_wrapped(|ui| {
        if ui.add_enabled(ready && numpy, egui::Button::new("Import into empty cells")).clicked() {
            app.run_or_alert("file.tensorImport", params.clone());
        }
        if ui
            .add_enabled(
                ready && numpy && has_tensor && (count == 1 || ext.as_deref() == Some("npz")),
                egui::Button::new("Export tensor(s) to new file"),
            )
            .clicked()
        {
            app.run_or_alert("file.tensorExport", export_params);
        }
        if ui.add_enabled(ready && snapshot && has_tensor, egui::Button::new("Export numeric snapshot")).clicked() {
            app.run_or_alert("file.tensorExportValues", params);
        }
    });
    ui.label("NPZ import and multi-row export use entry names in the next column. Export never overwrites a file.");
    ui.label("Numeric snapshot: .xlsx/.csv/.tsv/.html, rank 0–2, up to 100,000 cells; values only. Use NPY for exact Float64 bits.");
    ui.separator();
}

type WorkspaceSource = (u64, String, Vec<String>);

fn show_workspace_links(app: &mut SheetApp, ui: &mut Ui, d: &mut Dialog, sources: &[WorkspaceSource], source: u64, replace_source: bool) {
    let Ok(list) = app.session.run("workspace.tensorLinks", json!({})) else {
        ui.label("Link status unavailable.");
        return;
    };
    let Some(links) = list.as_array() else { return };
    egui::ScrollArea::vertical().id_salt("tensor_links").max_height(190.).show(ui, |ui| {
        if links.is_empty() {
            ui.label("No saved tensor links.");
        }
        for link in links {
            let origin =
                link["sourceDoc"].as_u64().and_then(|id| sources.iter().find(|x| x.0 == id)).map(|x| x.1.as_str()).unwrap_or("Disconnected source");
            if workspace_link_row(app, ui, link, origin, source, replace_source) {
                set(d, "replaceSource", json!(false));
            }
        }
    });
}

fn workspace_link_row(app: &mut SheetApp, ui: &mut Ui, link: &Json, origin: &str, source: u64, replace_source: bool) -> bool {
    let name = link["name"].as_str().unwrap_or_default();
    let status = link["status"].as_str().unwrap_or("unknown");
    let mut reconnected = false;
    ui.group(|ui| {
        if let Some(path) = link["sourcePath"].as_str() {
            ui.label(path);
        }
        ui.horizontal_wrapped(|ui| {
            ui.strong(name);
            ui.label(format!(
                "{origin}: {}!{} → {}!{}",
                link["sourceSheet"].as_str().unwrap_or(""),
                link["sourceCell"].as_str().unwrap_or(""),
                link["targetSheet"].as_str().unwrap_or(""),
                link["targetCell"].as_str().unwrap_or("")
            ));
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(format!("Status: {status}"));
            let bound = link["sourceDoc"].as_u64().is_some() && !matches!(status, "source_closed" | "source_changed");
            let reconnect = source != 0 && status != "destination_changed";
            if ui.add_enabled(reconnect, egui::Button::new("Reconnect selected source")).clicked() {
                app.run_or_alert("workspace.tensorRebind", json!({"name":name,"sourceDoc":source,"replaceSource":replace_source}));
                reconnected = true;
            }
            let mut auto = link["mode"] == "auto_refresh";
            if ui.add_enabled(bound, egui::Checkbox::new(&mut auto, "Auto refresh")).changed() {
                app.run_or_alert("workspace.tensorAutoRefresh", json!({"name":name,"enabled":auto}));
            }
            if ui.add_enabled(bound, egui::Button::new("Refresh")).clicked() {
                app.run_or_alert("workspace.tensorRefresh", json!({"name":name}));
            }
            if ui.button("Disconnect (keep values)").clicked() {
                app.run_or_alert("workspace.tensorUnlink", json!({"name":name}));
            }
        });
    });
    reconnected
}

pub(super) fn workspace(app: &mut SheetApp, ui: &mut Ui, d: &mut Dialog, open: &mut bool) {
    let Some(doc) = pinned_doc(app, d) else {
        ui.label("The destination workbook is closed.");
        close(ui, open);
        return;
    };
    let uid = doc.uid;
    let title = doc.display_title();
    let target_sheets: Vec<_> = doc.wb.sheets.iter().map(|s| s.name.clone()).collect();
    let active = app.session.active().is_some_and(|x| x.uid == uid);
    ui.strong(format!("Destination: {title}"));
    if !active {
        ui.label("Activate the original destination workbook before changing links.");
        close(ui, open);
        return;
    }
    let sources: Vec<WorkspaceSource> = app
        .session
        .documents()
        .iter()
        .filter(|x| x.uid != uid)
        .map(|x| {
            let title = x.path.as_ref().cloned().unwrap_or_else(|| x.display_title());
            (x.uid, title, x.wb.sheets.iter().map(|s| s.name.clone()).collect::<Vec<_>>())
        })
        .collect();
    ui.label("Native JSON retains link metadata. Reconnect explicitly after reopening; automatic refresh uses only open workbooks.");
    let mut source = d.values.get("sourceDoc").and_then(Json::as_u64).unwrap_or(0);
    if !sources.iter().any(|x| x.0 == source) {
        source = sources.first().map_or(0, |x| x.0);
    }
    if !sources.is_empty() {
        let title = sources.iter().find(|x| x.0 == source).map(|x| x.1.as_str()).unwrap_or("");
        egui::ComboBox::from_id_salt("source_document").selected_text(title).show_ui(ui, |ui| {
            for (id, title, _) in &sources {
                ui.selectable_value(&mut source, *id, title);
            }
        });
    }
    set(d, "sourceDoc", json!(source));
    let mut replace_source = d.values.get("replaceSource").and_then(Json::as_bool).unwrap_or(false);
    ui.checkbox(&mut replace_source, "Allow replacing the saved source path when reconnecting");
    set(d, "replaceSource", json!(replace_source));
    show_workspace_links(app, ui, d, &sources, source, replace_source);
    ui.separator();
    ui.strong("Connect another open workbook");
    if sources.is_empty() {
        ui.label("Open a second workbook before connecting a tensor.");
        close(ui, open);
        return;
    }
    if let Some((_, _, sheets)) = sources.iter().find(|x| x.0 == source) {
        sheet_choice(ui, d, "sourceSheet", "Source worksheet", sheets);
    }
    edit_field(ui, d, "sourceCell", "Source tensor cell");
    sheet_choice(ui, d, "sheet", "Destination worksheet", &target_sheets);
    edit_field(ui, d, "targetCell", "Destination empty cell");
    edit_field(ui, d, "alias", "Workbook name");
    if ui.button("Connect snapshot").clicked() {
        app.run_or_alert(
            "workspace.tensorLink",
            json!({
                "sourceDoc":source,"sourceSheet":text(d,"sourceSheet"),"sourceCell":text(d,"sourceCell"),
                "targetSheet":text(d,"sheet"),"targetCell":text(d,"targetCell"),"name":text(d,"alias")
            }),
        );
    }
    ui.label("Only open workbooks can be linked. Native JSON stores the source path; auto refresh permission is session-only.");
    close(ui, open);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preview_scroll_resets_only_when_page_geometry_changes() {
        let mut d = Dialog::custom("tensorExplorer", "Tensor Explorer", json!({}));
        let first = json!(["tensor", 0, 1, 0, 0, false]);
        assert!(preview_scroll_changed(&mut d, first.clone()));
        assert!(!preview_scroll_changed(&mut d, first));
        let next = json!(["tensor", 0, 1, 1, 0, false]);
        assert!(preview_scroll_changed(&mut d, next.clone()));
        assert!(!preview_scroll_changed(&mut d, next));
        assert!(preview_scroll_changed(&mut d, json!(["tensor", 0, 1, 1, 0, true])));
    }

    #[test]
    fn scalar_vector_and_nonstandard_plane_indexing() {
        assert_eq!(index(&[], &[], 0, 0, 0, 0), Some(0));
        assert_eq!(index(&[9], &[0], 0, 0, 8, 0), Some(8));
        assert_eq!(index(&[2, 3, 4], &[1, 0, 0], 2, 1, 3, 2), Some(23));
        assert_eq!(index(&[2, 3, 4], &[1, 0, 0], 1, 2, 2, 3), Some(23));
        assert_eq!(index(&[2, 3], &[0, 0], 0, 0, 0, 0), None);
        assert_eq!(index(&[2, 3], &[0, 0], 0, 1, 2, 0), None);
    }
    #[test]
    fn large_plane_last_page_does_not_materialize_tensor() {
        assert_eq!(plane(&[256, 256, 128], 0, 2), Some((256, 128)));
        assert_eq!(index(&[256, 256, 128], &[0, 255, 0], 0, 2, 255, 127), Some(8_388_607));
    }
    #[test]
    fn plot_range_is_bounded_for_extreme_values() {
        assert_eq!(plot_fraction(-f64::MAX, -f64::MAX, f64::MAX), 0.);
        assert_eq!(plot_fraction(0., -f64::MAX, f64::MAX), 0.5);
        assert_eq!(plot_fraction(f64::MAX, -f64::MAX, f64::MAX), 1.);
        assert_eq!(plot_fraction(3., 3., 3.), 0.5);
    }
    #[test]
    fn histogram_counts_extremes_and_constant_values() {
        let (bins, lo, hi) = histogram(&[-f64::MAX, 0., f64::MAX]).unwrap();
        assert_eq!(bins.iter().sum::<usize>(), 3);
        assert_eq!(bins[0], 1);
        assert_eq!(bins[HISTOGRAM_BINS - 1], 1);
        assert_eq!((lo, hi), (-f64::MAX, f64::MAX));
        let (bins, _, _) = histogram(&[7.; 96]).unwrap();
        assert_eq!(bins.iter().sum::<usize>(), 96);
        assert!(histogram(&[]).is_none());
    }
    #[test]
    fn clipboard_page_is_bounded_ordered_and_round_trips() {
        let values = [f64::MAX, -0.0, f64::MIN_POSITIVE, 1.2345678901234567];
        let mut calls = 0;
        let tsv = page_tsv(12..14, 8..10, |r, c| {
            assert!((12..14).contains(&r));
            assert!((8..10).contains(&c));
            Some(values[(r - 12) * 2 + c - 8])
        });
        for (field, expected) in tsv.split_whitespace().zip(values) {
            assert_eq!(field.parse::<f64>().unwrap().to_bits(), expected.to_bits());
            calls += 1;
        }
        assert_eq!(calls, 4);
        assert_eq!(tsv.lines().count(), 2);
        assert_eq!(page_tsv(0..1, 0..2, |_, c| (c == 1).then_some(1.)), "\t1.00000000000000000e0");
    }
    #[test]
    fn statistics_and_heatmap_handle_extreme_finite_values() {
        let t = TensorBuffer::new(vec![2], vec![-f64::MAX, f64::MAX]).unwrap();
        assert_eq!(stats(&t)["mean"].as_f64(), Some(0.));
        assert_ne!(heat_color(-f64::MAX, -f64::MAX, f64::MAX), heat_color(f64::MAX, -f64::MAX, f64::MAX));
    }
}
