//! Scientific tensor controls. The ordinary workbook editing path remains unchanged.
use super::{Icon, SheetApp, Ui, big_button, json};

pub(super) fn show(app: &mut SheetApp, ui: &mut Ui) {
    if big_button(ui, Icon::Table, "Tensor\nExplorer", "Inspect the selected tensor, axes and slices", false).clicked() {
        app.open_dialog("tensorExplorer", json!({}));
    }
    if big_button(ui, Icon::Book, "Tensor\nWorkspace", "Connect and refresh tensors between open workbooks", false).clicked() {
        app.open_dialog("tensorWorkspace", json!({}));
    }
    if big_button(ui, Icon::Name, "Named\nTensors", "Manage workbook names", false).clicked() {
        app.open_dialog("nameManager", json!({}));
    }
    ui.separator();
    ui.vertical(|ui| {
        ui.strong("Tensor formulas");
        ui.label("=TENSOR.FULL(\"100,100,10\", 1)");
        ui.label("=TENSOR.GET(A1, 1, 1, 1)");
        ui.label("=TENSOR.SUM(A1)");
    });
}
