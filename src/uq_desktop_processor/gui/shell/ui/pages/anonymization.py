"""
Stacked tool page: configure and run batch panorama anonymization.
"""

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from uq_desktop_processor.gui.widgets import NeonPanel

if TYPE_CHECKING:
    from uq_desktop_processor.gui.shell.explorer import UrbanQualityAIExplorer


def _add_folder_row(
    form: QFormLayout,
    label: str,
    default_path: Path,
    placeholder: str,
    pick_folder: Callable[[QLineEdit], None],
) -> QLineEdit:
    """
    Add a folder path field with a browse button to ``form``.

    :param form: Target form layout.
    :param label: Row label shown on the left.
    :param default_path: Initial path shown in the line edit.
    :param placeholder: Placeholder text when the field is empty.
    :param pick_folder: Explorer callback ``pick_folder(line_edit)``.
    :return: The created line edit (so the caller can store it on explorer).

    Example::
        In: _add_folder_row(form, "Input folder", Path("data/raw"), "...", explorer.pick_folder)
        Out: QLineEdit bound to the form row
    """
    row = QHBoxLayout()
    line_edit = QLineEdit(str(default_path))
    line_edit.setPlaceholderText(placeholder)
    browse = QPushButton("…")
    browse.setFixedWidth(36)
    browse.clicked.connect(lambda: pick_folder(line_edit))
    row.addWidget(line_edit)
    row.addWidget(browse)
    form.addRow(label, row)
    return line_edit


def _make_double_spin(
    *,
    minimum: float,
    maximum: float,
    value: float,
    step: float = 0.05,
    decimals: int = 2,
) -> QDoubleSpinBox:
    """
    Build a configured ``QDoubleSpinBox``.

    :param minimum: Lower bound.
    :param maximum: Upper bound.
    :param value: Initial value.
    :param step: Single-step increment.
    :param decimals: Number of decimal places shown.
    :return: Ready-to-use spin box.

    Example::
        In: _make_double_spin(minimum=0.1, maximum=0.9, value=0.35)
        Out: QDoubleSpinBox with those settings
    """
    spin = QDoubleSpinBox()
    spin.setRange(minimum, maximum)
    spin.setSingleStep(step)
    spin.setDecimals(decimals)
    spin.setValue(value)
    return spin


def _make_int_spin(
    *,
    minimum: int,
    maximum: int,
    value: int,
    step: int = 1,
) -> QSpinBox:
    """
    Build a configured ``QSpinBox``.

    :param minimum: Lower bound.
    :param maximum: Upper bound.
    :param value: Initial value.
    :param step: Single-step increment.
    :return: Ready-to-use spin box.

    Example::
        In: _make_int_spin(minimum=1, maximum=64, value=16)
        Out: QSpinBox with those settings
    """
    spin = QSpinBox()
    spin.setRange(minimum, maximum)
    spin.setSingleStep(step)
    spin.setValue(value)
    return spin


def _build_advanced_section(explorer: "UrbanQualityAIExplorer") -> QWidget:
    """
    Build the collapsible Advanced panel (debug boxes, thresholds, device).

    :param explorer: Explorer that owns the widget attributes.
    :return: Widget containing the Advanced toggle and hidden form.

    Example::
        In: _build_advanced_section(explorer)
        Out: QWidget ready to add to the main panel
    """
    section = QWidget()
    section_layout = QVBoxLayout(section)
    section_layout.setContentsMargins(0, 8, 0, 0)
    section_layout.setSpacing(4)

    toggle = QToolButton()
    toggle.setText("Advanced")
    toggle.setCheckable(True)
    toggle.setChecked(False)
    toggle.setArrowType(Qt.ArrowType.RightArrow)
    toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    toggle.setObjectName("CollapsibleHeader")

    content = QWidget()
    form = QFormLayout(content)

    # Debug overlays
    explorer.anonymizer_show_face_boxes_check = QCheckBox("Show face debug boxes (red)")
    explorer.anonymizer_show_plate_boxes_check = QCheckBox("Show plate debug boxes (green)")
    explorer.anonymizer_show_vehicle_boxes_check = QCheckBox("Show vehicle debug boxes (blue)")
    form.addRow("", explorer.anonymizer_show_face_boxes_check)
    form.addRow("", explorer.anonymizer_show_plate_boxes_check)
    form.addRow("", explorer.anonymizer_show_vehicle_boxes_check)

    # Detection thresholds
    explorer.anonymizer_confidence_face_spin = _make_double_spin(minimum=0.10, maximum=0.90, value=0.35)
    explorer.anonymizer_confidence_plate_spin = _make_double_spin(minimum=0.10, maximum=0.90, value=0.35)
    explorer.anonymizer_confidence_vehicle_spin = _make_double_spin(minimum=0.10, maximum=0.90, value=0.35)
    form.addRow("Face confidence", explorer.anonymizer_confidence_face_spin)
    form.addRow("Plate confidence", explorer.anonymizer_confidence_plate_spin)
    form.addRow("Vehicle confidence", explorer.anonymizer_confidence_vehicle_spin)

    # Size / blur limits
    explorer.anonymizer_min_face_size_spin = _make_int_spin(minimum=6, maximum=50, value=12)
    explorer.anonymizer_max_box_size_spin = _make_int_spin(minimum=100, maximum=1000, value=400)
    explorer.anonymizer_blur_intensity_spin = _make_int_spin(minimum=15, maximum=150, value=99, step=2)
    form.addRow("Min face size (px)", explorer.anonymizer_min_face_size_spin)
    form.addRow("Max box size (px)", explorer.anonymizer_max_box_size_spin)
    form.addRow("Blur intensity", explorer.anonymizer_blur_intensity_spin)

    # Runtime
    explorer.anonymizer_device_combo = QComboBox()
    explorer.anonymizer_device_combo.addItem("Auto", "auto")
    explorer.anonymizer_device_combo.addItem("CPU", "cpu")
    explorer.anonymizer_device_combo.addItem("CUDA (GPU)", "cuda")
    form.addRow("Device", explorer.anonymizer_device_combo)

    explorer.anonymizer_num_save_threads_spin = _make_int_spin(minimum=1, maximum=8, value=4)
    explorer.anonymizer_batch_size_spin = _make_int_spin(minimum=1, maximum=64, value=16)
    form.addRow("Save threads", explorer.anonymizer_num_save_threads_spin)
    form.addRow("Batch size", explorer.anonymizer_batch_size_spin)

    def _toggle_advanced(expanded: bool) -> None:
        """
        Show or hide the advanced form and flip the header arrow.

        :param expanded: ``True`` when the Advanced section is checked/open.
        """
        content.setVisible(expanded)
        toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)

    toggle.toggled.connect(_toggle_advanced)
    content.setVisible(False)

    section_layout.addWidget(toggle)
    section_layout.addWidget(content)
    return section


def add_anonymization_page(explorer: "UrbanQualityAIExplorer") -> None:
    """
    Build the panorama anonymization tool page and attach its widgets to ``explorer``.

    Creates input/output folder rows, blur toggles, the collapsible Advanced section,
    and the run button wired to ``explorer.on_run_anonymization``. Widget references
    are stored on ``explorer`` so ``PipelineMixin`` can snapshot them into config.

    :param explorer: Main window that owns the stacked tool pages and run handlers.

    Example::
        In: add_anonymization_page(explorer)
        Out: anonymization page added to explorer.stacked_tools
    """
    page = QWidget()
    page_layout = QVBoxLayout(page)
    panel = NeonPanel(
        "Panorama anonymization",
        "Detect faces and license plates, blur them, and optionally draw debug boxes.",
    )
    form = QFormLayout()

    # Paths
    explorer.anonymizer_input_dir_edit = _add_folder_row(
        form,
        "Input folder",
        Path("data") / "images" / "raw",
        "Folder with source panoramas",
        explorer.pick_folder,
    )
    explorer.anonymizer_output_dir_edit = _add_folder_row(
        form,
        "Output folder",
        Path("data") / "images" / "anonymized",
        "Folder for anonymized images",
        explorer.pick_folder,
    )

    # Basic options
    explorer.anonymizer_overwrite_check = QCheckBox("Overwrite already processed files")
    form.addRow("Overwrite mode", explorer.anonymizer_overwrite_check)

    explorer.anonymizer_blur_faces_check = QCheckBox("Blur faces")
    explorer.anonymizer_blur_faces_check.setChecked(True)
    form.addRow("", explorer.anonymizer_blur_faces_check)

    explorer.anonymizer_blur_plates_check = QCheckBox("Blur license plates")
    explorer.anonymizer_blur_plates_check.setChecked(True)
    form.addRow("", explorer.anonymizer_blur_plates_check)

    panel.main_layout.addLayout(form)
    panel.main_layout.addWidget(_build_advanced_section(explorer))
    panel.main_layout.addStretch()

    run_button = QPushButton("ANONYMIZE PANORAMAS ◌")
    run_button.setObjectName("RunBtn")
    run_button.clicked.connect(explorer.on_run_anonymization)
    panel.main_layout.addWidget(run_button)

    page_layout.addWidget(panel)
    explorer.stacked_tools.addWidget(page)
    explorer.run_buttons.append(run_button)
