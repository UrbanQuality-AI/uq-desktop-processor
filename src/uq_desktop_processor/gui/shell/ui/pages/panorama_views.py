"""
Stacked tool page: crop diagonal perspective views from equirectangular panoramas.
"""

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QSpinBox,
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
        In: _add_folder_row(form, "Input folder", Path("data/images/anonymized"), "...", explorer.pick_folder)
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
    step: float = 1.0,
    decimals: int = 1,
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
        In: _make_double_spin(minimum=1.0, maximum=179.0, value=90.0)
        Out: QDoubleSpinBox with those settings
    """
    spin = QDoubleSpinBox()
    spin.setRange(minimum, maximum)
    spin.setSingleStep(step)
    spin.setDecimals(decimals)
    spin.setValue(value)
    return spin


def add_panorama_views_page(explorer: "UrbanQualityAIExplorer") -> None:
    """
    Build the panoramas-to-views tool page and attach its widgets to ``explorer``.

    The page collects input/output folders, crop geometry, yaw/pitch, and batch
    options. The run button calls ``explorer.on_run_panorama_views``.

    :param explorer: Main window that owns the stacked tool pages and run handlers.

    Example::
        In: add_panorama_views_page(explorer)
        Out: panorama-views page added to explorer.stacked_tools
    """
    page = QWidget()
    page_layout = QVBoxLayout(page)
    panel = NeonPanel(
        "Panoramas → views",
        "Crop four diagonal perspective views from each equirectangular panorama and copy EXIF/GPS.",
    )
    form = QFormLayout()

    explorer.views_input_dir_edit = _add_folder_row(
        form,
        "Input folder",
        Path("data") / "images" / "anonymized",
        "Folder with equirectangular panoramas",
        explorer.pick_folder,
    )
    explorer.views_output_dir_edit = _add_folder_row(
        form,
        "Output folder",
        Path("data") / "images" / "views",
        "Folder for cropped perspective views",
        explorer.pick_folder,
    )

    explorer.views_crop_size_spin = QSpinBox()
    explorer.views_crop_size_spin.setRange(32, 2048)
    explorer.views_crop_size_spin.setValue(294)
    form.addRow("Crop size (px)", explorer.views_crop_size_spin)

    explorer.views_fov_spin = _make_double_spin(minimum=1.0, maximum=179.0, value=90.0)
    form.addRow("FOV (deg)", explorer.views_fov_spin)

    explorer.views_pitch_spin = _make_double_spin(minimum=-89.0, maximum=89.0, value=6.0)
    form.addRow("Pitch (deg)", explorer.views_pitch_spin)

    explorer.views_camera_yaw_spin = _make_double_spin(minimum=0.0, maximum=359.9, value=272.0)
    form.addRow("Camera yaw offset (deg)", explorer.views_camera_yaw_spin)

    explorer.views_front_yaw_spin = _make_double_spin(minimum=1.0, maximum=89.0, value=45.0)
    form.addRow("Front diagonal yaw (deg)", explorer.views_front_yaw_spin)

    explorer.views_rear_yaw_spin = _make_double_spin(minimum=91.0, maximum=179.0, value=135.0)
    form.addRow("Rear diagonal yaw (deg)", explorer.views_rear_yaw_spin)

    explorer.views_recursive_check = QCheckBox("Include subfolders")
    explorer.views_recursive_check.setChecked(True)
    form.addRow("", explorer.views_recursive_check)

    explorer.views_overwrite_check = QCheckBox("Overwrite already cropped views")
    form.addRow("Overwrite mode", explorer.views_overwrite_check)

    panel.main_layout.addLayout(form)
    panel.main_layout.addStretch()
    run_button = QPushButton("CROP VIEWS ▶")
    run_button.setObjectName("RunBtn")
    run_button.clicked.connect(explorer.on_run_panorama_views)
    panel.main_layout.addWidget(run_button)

    page_layout.addWidget(panel)
    explorer.stacked_tools.addWidget(page)
    explorer.run_buttons.append(run_button)
