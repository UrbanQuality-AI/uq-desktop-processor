"""
Stacked tool page: extract panorama frames from video using a GPX track.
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

VIDEO_FILE_FILTER = "Video files (*.mp4 *.insv);;All files (*.*)"
GPX_FILE_FILTER = "GPX tracks (*.gpx);;All files (*.*)"


def _make_double_spin(
    *,
    minimum: float,
    maximum: float,
    value: float,
    step: float = 0.1,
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
        In: _make_double_spin(minimum=0.5, maximum=200.0, value=10.0)
        Out: QDoubleSpinBox with those settings
    """
    spin = QDoubleSpinBox()
    spin.setRange(minimum, maximum)
    spin.setSingleStep(step)
    spin.setDecimals(decimals)
    spin.setValue(value)
    return spin


def _add_path_row(
    form: QFormLayout,
    label: str,
    placeholder: str,
    buttons: list[tuple[str, Callable[[], None]]],
) -> QLineEdit:
    """
    Add a path field with one or more browse buttons.

    :param form: Target form layout.
    :param label: Row label shown on the left.
    :param placeholder: Placeholder text when the field is empty.
    :param buttons: ``(caption, callback)`` pairs for browse actions.
    :return: The created line edit.

    Example::
        In: _add_path_row(form, "GPX track", "...", [("…", pick_gpx)])
        Out: QLineEdit bound to the form row
    """
    row = QHBoxLayout()
    line_edit = QLineEdit("")
    line_edit.setPlaceholderText(placeholder)
    row.addWidget(line_edit)
    for caption, callback in buttons:
        button = QPushButton(caption)
        button.setFixedWidth(36 if caption == "…" else 64)
        button.clicked.connect(callback)
        row.addWidget(button)
    form.addRow(label, row)
    return line_edit


def _build_advanced_section(explorer: "UrbanQualityAIExplorer") -> QWidget:
    """
    Build the collapsible Advanced panel for GPX/video synchronization options.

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

    explorer.extract_min_speed_spin = _make_double_spin(minimum=0.0, maximum=50.0, value=3.6)
    explorer.extract_max_speed_spin = _make_double_spin(minimum=1.0, maximum=400.0, value=300.0)
    explorer.extract_min_segment_spin = _make_double_spin(minimum=0.0, maximum=50.0, value=0.8, step=0.1, decimals=2)
    explorer.extract_max_gap_spin = _make_double_spin(minimum=0.5, maximum=120.0, value=15.0)
    form.addRow("Min speed (km/h)", explorer.extract_min_speed_spin)
    form.addRow("Max speed (km/h)", explorer.extract_max_speed_spin)
    form.addRow("Min segment (m)", explorer.extract_min_segment_spin)
    form.addRow("Max GPX gap (s)", explorer.extract_max_gap_spin)

    explorer.extract_jpeg_quality_spin = QSpinBox()
    explorer.extract_jpeg_quality_spin.setRange(1, 100)
    explorer.extract_jpeg_quality_spin.setValue(95)
    form.addRow("JPEG quality", explorer.extract_jpeg_quality_spin)

    explorer.extract_include_first_check = QCheckBox("Save first frame at 0 m")
    explorer.extract_include_first_check.setChecked(True)
    form.addRow("", explorer.extract_include_first_check)

    explorer.extract_subdir_combo = QComboBox()
    explorer.extract_subdir_combo.addItem("One folder per video stem", "stem")
    explorer.extract_subdir_combo.addItem("Use last filename token", "last_token")
    explorer.extract_subdir_combo.addItem("Write all frames into output folder", "none")
    form.addRow("Output layout", explorer.extract_subdir_combo)

    explorer.extract_selection_combo = QComboBox()
    explorer.extract_selection_combo.addItem("Timestamp (VFR)", "timestamp")
    explorer.extract_selection_combo.addItem("Frame index (CFR)", "frame")
    form.addRow("Frame selection", explorer.extract_selection_combo)

    explorer.extract_filename_regex_edit = QLineEdit(r"(\d{8}_\d{6})")
    explorer.extract_filename_format_edit = QLineEdit("%Y%m%d_%H%M%S")
    form.addRow("Filename datetime regex", explorer.extract_filename_regex_edit)
    form.addRow("Filename datetime format", explorer.extract_filename_format_edit)

    def _toggle_advanced(expanded: bool) -> None:
        """
        Show or hide the advanced form and flip the header arrow.

        :param expanded: ``True`` when the Advanced section is checked/open.
        :return: None.

        Example::
            In: _toggle_advanced(True)
            Out: advanced form visible and header arrow pointing down
        """
        content.setVisible(expanded)
        toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)

    toggle.toggled.connect(_toggle_advanced)
    content.setVisible(False)

    section_layout.addWidget(toggle)
    section_layout.addWidget(content)
    return section


def add_video_panoramas_page(explorer: "UrbanQualityAIExplorer") -> None:
    """
    Build the video-panorama extraction page and attach its widgets to ``explorer``.

    The page collects a video file or folder, a GPX track, output folder, sampling
    interval, and clock offsets. The run button calls ``explorer.on_run_video_panoramas``.

    :param explorer: Main window that owns the stacked tool pages and run handlers.

    Example::
        In: add_video_panoramas_page(explorer)
        Out: video-panorama page added to explorer.stacked_tools
    """
    page = QWidget()
    page_layout = QVBoxLayout(page)
    panel = NeonPanel(
        "Video panoramas",
        "Extract geotagged panorama frames from video recordings using a GPX track.",
    )
    form = QFormLayout()

    # Video can be a single recording or a folder of clips sharing one GPX track
    explorer.extract_video_edit = _add_path_row(
        form,
        "Video file / folder",
        "Video file or folder with .mp4 / .insv recordings",
        [
            ("File", lambda: explorer.pick_file(explorer.extract_video_edit, VIDEO_FILE_FILTER)),
            ("Folder", lambda: explorer.pick_folder(explorer.extract_video_edit)),
        ],
    )
    explorer.extract_gpx_edit = _add_path_row(
        form,
        "GPX track",
        "GPX file synchronized with the recordings",
        [("…", lambda: explorer.pick_file(explorer.extract_gpx_edit, GPX_FILE_FILTER))],
    )

    output_row = QHBoxLayout()
    explorer.extract_output_edit = QLineEdit(str(Path("data") / "images" / "raw"))
    explorer.extract_output_edit.setPlaceholderText("Folder for extracted panorama frames")
    browse_output = QPushButton("…")
    browse_output.setFixedWidth(36)
    browse_output.clicked.connect(lambda: explorer.pick_folder(explorer.extract_output_edit))
    output_row.addWidget(explorer.extract_output_edit)
    output_row.addWidget(browse_output)
    form.addRow("Output folder", output_row)

    explorer.extract_interval_spin = _make_double_spin(minimum=0.5, maximum=200.0, value=10.0, step=0.5)
    form.addRow("Interval (m)", explorer.extract_interval_spin)

    explorer.extract_gpx_offset_spin = _make_double_spin(minimum=-24.0, maximum=24.0, value=2.0, step=0.5, decimals=2)
    form.addRow("GPX time offset (h)", explorer.extract_gpx_offset_spin)

    explorer.extract_video_offset_spin = _make_double_spin(minimum=-24.0, maximum=24.0, value=0.0, step=0.5, decimals=2)
    form.addRow("Video time offset (h)", explorer.extract_video_offset_spin)

    explorer.extract_drift_spin = _make_double_spin(minimum=-3600.0, maximum=3600.0, value=0.0, step=0.1, decimals=2)
    form.addRow("Camera drift (s)", explorer.extract_drift_spin)

    panel.main_layout.addLayout(form)
    panel.main_layout.addWidget(_build_advanced_section(explorer))
    panel.main_layout.addStretch()

    run_button = QPushButton("EXTRACT FRAMES ▶")
    run_button.setObjectName("RunBtn")
    run_button.clicked.connect(explorer.on_run_video_panoramas)
    panel.main_layout.addWidget(run_button)

    page_layout.addWidget(panel)
    explorer.stacked_tools.addWidget(page)
    explorer.run_buttons.append(run_button)
