"""
Stacked tool page: rural postman routes and GPX export for drive coverage.
"""

from typing import TYPE_CHECKING

from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from uq_desktop_processor.gui.shell.constants import EULER_SOURCE_FIELD_LABELS
from uq_desktop_processor.gui.shell.ui.osm_source_block import build_osm_triple_source_block
from uq_desktop_processor.gui.widgets import NeonPanel

if TYPE_CHECKING:
    from uq_desktop_processor.gui.shell.explorer import UrbanQualityAIExplorer


def add_drive_route_page(explorer: "UrbanQualityAIExplorer") -> None:
    """
    Build the drive-route tool page and attach its widgets to ``explorer``.

    The page collects a place, region, or road-network source, an output folder,
    and an OSMnx cache toggle. The run button calls ``explorer.on_run_euler_routes``.

    :param explorer: Main window that owns the stacked tool pages and run handlers.

    Example::
        In: add_drive_route_page(explorer)
        Out: drive-route page added to explorer.stacked_tools
    """
    page = QWidget()
    page_layout = QVBoxLayout(page)
    panel = NeonPanel(
        "Drive route (rural postman/GPX)",
        "Generate a drivable GPX route that covers required streets and may use other roads as transit.",
    )
    form = QFormLayout()

    # Place / region / local GeoJSON share the same OSM source widget as sampling
    source_block = build_osm_triple_source_block(
        explorer.pick_file,
        EULER_SOURCE_FIELD_LABELS,
        explorer.on_route_source_changed,
        "Katowice, Poland",
        roads_item_label="Road network (GeoJSON)",
    )
    explorer.route_source_combo = source_block.combo
    explorer._route_input_stack = source_block.stack
    explorer.route_city_edit = source_block.place_edit
    explorer.route_region_path_edit = source_block.region_edit
    explorer.route_roads_path_edit = source_block.roads_edit
    explorer._route_input_field_label = source_block.field_label
    form.addRow("Data source", explorer.route_source_combo)
    form.addRow(explorer._route_input_field_label, explorer._route_input_stack)

    # GPX files are written as route_1.gpx, route_2.gpx, ... per connected component
    output_row = QHBoxLayout()
    explorer.route_out_edit = QLineEdit("routes_rural_postman_gpx")
    explorer.route_out_edit.setPlaceholderText("Output folder for .gpx files")
    browse_button = QPushButton("…")
    browse_button.setFixedWidth(36)
    browse_button.clicked.connect(lambda: explorer.pick_folder(explorer.route_out_edit))
    output_row.addWidget(explorer.route_out_edit)
    output_row.addWidget(browse_button)
    form.addRow("Output folder", output_row)

    explorer.route_cache_check = QCheckBox("Use OSMnx cache")
    explorer.route_cache_check.setChecked(True)
    form.addRow("", explorer.route_cache_check)

    panel.main_layout.addLayout(form)
    panel.main_layout.addStretch()
    run_button = QPushButton("GENERATE ROUTE ▶")
    run_button.setObjectName("RunBtn")
    run_button.clicked.connect(explorer.on_run_euler_routes)
    panel.main_layout.addWidget(run_button)
    page_layout.addWidget(panel)
    explorer.stacked_tools.addWidget(page)
    explorer.run_buttons.append(run_button)
    explorer.on_route_source_changed()
