"""
A view plugin is a module, registered under the ``vera_core.views`` entry-point
group, that defines:

    option_for(view_id) -> dict
    initialize(server, registry, view_id) -> None

Option dict keys the app reads:
    name                (str, required)  unique per view; also the UI template name
    label               (str, required)  shown in the view menu
    icon                (str, required)  mdi icon name
    allowed_categories  (list[str] | None) dataset types the picker offers; None means all
    multi_picker        (bool, default False) card selects several datasets
    picker              (bool, default True)  False hides the dataset picker
    owns_color_bar      (bool, default False) True skips the shared color-range computation
"""

from .ui.color_presets import rgb_points
from .ui.features.StreamMenu import get_stream, stream_src_ids
from .ui.helpers import get_safe_idxs, get_thresholds, get_time, is_non_active_view, slot_router
from .ui.views import empty
from .ui.views.selection import point_label, ui_selection
from .ui.views.time_plot import DATE_AXES, to_x
from .ui.views.volume_view import bg_for_theme, load_volume, pin_volume, schedule_fit, volume_grid

__all__ = [
    "DATE_AXES",
    "bg_for_theme",
    "empty",
    "get_safe_idxs",
    "get_stream",
    "get_thresholds",
    "get_time",
    "is_non_active_view",
    "load_volume",
    "pin_volume",
    "point_label",
    "rgb_points",
    "schedule_fit",
    "slot_router",
    "stream_src_ids",
    "to_x",
    "ui_selection",
    "volume_grid",
]
