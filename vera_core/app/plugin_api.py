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

A plugin may also ship Vue 2 widgets, built with npm into one bundle the same
way VERACore builds its own (vue-cli, --target lib). Describe the bundle with
``js_module`` and subclass PluginElement with ``module`` set to it. Widgets
must be built in initialize(), which runs before any browser connects.
"""

from pathlib import Path

from trame_client.widgets.core import AbstractElement

from .ui.color_presets import rgb_points
from .ui.features.StreamMenu import get_stream, stream_src_ids
from .ui.helpers import (
    get_safe_idxs,
    get_thresholds,
    get_time,
    is_non_active_view,
    new_figure,
    slot_router,
)
from .ui.views import empty
from .ui.views.selection import point_label, ui_selection
from .ui.views.time_plot import DATE_AXES, to_x
from .ui.views.volume_view import bg_for_theme, load_volume, pin_volume, schedule_fit, volume_grid


def js_module(name, folder, scripts, styles=(), vue_use=()):
    """Trame module dict that serves a plugin's built files from `folder`.

    `name` must be unique across plugins; use the plugin's package name.
    `scripts` and `styles` are file names inside `folder`. `vue_use` names the
    global each bundle defines (vue-cli's --name), whose install() registers
    the bundle's components.
    """
    folder = Path(folder).resolve()
    # A missing file would stop the browser at "Loading..." with no message,
    # so fail here, where the error reaches the terminal.
    missing = [f for f in (*scripts, *styles) if not (folder / f).is_file()]
    if missing:
        raise FileNotFoundError(
            f"js_module '{name}': {', '.join(missing)} not found in {folder}."
            " Was the plugin's widget bundle built (npm run build)?"
        )
    key = f"__{name}"
    return {
        "serve": {key: str(folder)},
        "scripts": [f"{key}/{s}" for s in scripts],
        "styles": [f"{key}/{s}" for s in styles],
        "vue_use": list(vue_use),
    }


class PluginElement(AbstractElement):
    """Base for plugin widgets. Subclasses set ``module`` to a js_module dict."""

    module = None

    def __init__(self, _elem_name, children=None, **kwargs):
        super().__init__(_elem_name, children, **kwargs)
        if self.server and self.module is not None:
            self.server.enable_module(self.module)


__all__ = [
    "DATE_AXES",
    "PluginElement",
    "bg_for_theme",
    "empty",
    "get_safe_idxs",
    "get_stream",
    "get_thresholds",
    "get_time",
    "is_non_active_view",
    "js_module",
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
    "new_figure",
]
