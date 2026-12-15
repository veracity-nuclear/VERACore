import json
from collections import OrderedDict
from datetime import datetime

import numpy as np
import plotly.graph_objects as go
from plotly.colors import qualitative
from trame.ui.html import DivLayout
from trame.widgets import html, plotly, vuetify

from vera_core.data.dtypes import VeraDim, VeraDtype, point_indices
from vera_core.data.model import VeraDataSource, VeraOutState
from vera_core.data.registry import VeraDataRegistry

from ..helpers import decode_tokens, get_safe_idxs, is_non_active_view, slot_router
from .selection import point_label, ui_selection

SEP = "\x1f"

MAX_SERIES = 64
DATE_AXES = {"time_us"}
AXIS_LABELS = {
    "state_count": "State",
    "time_us": "Time",
    "exposure": "Exposure",
    "core_exposure": "Core exposure",
    "exposure_efpd": "EFPD",
}
OVERLAY_BTN_STYLE = "min-width: 34px; padding: 0 4px;"
X_LABEL_OVERHANG_PX = 30

# Global state the figure depends on
PLOT_INPUT_KEYS = (
    "dark_mode",
    "selected_time",
    "selected_assembly_ij",
    "selected_i",
    "selected_j",
    "selected_layer",
    "selected_surface",
    "grid_rebuild_key",
)


def _axis_label_js(expr):
    """JS expression giving the display name of the axis named by `expr`."""
    return f"({json.dumps(AXIS_LABELS)}[{expr}] || {expr})"


def option_for(view_id):
    return {
        "name": f"time_plot_{view_id}",
        "label": "Time Plot",
        "multi_picker": True,
        "icon": "mdi-chart-line",
        "allowed_categories": [dtype.title for dtype in VeraDtype if dtype != VeraDtype.UNKNOWN],
    }


def to_x(values, axis):
    if axis not in DATE_AXES:
        return values
    return [None if v is None else datetime.fromtimestamp(v / 1e6).isoformat() for v in values]


SERIES_COLORS = qualitative.Plotly


def forecast_trace(forecast, t0_us, last_value, axis, name, color):
    """Dashed continuation of a series from its newest point."""
    pts = np.asarray(forecast, dtype=float)
    if axis not in DATE_AXES or t0_us is None or pts.ndim != 2 or len(pts) == 0:
        return None
    x_us = t0_us + pts[:, 0] * 1e6
    y = pts[:, 1]
    if last_value is not None:  # join the solid line at "now"
        x_us, y = np.insert(x_us, 0, t0_us), np.insert(y, 0, last_value)
    return go.Scatter(
        x=to_x(x_us.tolist(), axis),
        y=y,
        mode="lines",
        line=dict(dash="dash", color=color),
        name=name,
        hovertemplate="forecast %{y:.4g}<extra></extra>",
    )


def initialize(server, registry: VeraDataRegistry, view_id):
    state, ctrl = server.state, server.controller

    option = option_for(view_id)
    state[f"grid_options_{view_id}"] = state[f"grid_options_{view_id}"] + [option]
    time_axis_key = f"selected_time_axis_{view_id}"
    time_axes_options_key = f"time_axes_{view_id}"
    state[time_axis_key] = "state_count"
    state[time_axes_options_key] = ["state_count"]
    log_scale_key = f"time_plot_log_scale_{view_id}"
    state[log_scale_key] = False
    show_forecast_key = f"time_plot_show_forecast_{view_id}"
    state[show_forecast_key] = True
    has_forecast_key = f"time_plot_has_forecast_{view_id}"  # a plotted series has one
    state[has_forecast_key] = False

    selected_set_key = f"multi_selected_{view_id}"

    update_fn_name = f"update_time_plot_{view_id}"

    series_cache: OrderedDict = OrderedDict()

    def on_plot_click(event):
        points = (event or {}).get("points") or []
        if not points or points[0].get("customdata") is None:
            return
        state.selected_time = int(points[0]["customdata"])

    def _value_at(st: VeraOutState, array_name, indices):
        """One point of a series."""
        array_shape = st.shape(array_name)
        if (
            array_shape is None
            or len(indices) != len(array_shape)
            or any(i < 0 or i >= size for i, size in zip(indices, array_shape, strict=False))
        ):
            return np.nan

        sampler = getattr(getattr(st, "source", None), "sample", None)
        if sampler is not None:
            value = sampler(array_name, indices)
            if value is not None:
                return value
        return st.get(array_name)[indices]

    def series(src: VeraDataSource, src_id, array_name, indices, states):
        key = (src_id, array_name, indices)
        first, values = series_cache.pop(key, (src.first_state_number, []))
        dropped = src.first_state_number - first
        values = values[dropped:] if dropped >= 0 else []
        if len(values) > len(states):
            values = []
        for st in states[len(values) :]:
            values.append(_value_at(st, array_name, indices) if array_name in st else None)
        series_cache[key] = (src.first_state_number, values)
        while len(series_cache) > MAX_SERIES:
            series_cache.popitem(last=False)
        return values

    def create_line():
        figure = go.Figure()
        series_count = 0
        has_forecast = False
        axis = state[time_axis_key]
        is_date = axis in DATE_AXES
        state_label = "" if axis == "state_count" else " (state %{customdata})"
        for src_id, array_name, group in decode_tokens(state[selected_set_key]):
            src = registry.get(src_id)
            indices = get_safe_idxs(view_id, state, registry, src_id, array_name)
            if not indices:
                continue
            raw_x = list(src.time_axes()[axis])
            states = list(src.states)
            time_axis = to_x(raw_x, axis)
            state_idx = np.arange(len(raw_x))
            ny, nx, nax, nass, _, _, time, selected_surface = indices
            array_dtype = src.get_dataset_dtype(array_name)
            array_shape = src.get_dataset_shape(array_name, state_idx=time)
            if array_shape is None:
                continue
            selection = ui_selection(ny, nx, nax, nass, selected_surface, group)
            try:
                split = (VeraDim.GROUP,) if VeraDim.GROUP not in selection else tuple()
                indices_list = point_indices(array_dtype, array_shape, selection, split=split)
            except ValueError:
                continue
            identifier = point_label(src.core, array_dtype, selection)
            units = src.get_dataset_units(array_name, state_idx=time)
            units_label = f" ({units}) " if units != "unitless" else ""
            title = array_name.replace("_", " ").title()
            for idx_n, indices in enumerate(indices_list):
                group_label = "" if len(indices_list) <= 1 else f" GROUP {idx_n + 1}"
                prefix = f"G{idx_n + 1}: " if len(indices_list) > 1 else ""
                values = series(src, src_id, array_name, indices, states)
                name = f"{src_id} | {title}{units_label}{group_label + identifier}"
                color = SERIES_COLORS[series_count % len(SERIES_COLORS)]
                series_count += 1
                figure.add_trace(
                    go.Scatter(
                        x=time_axis,
                        y=values,
                        mode="lines",
                        line=dict(color=color),
                        name=name,
                        hovertemplate=f"{prefix}%{{y:.4g}}{state_label}<extra></extra>",
                        customdata=state_idx,
                    )
                )
                forecast = states[-1].source.forecasts(array_name)
                if forecast is not None:
                    t0_us, points = forecast
                    trace = forecast_trace(
                        points,
                        t0_us,
                        values[-1] if values else None,
                        axis,
                        f"{name} forecast",
                        color,
                    )
                    if trace is not None:
                        has_forecast = True
                        if state[show_forecast_key]:
                            figure.add_trace(trace)
        state[has_forecast_key] = has_forecast

        x_val = registry.time_axis_value(axis, int(state["selected_time"]))
        if is_date:
            x_val = to_x([x_val], axis)[0]
        figure.add_vline(x=x_val, line=dict(color="red", dash="dash"))

        figure.update_layout(
            margin=dict(t=22, b=0, l=0, r=X_LABEL_OVERHANG_PX),
            template="plotly_dark" if state["dark_mode"] else "plotly",
            hovermode="x unified",
            xaxis=dict(
                automargin="height",
                type="date" if is_date else "linear",
                tickformat="%H:%M:%S" if is_date else None,
                hoverformat="%H:%M:%S.%L" if is_date else None,
                showspikes=True,
                spikemode="across",
                spikesnap="hovered data",
                spikethickness=1,
                spikedash="dot",
            ),
            yaxis=dict(type="log" if state[log_scale_key] else "linear"),
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.1,
                xanchor="center",
                x=0.5,
            ),
        )
        return figure

    input_keys = (
        *PLOT_INPUT_KEYS,
        selected_set_key,
        time_axis_key,
        log_scale_key,
        show_forecast_key,
        f"locked_{view_id}",
    )
    last_drawn = None

    def plot_inputs():
        """Everything create_line reads. Equal inputs draw an equal figure."""
        sources = tuple(
            (src_id, id(src), src.first_state_number, len(src.states))
            for src_id in registry.src_ids()
            if (src := registry.get(src_id)) is not None
        )
        return sources, json.dumps([state[k] for k in input_keys], sort_keys=True, default=str)

    def update_time_axes_options():
        nonlocal last_drawn
        series_cache.clear()
        last_drawn = None
        state[time_axes_options_key] = registry.shared_time_axes()

    def on_cell_change():
        nonlocal last_drawn
        if is_non_active_view(state, view_id, option) or registry.default_src is None:
            last_drawn = None  # redraw in full when the card is shown again
            return
        update_fn = getattr(ctrl, update_fn_name, None)
        if update_fn is None:
            return
        inputs = plot_inputs()
        if inputs == last_drawn:
            return
        update_fn(create_line())
        last_drawn = inputs

    slot_router(server, "time_plot_axes", ["src_tree_meta"], on_active_state_change=False).add(
        view_id, update_time_axes_options
    )
    slot_router(
        server,
        "time_plot",
        [
            "max_time",
            "selected_assembly_ij",
            "selected_layer",
            "selected_i",
            "selected_j",
            "selected_surface",
            "dark_mode",
        ],
    ).add(
        view_id,
        on_cell_change,
        [
            selected_set_key,
            f"grid_view_{view_id}",
            f"locked_{view_id}",
            time_axis_key,
            log_scale_key,
            show_forecast_key,
        ],
    )

    with DivLayout(server, template_name=option["name"]) as layout:
        layout.root.style = "height: 100%; width: 100%; display: flex; flex-direction: column;"
        style = "; ".join(
            [
                "width: 100%",
                "height: 100%",
                "user-select: none",
            ]
        )
        with html.Div(style="flex: 1; min-height: 0; width: 100%; position: relative;"):
            figure = plotly.Figure(
                display_logo=False,
                display_mode_bar=False,
                style=style,
                click=(on_plot_click, "[utils.safe($event)]"),
            )
            setattr(ctrl, update_fn_name, figure.update)

            # Plot controls, overlaid top-right in the same compact style.
            with html.Div(
                style="position: absolute; top: 2px; right: 2px; z-index: 1; display: flex;"
            ):
                with vuetify.VMenu(offset_y=True, left=True):
                    with vuetify.Template(v_slot_activator="{ on, attrs }"):
                        with vuetify.VBtn(
                            x_small=True,
                            text=True,
                            color="grey",
                            v_bind="attrs",
                            v_on="on",
                            disabled=(f"{time_axes_options_key}.length < 2",),
                            title="X axis",
                            style=OVERLAY_BTN_STYLE,
                        ):
                            html.Span("{{ %s }}" % _axis_label_js(time_axis_key))
                            vuetify.VIcon(
                                "mdi-menu-down",
                                x_small=True,
                                v_if=(f"{time_axes_options_key}.length > 1",),
                            )
                    with vuetify.VList(dense=True):
                        with vuetify.VListItem(
                            v_for=f"axis in {time_axes_options_key}",
                            key="axis",
                            click=f"{time_axis_key} = axis",
                            input_value=(f"axis === {time_axis_key}",),
                        ):
                            vuetify.VListItemTitle("{{ %s }}" % _axis_label_js("axis"))
                vuetify.VBtn(
                    "FCST",
                    v_if=(has_forecast_key,),
                    x_small=True,
                    text=True,
                    click=f"{show_forecast_key} = !{show_forecast_key}",
                    color=(f"{show_forecast_key} ? 'primary' : 'grey'",),
                    title=(f"{show_forecast_key} ? 'Hide forecast' : 'Show forecast'",),
                    style=OVERLAY_BTN_STYLE,
                )
                vuetify.VBtn(
                    "{{ %s ? 'LOG' : 'LIN' }}" % log_scale_key,
                    x_small=True,
                    text=True,
                    click=f"{log_scale_key} = !{log_scale_key}",
                    color=(f"{log_scale_key} ? 'primary' : 'grey'",),
                    title="Y scale",
                    style=OVERLAY_BTN_STYLE,
                )
