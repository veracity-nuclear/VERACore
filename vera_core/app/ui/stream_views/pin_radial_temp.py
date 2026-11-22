import numpy as np
import plotly.graph_objects as go
from trame.ui.html import DivLayout
from trame.widgets import html, plotly, vuetify

from vera_core.data.dtypes import VeraDtype
from vera_core.data.registry import VeraDataRegistry
from vera_core.widgets import vera

from ..helpers import get_safe_idxs, is_non_active_view, slot_router

# Core datasets read when present; each one only adds detail to the plot.
RADII_KEY = "fuel_temp_radii_cm"
"""(n_radial,) radius of each profile node in cm. Without it the radial plot
is drawn against node number."""
BANDS_KEY = "fuel_temp_band_radii_cm"
"""(2,) inner and outer radius of the fuel annulus in cm, shaded on the
radial plot."""

# Per-pin datasets appended to the selected pin's readout when present.
EXTRA_DATASETS = ("Relative Power", "Pin Power", "Pin HTC")

RADIAL, AXIAL = "radial", "axial"

TRACE_COLOR = "#ff9d00"
BAND_COLOR = "rgba(255, 200, 0, 0.12)"
MARK_COLOR = "#00d9ff"


def option_for(view_id):
    return {
        "name": f"pin_temp_view_{view_id}",
        "label": "Pin Temperatures",
        "multi_picker": False,
        "owns_color_bar": True,  # sets its own live range; skips the shared one
        "icon": "mdi-thermometer",
        "allowed_categories": [VeraDtype.PIN_RADIAL_NODES.title],
    }


def core_array(core, key):
    """A core dataset as a flat float array, or None when absent."""
    data = core.get(key)
    return None if data is None else np.asarray(data, dtype=float).ravel()


def node_items(radii, n_nodes):
    """Choices for the radial node selector, by radius when known."""
    if radii is not None and len(radii) == n_nodes:
        return [{"text": f"r = {r:.3g} cm", "value": k} for k, r in enumerate(radii)]
    return [{"text": f"Node {k + 1}", "value": k} for k in range(n_nodes)]


def map_grid(core_map, values):
    """values laid out on core_map: rows of cells, [value] or None when empty."""
    return [[[float(values[int(a) - 1])] if a > 0 else None for a in row] for row in core_map]


def value_range(values):
    """[min, max] of the finite values, widened when flat; [0, 1] when none."""
    finite = values[np.isfinite(values)]
    if not finite.size:
        return [0.0, 1.0]
    lo, hi = float(finite.min()), float(finite.max())
    return [lo, hi if hi > lo else lo + 1.0]


def format_value(name, value, units):
    units = "" if units.lower() == "unitless" else f" {units}"
    return f"{name} {value:.4g}{units}"


def profile_figure(pos, temps, pos_title, units, dark, band=None, mark=None, vertical=False):
    """Temperature against position. vertical puts position on the y axis,
    with band and mark drawn across it."""
    temp_axis = dict(title=f"Temperature ({units})", automargin=True)
    pos_axis = dict(title=pos_title, automargin=True)
    x, y = (temps, pos) if vertical else (pos, temps)
    figure = go.Figure(
        go.Scatter(
            x=x,
            y=y,
            mode="lines+markers",
            line=dict(color=TRACE_COLOR, width=2),
            marker=dict(color=TRACE_COLOR, size=5),
            hovertemplate="%{x:.4g}<br>%{y:.4g}<extra></extra>",
            showlegend=False,
        )
    )
    band_style = dict(fillcolor=BAND_COLOR, line_width=0, layer="below")
    mark_style = dict(color=MARK_COLOR, width=1, dash="dash")
    if band is not None and vertical:
        figure.add_hrect(y0=band[0], y1=band[1], **band_style)
    elif band is not None:
        figure.add_vrect(x0=band[0], x1=band[1], **band_style)
    if mark is not None and vertical:
        figure.add_hline(y=mark, line=mark_style)
    elif mark is not None:
        figure.add_vline(x=mark, line=mark_style)
    figure.update_layout(
        margin=dict(t=10, b=0, l=0, r=10),
        template="plotly_dark" if dark else "plotly",
        xaxis=temp_axis if vertical else pos_axis,
        yaxis=pos_axis if vertical else temp_axis,
    )
    return figure


def initialize(server, registry: VeraDataRegistry, view_id):
    state, ctrl = server.state, server.controller

    option = option_for(view_id)
    state[f"grid_options_{view_id}"] = state[f"grid_options_{view_id}"] + [option]

    prefix = f"pin_temp_{{}}_{view_id}"
    axis_key = prefix.format("axis")
    mode_key = prefix.format("mode")
    nodes_key = prefix.format("nodes")
    readout_key = prefix.format("readout")
    stats_key = prefix.format("stats")
    msg_key = prefix.format("msg")
    map_key = prefix.format("map")
    names_key = prefix.format("names")
    x_labels_key = prefix.format("x_labels")
    y_labels_key = prefix.format("y_labels")
    cols_key = prefix.format("cols")
    aspect_key = prefix.format("aspect")
    range_key = prefix.format("range")
    units_key = prefix.format("units")

    defaults = {
        axis_key: RADIAL,
        mode_key: 0,
        nodes_key: [],
        readout_key: "",
        stats_key: "",
        msg_key: "",
        map_key: [],
        names_key: [],
        x_labels_key: [],
        y_labels_key: [],
        cols_key: 0,
        aspect_key: 1,
        range_key: [0, 1],
        units_key: "",
    }
    for key, value in defaults.items():
        state.setdefault(key, value)
    update_fn_name = f"update_pin_temp_{view_id}"

    def build():
        """(figure, state updates). figure is None when no profile can be drawn."""
        indices = get_safe_idxs(view_id, state, registry)
        if not indices:
            return None, {msg_key: "No selection", map_key: []}
        pin_y, pin_x, layer, assy, src_id, name, time, _ = indices
        src = registry.get(src_id)
        try:
            dataset = src.get_dataset(name, mask_reflected=False, state_idx=time)
        except RuntimeError:
            return None, {msg_key: f"Dataset {name} not found", map_key: []}
        dtype = dataset.dataset_type
        if dtype != VeraDtype.PIN_RADIAL_NODES:
            return None, {msg_key: f"{name} is not a radial temperature profile", map_key: []}

        core = src.core
        units = dataset.physical_units
        radii = core_array(core, RADII_KEY)
        pin = (pin_y, pin_x)

        # (n_radial, nax): every node at every plane for the selected pin.
        field = np.asarray(dataset[dtype.make_slice(pin_idxs=pin, assembly_id=assy)], dtype=float)
        n_nodes = field.shape[0]
        mode = int(np.clip(state[mode_key] or 0, 0, n_nodes - 1))

        # (nass,): the selected node at the selected plane, for every pin.
        plane = np.asarray(
            dataset[dtype.make_slice(radial_mode_idx=mode, pin_idxs=pin, axial_idx=layer)],
            dtype=float,
        )
        finite = plane[np.isfinite(plane)]
        core_map = core.get_map(dataset_type=dtype)
        updates = {
            msg_key: "",
            nodes_key: node_items(radii, n_nodes),
            map_key: map_grid(core_map, plane),
            names_key: core.assembly_names(dtype),
            x_labels_key: core.reduced_core_map_column_labels,
            y_labels_key: core.reduced_core_map_row_labels,
            cols_key: int(core_map.shape[1]),
            aspect_key: float(core.aspect_ratio),
            range_key: value_range(plane),
            units_key: units,
            stats_key: (
                f"{finite.size} pins · min {finite.min():.4g} / max {finite.max():.4g} {units}"
                if finite.size
                else "No pins have data at this plane"
            ),
        }

        label = core.assembly_label(assy, dtype)
        value = field[mode, layer]
        parts = [
            format_value(f"{label}:", value, units) if np.isfinite(value) else f"{label}: no data"
        ]
        for extra in EXTRA_DATASETS:
            if src.get_dataset_shape(extra, state_idx=time) is None:
                continue
            ds = src.get_dataset(extra, mask_reflected=False, state_idx=time)
            if ds.dataset_type == VeraDtype.RADIAL_ASSEMBLY:
                parts.append(format_value(extra, float(ds[assy]), ds.physical_units))
        updates[readout_key] = " · ".join(parts)

        if state[axis_key] == AXIAL:
            z = np.asarray(core.get_axial_mesh_means(dataset_type=dtype), dtype=float)
            y = field[mode]
            keep = np.isfinite(y)
            if not keep.any():
                updates[msg_key] = "No temperature data for this pin"
                return None, updates
            figure = profile_figure(
                z[keep],
                y[keep],
                "Elevation (cm)",
                units,
                state.dark_mode,
                mark=z[layer],
                vertical=True,
            )
            return figure, updates

        y = field[:, layer]
        if not np.isfinite(y).any():
            updates[msg_key] = "No temperature data at this plane"
            return None, updates
        has_radii = radii is not None and len(radii) == n_nodes
        x = radii if has_radii else np.arange(1, n_nodes + 1)
        band = core_array(core, BANDS_KEY) if has_radii else None
        figure = profile_figure(
            x,
            y,
            "Radius (cm)" if has_radii else "Radial node",
            units,
            state.dark_mode,
            band=band if band is not None and band.size == 2 else None,
            mark=x[mode],
        )
        return figure, updates

    def update_pin_temp():
        if is_non_active_view(state, view_id, option) or registry.default_src is None:
            return
        figure, updates = build()
        state.update({readout_key: "", stats_key: "", **updates})
        update_fn = getattr(ctrl, update_fn_name, None)
        if figure is not None and update_fn is not None:
            update_fn(figure)

    slot_router(
        server,
        "pin_temp_view",
        ["selected_assembly_ij", "selected_layer", "selected_i", "selected_j", "dark_mode"],
    ).add(
        view_id,
        update_pin_temp,
        [
            f"selected_array_{view_id}",
            f"selected_src_id_{view_id}",
            f"grid_view_{view_id}",
            f"locked_{view_id}",
            mode_key,
            axis_key,
        ],
    )

    with DivLayout(server, template_name=option["name"]) as layout:
        layout.root.style = "height: 100%; width: 100%; display: flex; flex-direction: column;"
        # Controls: radial or axial profile, and which radial node the map shows.
        with html.Div(
            style=(
                "flex: 0 0 auto; display: flex; align-items: center;"
                "justify-content: center; gap: 16px; padding: 4px 16px;"
            )
        ):
            vuetify.VSelect(
                v_model=axis_key,
                items=(
                    "[{text: 'Radial T(r)', value: 'radial'},"
                    " {text: 'Axial T(z)', value: 'axial'}]",
                ),
                label="Profile",
                dense=True,
                hide_details=True,
                style="flex: 0 0 auto; max-width: 140px;",
            )
            vuetify.VSelect(
                v_model=mode_key,
                items=(nodes_key,),
                label="Radial node",
                dense=True,
                hide_details=True,
                style="flex: 0 0 auto; max-width: 160px;",
            )
        html.Div(
            "{{ %s }}" % readout_key,
            classes="text-caption text-center font-weight-medium",
            style="flex: 0 0 auto;",
        )
        # Pin map + its colorbar on the left, profile on the right.
        with html.Div(style="flex: 1; min-height: 0; display: flex; flex-direction: row;"):
            with html.Div(style="flex: 3; min-width: 0; min-height: 0; position: relative;"):
                vera.CoreView(
                    value=(map_key, []),
                    selected_i=("selected_assembly_ij.i",),
                    selected_j=("selected_assembly_ij.j",),
                    aspect_ratio=(aspect_key, 1),
                    x_labels=(x_labels_key,),
                    y_labels=(y_labels_key,),
                    cell_names=(names_key, []),
                    assembly_size=1,
                    core_cols=(cols_key,),
                    color_preset=("color_preset",),
                    color_range=(range_key, [0, 1]),
                    click="selected_assembly_ij = $event",
                    dark=("dark_mode",),
                    busy=("trame__busy",),
                )
            with html.Div(
                style=(
                    "flex: 0 0 auto; width: 70px; padding: 4px 0;"
                    "display: flex; align-self: stretch;"
                )
            ):
                vera.VerticalColorMapEditor(
                    v_model=range_key,
                    color_preset=("color_preset",),
                    units=(units_key,),
                )
            with html.Div(style="flex: 2; min-width: 0; min-height: 0; position: relative;"):
                with html.Div(
                    style="width: 100%; height: 100%;",
                    v_bind_style=(f"{msg_key} ? {{ visibility: 'hidden' }} : {{}}",),
                ):
                    figure = plotly.Figure(
                        display_logo=False,
                        display_mode_bar=False,
                        style="width: 100%; height: 100%; user-select: none;",
                    )
                    setattr(ctrl, update_fn_name, figure.update)
                html.Div(
                    "{{ %s }}" % msg_key,
                    v_if=(msg_key,),
                    classes="text-caption text--secondary text-center",
                    style="position: absolute; top: 50%; left: 0; right: 0;",
                )
        html.Div(
            "{{ %s }}" % stats_key,
            classes="text-caption text-center",
            style="flex: 0 0 auto; padding: 4px 16px;",
        )
