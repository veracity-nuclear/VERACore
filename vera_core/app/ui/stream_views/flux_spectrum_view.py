import numpy as np
import plotly.graph_objects as go
from trame.ui.html import DivLayout
from trame.widgets import html, plotly

from vera_core.data.dtypes import VeraDtype, point_indices
from vera_core.data.registry import VeraDataRegistry

from ..helpers import get_safe_idxs, is_non_active_view
from ..views.selection import point_label, ui_selection

ENERGY_BOUNDS_KEY = "flux_energy_bins"

TRACE_COLOR = "#33c7ff"
FILL_COLOR = "rgba(51, 199, 255, 0.31)"


def option_for(view_id):
    return {
        "name": f"spectrum_view_{view_id}",
        "label": "Energy Spectrum",
        "multi_picker": False,
        "owns_color_bar": True,  # no color bar; skips the shared range computation
        "icon": "mdi-chart-bell-curve",
        "allowed_categories": [d.title for d in VeraDtype if d.has_energy_group_dim()],
    }


def lethargy_spectrum(flux, bounds):
    """Group flux divided by lethargy width, or None if bounds don't fit flux."""
    flux = np.asarray(flux, dtype=float)
    bounds = np.asarray(bounds, dtype=float).ravel()
    if bounds.size != flux.size + 1 or np.any(bounds <= 0):
        return None
    widths = np.abs(np.log(bounds[:-1] / bounds[1:]))
    if np.any(widths == 0):
        return None
    return flux / widths


def spectrum_figure(bounds, per_lethargy, units, dark):
    """Log-log step plot filled down to one decade below the minimum."""
    bounds = np.asarray(bounds, dtype=float).ravel()
    y = np.append(per_lethargy, per_lethargy[-1])  # closing point for the last step
    positive = per_lethargy[np.isfinite(per_lethargy) & (per_lethargy > 0)]
    baseline = np.full_like(y, positive.min() / 10)
    units_label = "" if units.lower() == "unitless" else f" ({units})"

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=bounds,
            y=baseline,
            mode="lines",
            line_shape="hv",
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=bounds,
            y=y,
            mode="lines",
            line_shape="hv",
            line=dict(color=TRACE_COLOR, width=2.5),
            fill="tonexty",
            fillcolor=FILL_COLOR,
            hovertemplate="%{x:.4g} eV<br>%{y:.4g}<extra></extra>",
            showlegend=False,
        )
    )
    figure.update_layout(
        margin=dict(t=10, b=0, l=0, r=10),
        template="plotly_dark" if dark else "plotly",
        xaxis=dict(
            type="log",
            title="Neutron Energy (eV)",
            exponentformat="power",
            automargin=True,
        ),
        yaxis=dict(
            type="log",
            title=f"Flux per Unit Lethargy{units_label}",
            exponentformat="power",
            automargin=True,
        ),
    )
    return figure


def initialize(server, registry: VeraDataRegistry, view_id):
    state, ctrl = server.state, server.controller

    option = option_for(view_id)
    state[f"grid_options_{view_id}"] = state[f"grid_options_{view_id}"] + [option]

    title_key = f"spectrum_title_{view_id}"
    msg_key = f"spectrum_msg_{view_id}"
    state.setdefault(title_key, "")
    state.setdefault(msg_key, "")
    update_fn_name = f"update_spectrum_{view_id}"

    def build():
        """(figure, title, message). figure is None when the spectrum can't be shown."""
        indices = get_safe_idxs(view_id, state, registry)
        if not indices:
            return None, "", "No selection"
        ny, nx, nax, nass, src_id, array_name, time, surface = indices
        src = registry.get(src_id)

        bounds = src.core.get(ENERGY_BOUNDS_KEY)
        if bounds is None:
            return None, "", f"No /CORE/{ENERGY_BOUNDS_KEY} dataset in this source"
        try:
            dataset = src.get_dataset(array_name, mask_reflected=False, state_idx=time)
        except RuntimeError:
            return None, "", f"Dataset {array_name} not found"

        # Group left unselected so point_indices returns one point per group.
        selection = ui_selection(ny, nx, nax, nass, surface, None)
        try:
            points = point_indices(dataset.dataset_type, dataset.shape, selection)
        except ValueError:
            return None, "", "Selection does not index this dataset"

        per_lethargy = lethargy_spectrum([dataset[p] for p in points], bounds)
        if per_lethargy is None:
            return (
                None,
                "",
                (f"{ENERGY_BOUNDS_KEY} must hold {len(points) + 1} positive, distinct bounds"),
            )
        if not np.any(np.isfinite(per_lethargy) & (per_lethargy > 0)):
            return None, "", "No positive flux at this location"

        title = point_label(src.core, dataset.dataset_type, selection)
        figure = spectrum_figure(bounds, per_lethargy, dataset.physical_units, state.dark_mode)
        return figure, title, ""

    @state.change(
        f"selected_array_{view_id}",
        f"selected_src_id_{view_id}",
        "selected_assembly_ij",
        "selected_layer",
        "selected_i",
        "selected_j",
        "selected_surface",
        f"grid_view_{view_id}",
        f"locked_{view_id}",
        "dark_mode",
    )
    @ctrl.add("on_vera_out_active_state_index_changed")
    def update_spectrum(**kwargs):
        if is_non_active_view(state, view_id, option) or registry.default_src is None:
            return
        figure, title, msg = build()
        state[title_key] = title
        state[msg_key] = msg
        update_fn = getattr(ctrl, update_fn_name, None)
        if figure is not None and update_fn is not None:
            update_fn(figure)

    with DivLayout(server, template_name=option["name"]) as layout:
        layout.root.style = "height: 100%; width: 100%; display: flex; flex-direction: column;"
        html.Div(
            "Neutron Energy Spectrum at {{ %s }}" % title_key,
            v_show=(f"!{msg_key}",),
            classes="text-caption text-center font-weight-medium",
            style="flex: 0 0 auto;",
        )
        # visibility (not v_show) keeps the plot sized while hidden, so plotly
        # lays out correctly when it reappears.
        with html.Div(
            style="flex: 1; min-height: 0; width: 100%; position: relative;",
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
