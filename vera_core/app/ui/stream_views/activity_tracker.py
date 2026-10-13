"""Sample activation tracker for a live ROM stream.

Registered on every card, but offered in a card's view menu only while at
least one stream source exists.
"""

import asyncio

import numpy as np
import plotly.graph_objects as go
from trame.app import asynchronous
from trame.ui.html import DivLayout
from trame.widgets import html, plotly, vuetify

from vera_core.data.model import VeraDataSource, VeraOutState
from vera_core.data.readers.rom_reciever import RomStream
from vera_core.data.registry import VeraDataRegistry

from ..features.StreamMenu import stream_src_ids, streams
from ..helpers import get_time, is_non_active_view
from ..views import empty
from ..views.time_plot import DATE_AXES, to_x

# Candidate scalar dataset names, in priority order.
ACTIVITY_FIELDS = ("activity", "Activity", "isotope_activity", "activation")
TIME_TO_GOAL_FIELDS = ("time_to_goal", "time_till_desired_activity", "time_till_desired_activity")

X_AXIS_PREFERENCE = ("time_us", "state_count")
AXIS_TITLES = {"time_us": "Time", "state_count": "State"}

ACTIVITY_TO_CI = 1.0  # ROM activity unit -> Ci. Use 1 / CI_TO_BQ if the ROM reports Bq.
CI_TO_BQ = 3.7e10
ACTIVITY_UNITS = ((1.0, "Ci"), (1e-3, "mCi"), (1e-6, "μCi"), (1e-9, "nCi"), (1e-12, "pCi"))
GOAL_UNITS = {unit: scale for scale, unit in ACTIVITY_UNITS[:3]}
PRODUCTS = {"Sm152": "Sm153", "Y89": "Y90"}  # target nuclide -> activation product
TARGET_ITEMS = [{"text": f"{t} → {p}", "value": t} for t, p in PRODUCTS.items()]

TRACE_COLOR = "#ffd400"
TRACE_COLOR_LIGHT = "#b38600"
GOAL_COLOR = "#4caf50"
ROW_STYLE = "display: flex; align-items: center; gap: 8px;"
SECTION_STYLE = "flex: 0 0 auto; padding: 12px 16px;"
FIELD_STYLE = "flex: 1 1 160px; min-width: 0;"
FIELD_PROPS = dict(dense=True, outlined=True, hide_details=True)
NO_VALUE = "—"


def send_stream_request(stream: RomStream, topic: bytes, request: dict) -> dict:
    return stream.send_request(topic, request)


def option_for(view_id):
    return {
        "name": f"activity_view_{view_id}",
        "label": "Activity Tracker",
        "multi_picker": False,
        "picker": False,
        "owns_color_bar": True,
        "icon": "mdi-radioactive",
        "allowed_categories": None,
    }


def _to_float(value):
    """Finite float from a form value, or None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def build_sample(target, mass_mg, goal, goal_unit):
    """(insert_sample data, "") for a valid form, else (None, reason)."""
    if target not in PRODUCTS:
        return None, "Select a target nuclide."
    mass = _to_float(mass_mg)
    if mass is None or mass <= 0:
        return None, "Target mass must be a number greater than 0."
    goal = 0.0 if goal in (None, "") else _to_float(goal)
    if goal is None or goal < 0:
        return None, "Goal must be empty or a positive number."
    return {
        "target_nuclide": target,
        "product_nuclide": PRODUCTS[target],
        "initial_target_mass": mass,
        "desired_product_activity": goal * GOAL_UNITS[goal_unit] * CI_TO_BQ if goal else None,
    }, ""


def activity_unit(ci):
    """(scale, unit) of the largest unit in which |ci| >= 1; pCi below that.
    Zero or no data uses Ci, so an empty sample does not read as "0 pCi"."""
    if ci is None or not np.isfinite(ci) or ci == 0:
        return ACTIVITY_UNITS[0]
    return next((u for u in ACTIVITY_UNITS if abs(ci) >= u[0]), ACTIVITY_UNITS[-1])


def format_activity(ci):
    """(number, unit) for display, set in different sizes in the readout."""
    if ci is None or not np.isfinite(ci):
        return NO_VALUE, ""
    scale, unit = activity_unit(ci)
    return f"{ci / scale:.2f}", unit


def format_duration(seconds):
    if seconds is None or not np.isfinite(seconds) or seconds < 0:
        return NO_VALUE
    if seconds >= 3600:
        return f"{seconds / 3600:.2f} hrs"
    if seconds >= 60:
        return f"{seconds / 60:.2f} min"
    return f"{seconds:.0f} s"


def _first_present(st: VeraOutState, names):
    return next((name for name in names if name in st), None)


def _scalar(st: VeraOutState, name):
    dataset = st.get(name) if name else None
    return float(dataset[0]) if dataset is not None else None


def _activity(st: VeraOutState, name):
    value = _scalar(st, name)
    return None if value is None else value * ACTIVITY_TO_CI


def _x_axis(src: VeraDataSource):
    """First preferred time axis with a value for every state."""
    axes = src.time_axes()
    for name in X_AXIS_PREFERENCE:
        values = axes.get(name)
        if values is not None and None not in values:
            return name, values
    return "state_count", axes["state_count"]


def build_figure(axis, raw_x, values, selected, goal_ci, log, dark):
    """Activity over time in the unit that fits the data, with an optional goal line."""
    peaks = [abs(v) for v in values if v is not None and np.isfinite(v)]
    if goal_ci:
        peaks.append(goal_ci)
    scale, unit = activity_unit(max(peaks, default=None))
    x = to_x(raw_x, axis)

    figure = go.Figure(
        go.Scatter(
            x=x,
            y=[None if v is None else v / scale for v in values],
            mode="lines",
            line=dict(color=TRACE_COLOR, width=2),
            customdata=np.arange(len(raw_x)),
            hovertemplate=f"%{{y:.3g}} {unit}<extra></extra>",
        )
    )
    figure.add_vline(x=x[selected], line=dict(color="red", dash="dash"))
    if goal_ci:
        goal_y = goal_ci / scale
        figure.add_hline(y=goal_y, line=dict(color=GOAL_COLOR, dash="dot"))
        figure.add_annotation(
            x=0,
            xref="paper",
            xanchor="left",
            y=np.log10(goal_y) if log else goal_y,
            yanchor="bottom",
            text="Goal",
            showarrow=False,
            font=dict(color=GOAL_COLOR),
        )
    is_date = axis in DATE_AXES
    figure.update_layout(
        margin=dict(t=8, b=0, l=0, r=0),
        template="plotly_dark" if dark else "plotly",
        showlegend=False,
        hovermode="x unified",
        xaxis=dict(
            type="date" if is_date else "linear",
            tickformat="%H:%M:%S" if is_date else None,
            hoverformat="%H:%M:%S.%L" if is_date else None,
            title=AXIS_TITLES[axis],
        ),
        # Activity is never negative, so a linear axis starts at 0.
        yaxis=dict(type="log" if log else "linear", rangemode="tozero", title=f"Activity ({unit})"),
    )
    return figure


def _stat(label, value_key):
    with html.Div():
        html.Div(label, classes="text-caption text--secondary")
        html.Div(
            "{{ %s }}" % value_key,
            classes="text-subtitle-1 font-weight-medium",
            style="font-variant-numeric: tabular-nums;",
        )


def _headline_stat(label, value_key, unit_key):
    """The primary readout: a large number in the trace color, unit beside it.
    Tabular digits keep the number from shifting width as it updates."""
    with html.Div():
        html.Div(label, classes="text-caption text--secondary")
        with html.Div(style="display: flex; align-items: baseline; gap: 6px;"):
            html.Span(
                "{{ %s }}" % value_key,
                classes="text-h4 font-weight-medium",
                style="line-height: 1.15; font-variant-numeric: tabular-nums;",
                # The bright trace yellow is unreadable on white; use amber in light mode.
                v_bind_style=(f"{{ color: dark_mode ? '{TRACE_COLOR}' : '{TRACE_COLOR_LIGHT}' }}",),
            )
            html.Span("{{ %s }}" % unit_key, classes="text-h6 text--secondary")


def initialize(server, registry: VeraDataRegistry, view_id):
    state, ctrl = server.state, server.controller
    option = option_for(view_id)

    view_key = f"grid_view_{view_id}"
    options_key = f"grid_options_{view_id}"
    src_key = f"selected_src_id_{view_id}"
    target_key = f"activity_target_{view_id}"
    mass_key = f"activity_mass_{view_id}"
    goal_key = f"activity_goal_{view_id}"
    unit_key = f"activity_goal_unit_{view_id}"
    error_key = f"activity_form_error_{view_id}"
    pending_key = f"activity_pending_{view_id}"
    reply_key = f"activity_reply_{view_id}"
    reply_ok_key = f"activity_reply_ok_{view_id}"
    activity_key = f"activity_value_{view_id}"
    activity_unit_key = f"activity_value_unit_{view_id}"
    eta_key = f"activity_eta_{view_id}"
    applied_goal_key = f"activity_applied_goal_{view_id}"
    log_key = f"activity_log_{view_id}"
    update_fn_name = f"update_activity_plot_{view_id}"

    # Order matches build_sample's parameters.
    form_defaults = {target_key: None, mass_key: "", goal_key: "", unit_key: "μCi"}
    form_keys = tuple(form_defaults)
    for key, value in {
        **form_defaults,
        error_key: build_sample(*form_defaults.values())[1],
        pending_key: False,
        reply_key: "",
        reply_ok_key: True,
        activity_key: NO_VALUE,
        activity_unit_key: "",
        eta_key: NO_VALUE,
        applied_goal_key: None,
        log_key: False,
    }.items():
        state.setdefault(key, value)
    state.setdefault("stream_src_ids", [])

    activity_cache: dict[tuple[str, str], tuple[int, list]] = {}

    def is_shown():
        return state[view_key].get("name") == option["name"]

    def sync_source():
        sources = state.stream_src_ids
        if not sources:
            state[view_key] = empty.option_for(view_id)
        elif state[src_key] not in sources:
            state[src_key] = sources[0]

    def activity_series(src_id, first, states, field):
        key = (src_id, field)
        cached_first, values = activity_cache.get(key, (first, []))
        dropped = first - cached_first
        values = values[dropped:] if dropped >= 0 else []
        start = max(min(len(values), len(states)) - 1, 0)
        values = values[:start] + [_activity(st, field) for st in states[start:]]
        activity_cache[key] = (first, values)
        return values

    @state.change("src_tree_meta")
    def update_availability(**kwargs):
        activity_cache.clear()
        sources = stream_src_ids(registry)
        state.stream_src_ids = sources
        others = [o for o in state[options_key] if o["name"] != option["name"]]
        state[options_key] = [*others, option] if sources else others
        if is_shown():
            sync_source()

    @state.change(view_key)
    def on_view_selected(**kwargs):
        if is_shown():
            sync_source()

    @state.change(*form_keys)
    def validate(**kwargs):
        state[error_key] = build_sample(*(state[k] for k in form_keys))[1]

    @state.change(
        src_key,
        view_key,
        f"locked_{view_id}",
        "max_time",
        "src_tree_meta",
        "dark_mode",
        applied_goal_key,
        log_key,
    )
    @ctrl.add("on_vera_out_active_state_index_changed")
    def refresh(**kwargs):
        update_fn = getattr(ctrl, update_fn_name, None)
        src_id = state[src_key]
        if (
            update_fn is None
            or is_non_active_view(state, view_id, option)
            or src_id not in stream_src_ids(registry)
        ):
            return
        src = registry.get(src_id)
        axis, raw_x = _x_axis(src)
        raw_x = list(raw_x)
        states = list(src.states)
        first = src.first_state_number
        field = _first_present(states[-1], ACTIVITY_FIELDS)
        time = get_time(state, view_id)
        time = src.active_state_index if time is None else int(time)
        time = max(0, min(time, len(states) - 1))

        shown = states[time]
        state[activity_key], state[activity_unit_key] = format_activity(_activity(shown, field))
        state[eta_key] = format_duration(_scalar(shown, _first_present(shown, TIME_TO_GOAL_FIELDS)))
        values = activity_series(src_id, first, states, field)
        update_fn(
            build_figure(
                axis,
                raw_x,
                values,
                time,
                state[applied_goal_key],
                state[log_key],
                state["dark_mode"],
            )
        )

    def on_plot_click(event):
        points = (event or {}).get("points") or []
        if points and points[0].get("customdata") is not None:
            state.selected_time = int(points[0]["customdata"])

    async def run_request(topic, request, on_success):
        stream = streams.get(state[src_key])
        with state:
            state[pending_key] = True
            state[reply_key] = ""
        try:
            if stream is None:
                raise RuntimeError("No live stream for this source.")
            reply = await asyncio.to_thread(send_stream_request, stream, topic, request)
        except Exception as exc:  # surface any network failure in the UI
            reply = {"status": "error", "message": str(exc)}
        if not isinstance(reply, dict):
            reply = {"status": "error", "message": "No reply from the ROM."}
        ok = reply.get("status") != "error"
        with state:
            state[pending_key] = False
            state[reply_ok_key] = ok
            state[reply_key] = reply.get("message") or ("Done." if ok else "Request failed.")
            if ok:
                on_success()

    def apply_sample():
        data, error = build_sample(*(state[k] for k in form_keys))
        if data is None:
            state[error_key] = error
            return
        goal_bq = data["desired_product_activity"]

        def on_applied():
            state[applied_goal_key] = None if goal_bq is None else goal_bq / CI_TO_BQ

        request = {"name": "rom", "data": data}
        asynchronous.create_task(run_request(b"insert_sample", request, on_applied))

    def remove_sample():
        def on_removed():
            state[applied_goal_key] = None
            for key, value in form_defaults.items():
                state[key] = value

        request = {"name": "rom"}
        asynchronous.create_task(run_request(b"remove_sample", request, on_removed))

    form_touched = f"{target_key} || {mass_key} || {goal_key}"

    with DivLayout(server, template_name=option["name"]) as layout:
        layout.root.style = "height: 100%; width: 100%; display: flex; flex-direction: column;"

        # Live readout; the stream picker only appears when there is a choice.
        with html.Div(
            style=(
                f"{SECTION_STYLE} {ROW_STYLE} flex-wrap: wrap; column-gap: 40px;"
                " align-items: flex-end; padding-bottom: 8px;"
            )
        ):
            _headline_stat("Activity", activity_key, activity_unit_key)
            _stat("Time to goal", eta_key)
            vuetify.VSpacer()
            vuetify.VSelect(
                v_if=("stream_src_ids.length > 1",),
                v_model=(src_key,),
                items=("stream_src_ids",),
                label="Stream",
                dense=True,
                hide_details=True,
                style="max-width: 180px;",
            )

        with html.Div(style="flex: 1; min-height: 0; position: relative; padding: 0 16px;"):
            figure = plotly.Figure(
                display_logo=False,
                display_mode_bar=False,
                style="width: 100%; height: 100%; user-select: none;",
                click=(on_plot_click, "[utils.safe($event)]"),
            )
            setattr(ctrl, update_fn_name, figure.update)
            vuetify.VBtn(
                "{{ %s ? 'LOG' : 'LIN' }}" % log_key,
                x_small=True,
                text=True,
                click=f"{log_key} = !{log_key}",
                color=(f"{log_key} ? 'primary' : 'grey'",),
                style="position: absolute; top: 2px; right: 18px; z-index: 1; min-width: 34px;",
            )

        vuetify.VDivider(classes="mt-2")

        # Sample form. Fields wrap onto more lines as the card narrows.
        with html.Div(style=SECTION_STYLE):
            html.Div(
                "Sample", classes="text-overline text--secondary mb-2", style="line-height: 1;"
            )
            with html.Div(style=f"{ROW_STYLE} flex-wrap: wrap; gap: 12px 16px;"):
                vuetify.VSelect(
                    v_model=(target_key,),
                    items=("activity_targets", TARGET_ITEMS),
                    label="Target",
                    clearable=True,
                    style=FIELD_STYLE,
                    **FIELD_PROPS,
                )
                vuetify.VTextField(
                    v_model=(mass_key,),
                    label="Target mass",
                    suffix="mg",
                    style=FIELD_STYLE,
                    **FIELD_PROPS,
                )
                with html.Div(style=f"{FIELD_STYLE} {ROW_STYLE}"):
                    vuetify.VTextField(
                        v_model=(goal_key,),
                        label="Goal (optional)",
                        style="flex: 1 1 auto; min-width: 0;",
                        **FIELD_PROPS,
                    )
                    vuetify.VSelect(
                        v_model=(unit_key,),
                        items=("activity_goal_units", list(GOAL_UNITS)),
                        style="flex: 0 0 88px;",
                        **FIELD_PROPS,
                    )

            with html.Div(style=f"{ROW_STYLE} margin-top: 16px;"):
                html.Span(
                    "{{ %s }}" % error_key,
                    v_show=(f"{error_key} && ({form_touched})",),
                    classes="text-caption text--secondary",
                )
                vuetify.VSpacer()
                vuetify.VBtn(
                    "Remove sample",
                    text=True,
                    disabled=(pending_key,),
                    click=remove_sample,
                )
                vuetify.VBtn(
                    "Apply",
                    depressed=True,
                    color="primary",
                    loading=(pending_key,),
                    disabled=(f"!!{error_key} || {pending_key}",),
                    click=apply_sample,
                )

            vuetify.VAlert(
                "{{ %s }}" % reply_key,
                value=(f"!!{reply_key}",),
                input=f"{reply_key} = ''",
                dismissible=True,
                type=(f"{reply_ok_key} ? 'success' : 'error'",),
                dense=True,
                text=True,
                classes="mt-3 mb-0",
            )
