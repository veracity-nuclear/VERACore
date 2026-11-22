import asyncio
import time

import numpy as np
import plotly.graph_objects as go
import zmq
import zmq.asyncio
from plotly.subplots import make_subplots
from trame.app import asynchronous
from trame.ui.html import DivLayout
from trame.widgets import html, plotly, vuetify

from vera_core.data.readers.rom_reciever import RomStream
from vera_core.data.registry import VeraDataRegistry

from ..features.StreamMenu import stream_src_ids, streams
from ..helpers import slot_router
from ..views import empty

PLAN_FLUX_LOCATIONS: list[str] = []
PLAN_DEFAULTS = {"plan_dt": 0.10, "horizon": 10, "rod_cycle_time": 0.0}
PLANNER_PUB_PORT = 5800
PLAN_DT_CHOICES = (0.05, 0.10, 0.25, 0.50)
HORIZON_RANGE = (3, 20)
ROD_CYCLE_MAX_S = 600.0
MAX_PLAN_TIME_S = 7200.0
PLAN_REQUEST_TIMEOUT_MS = 20000
CUR_TOKEN = "cur"

KINDS = [
    {"text": "Hold", "value": "hold"},
    {"text": "Single square wave", "value": "single"},
    {"text": "Double square wave", "value": "double"},
]
ROD_ORDER = ("TR", "RR", "S1", "S2")
ROD_COLORS = {"TR": "#ff3030", "RR": "#00c853", "S1": "#4d79ff", "S2": "#e040fb"}
PLANNED_COLOR = "#2979ff"
SETPOINT_COLOR = "#9e9e9e"
VERIFY_COLOR = "#ffab40"

MAX_PLOT_POINTS = 1500
REPLAY_FRAMES = 300
REPLAY_HOLD_FRAMES = 15
REPLAY_FPS = 10
PROGRESS_REDRAW_S = 0.25

FIELD_PROPS = dict(dense=True, outlined=True, hide_details=True)
FIELD_STYLE = "flex: 1 1 160px; min-width: 0;"
SECTION_STYLE = "flex: 0 0 auto; padding: 8px 16px;"
ROW_STYLE = "display: flex; align-items: center; gap: 8px;"


def build_schedule(kind, params):
    """(schedule, total_time) for an experiment kind"""
    kind = kind.lower()
    if kind == "hold":
        duration = float(params["duration"])
        if duration <= 0:
            raise ValueError("hold duration must be > 0")
        return [(0.0, params.get("value", None))], duration

    low = params.get("low", None)
    high = float(params["high"])
    lead = float(params.get("lead", 2.0))
    t_high = float(params["t_high"])
    t_tail = float(params.get("t_tail", t_high))
    if min(lead, t_high, t_tail) < 0 or t_high == 0:
        raise ValueError("segment times must be >= 0 and t_high > 0")

    if kind == "single":
        sched = [(0.0, low), (lead, high), (lead + t_high, low)]
        return sched, lead + t_high + t_tail

    if kind == "double":
        t_between = float(params["t_between"])
        if t_between <= 0:
            raise ValueError("t_between must be > 0")
        t1 = lead
        t2 = t1 + t_high
        t3 = t2 + t_between
        t4 = t3 + t_high
        sched = [(0.0, low), (t1, high), (t2, low), (t3, high), (t4, low)]
        return sched, t4 + t_tail

    raise ValueError(f"unknown experiment kind {kind!r}")


def schedule_to_string(schedule):
    """[(t, v|None), ...] -> 't:v,t:cur,...' (wire format)."""
    return ",".join(f"{t:g}:{CUR_TOKEN if v is None else f'{v:.8g}'}" for t, v in schedule)


def _number(text, label, *, optional=False):
    """Form text -> float. Blank is None when optional ("current value")."""
    if text is None or str(text).strip() == "":
        if optional:
            return None
        raise ValueError(f"{label} is required.")
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{label} must be a number.") from None
    if not np.isfinite(value):
        raise ValueError(f"{label} must be a finite number.")
    return value


def parse_pv(choice):
    """'power' -> ('power', None); 'flux:<location>' -> ('flux', '<location>')."""
    pv, _, location = choice.partition(":")
    return pv, location or None


def build_request(form):
    """plan_start request from the form values"""
    kind = form["kind"]
    pv, location = parse_pv(form["pv"])
    if kind == "hold":
        params = {
            "value": _number(form["hold_value"], "Hold value", optional=True),
            "duration": _number(form["hold_duration"], "Hold duration"),
        }
    else:
        high = _number(form["high"], "High value", optional=True)
        if high is None:
            raise ValueError("High value is required for square waves.")
        params = {
            "low": _number(form["low"], "Low value", optional=True),
            "high": high,
            "lead": _number(form["lead"], "Lead-in time"),
            "t_high": _number(form["t_high"], "Time at high"),
            "t_tail": _number(form["t_tail"], "Trailing time"),
        }
        if kind == "double":
            params["t_between"] = _number(form["t_between"], "Time between pulses")
    schedule, total_time = build_schedule(kind, params)
    if not 0 < total_time <= MAX_PLAN_TIME_S:
        raise ValueError(f"Plan length {total_time:g} s must be within (0, {MAX_PLAN_TIME_S:g}] s.")

    horizon = _number(form["horizon"], "MPC horizon")
    lo, hi = HORIZON_RANGE
    if horizon != int(horizon) or not lo <= horizon <= hi:
        raise ValueError(f"MPC horizon must be a whole number from {lo} to {hi}.")
    rod_cycle = _number(form["rod_cycle"], "Rod rotation")
    if not 0 <= rod_cycle <= ROD_CYCLE_MAX_S:
        raise ValueError(f"Rod rotation must be 0 (off) to {ROD_CYCLE_MAX_S:g} s.")

    request = {
        "action": "plan_start",
        "pv": pv,
        "schedule": schedule_to_string(schedule),
        "plan_time": total_time,
        "plan_dt": float(form["plan_dt"]),
        "horizon": int(horizon),
        "rod_cycle_time": rod_cycle,
    }
    if location:
        request["location"] = location
    return request


def pv_label(pv):
    return "Power (W)" if pv == "power" else "Thermal flux (n/cm²/s)"


def _stride(n):
    """Step that keeps at most MAX_PLOT_POINTS of n points (plus the last)."""
    return max(1, -(-n // MAX_PLOT_POINTS))


def _decimate(values, stride):
    """Every stride-th value, always keeping the last."""
    values = np.asarray(values, dtype=float)
    if stride <= 1 or len(values) == 0:
        return values
    picked = values[::stride]
    return picked if (len(values) - 1) % stride == 0 else np.append(picked, values[-1])


def plan_from_message(msg):
    """Arrays for drawing, thinned to MAX_PLOT_POINTS per trace."""
    times = msg.get("times") or []
    stride = _stride(len(times))
    rods = msg.get("rods") or {}
    plan = {
        "times": _decimate(times, stride),
        "setpoint": _decimate(msg.get("setpoint") or [], stride),
        "pv": _decimate(msg.get("pv") or [], stride),
        "rods": {name: _decimate(rods.get(name) or [], stride) for name in ROD_ORDER},
    }
    verify = msg.get("verify") or {}
    v_times = verify.get("times") or []
    v_stride = _stride(len(v_times))
    plan["verify"] = (_decimate(v_times, v_stride), _decimate(verify.get("power") or [], v_stride))
    return plan


def replay_frames(n):
    """Point counts shown per frame: a ~REPLAY_FRAMES sweep, then a hold."""
    if n < 2:
        return []
    frames = list(range(1, n + 1, max(1, n // REPLAY_FRAMES)))
    if frames[-1] != n:
        frames.append(n)
    return frames + [n] * REPLAY_HOLD_FRAMES


def _padded_range(values, frac, min_span):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None
    lo, hi = float(finite.min()), float(finite.max())
    pad = frac * ((hi - lo) or abs(hi) or min_span)
    return [lo - pad, hi + pad]


def fixed_ranges(plan, show_verify):
    """Axis ranges for the whole replay, so the sweep never rescales."""
    t = plan["times"]
    pv_values = [plan["pv"], plan["setpoint"]] + ([plan["verify"][1]] if show_verify else [])
    rod_range = _padded_range(np.concatenate(list(plan["rods"].values()) or [[0.0]]), 0.15, 0.1)
    if rod_range is not None:
        rod_range = [min(rod_range[0], -0.05), max(rod_range[1], 0.05)]
    return {
        "x": [float(t[0]), float(t[-1])],
        "pv": _padded_range(np.concatenate(pv_values), 0.08, 1.0),
        "rods": rod_range,
    }


def build_figure(plan, pv, dark, upto=None, ranges=None, show_verify=False, revision=0):
    """Process variable (top) and rod reactivity (bottom) on a shared time axis."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
    t = plan["times"]
    k = slice(0, upto)
    fig.add_trace(
        go.Scatter(
            x=t,
            y=plan["setpoint"],
            name="Setpoint",
            mode="lines",
            line=dict(color=SETPOINT_COLOR, width=1.5, dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=t[k],
            y=plan["pv"][k],
            name="Planned",
            mode="lines",
            line=dict(color=PLANNED_COLOR, width=2.5),
        ),
        row=1,
        col=1,
    )
    if show_verify and len(plan["verify"][0]):
        fig.add_trace(
            go.Scatter(
                x=plan["verify"][0],
                y=plan["verify"][1],
                name="PKE replay",
                mode="lines",
                line=dict(color=VERIFY_COLOR, width=1.5, dash="dash"),
            ),
            row=1,
            col=1,
        )
    for name in ROD_ORDER:
        fig.add_trace(
            go.Scatter(
                x=t[k],
                y=plan["rods"][name][k],
                name=name,
                mode="lines",
                line=dict(color=ROD_COLORS[name], width=2),
                hovertemplate=f"{name} %{{y:+.3f}} $<extra></extra>",
            ),
            row=2,
            col=1,
        )
    if upto is not None and 0 < upto < len(t):
        fig.add_vline(x=float(t[upto - 1]), line=dict(color="#888", width=1, dash="dot"))
    fig.update_layout(
        template="plotly_dark" if dark else "plotly",
        margin=dict(t=8, b=0, l=0, r=0),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        uirevision=revision,  # keep the user's zoom while redrawing one plan
    )
    fig.update_yaxes(title_text=pv_label(pv), row=1, col=1)
    fig.update_yaxes(title_text="Rod reactivity ($, rel. to now)", row=2, col=1)
    fig.update_xaxes(title_text="Plan time (s)", row=2, col=1)
    if ranges is not None:
        fig.update_xaxes(range=ranges["x"])
        if ranges["pv"] is not None:
            fig.update_yaxes(range=ranges["pv"], row=1, col=1)
        if ranges["rods"] is not None:
            fig.update_yaxes(range=ranges["rods"], row=2, col=1)
    return fig


def cursor_readout(plan, k, pv):
    """'t = 12.0 s · Planned … · Setpoint … · TR +0.012 $ …' at point k."""
    if k is None or k < 1 or k > len(plan["times"]):
        return ""
    i = k - 1
    unit = "W" if pv == "power" else "n/cm²/s"
    parts = [
        f"t = {plan['times'][i]:.1f} s",
        f"Planned {plan['pv'][i]:.4g} {unit}",
        f"Setpoint {plan['setpoint'][i]:.4g}",
    ]
    parts += [f"{n} {plan['rods'][n][i]:+.3f} $" for n in ROD_ORDER if i < len(plan["rods"][n])]
    return " · ".join(parts)


def summarize_result(msg):
    """State values for the completed-plan summary."""
    meta = msg.get("meta") or {}
    finals = msg.get("final_heights") or {}
    initial = (meta.get("initial") or {}).get("heights") or {}
    moves = [
        {
            "name": n,
            "color": ROD_COLORS[n],
            "text": f"{initial.get(n, float('nan')):.0f} → {finals.get(n, float('nan')):.0f}",
        }
        for n in ROD_ORDER
    ]
    vmeta = meta.get("verification") or {}
    if "max_rel_dev" in vmeta:
        verification = (
            f"PKE replay at {vmeta.get('dt', 0) * 1000:.0f} ms: max deviation "
            f"{vmeta['max_rel_dev'] * 100:.2f}%, rms {vmeta['rms_rel_dev'] * 100:.2f}%."
        )
    elif "error" in vmeta:
        verification = f"PKE replay unavailable ({vmeta['error']})."
    else:
        verification = ""
    return {
        "solve": f"Plan complete in {meta.get('solve_wall_s', 0):.1f} s.",
        "moves": moves,
        "verification": verification,
        "warnings": list(meta.get("warnings") or []),
    }


def planner_stream(registry) -> tuple[str, RomStream] | tuple[None, None]:
    """The first loaded stream with a request port; that port is the controller's."""
    for name in stream_src_ids(registry):
        stream = streams[name]
        if getattr(stream, "_request_port", None) is not None:
            return name, stream
    return None, None


def option_for(view_id):
    return {
        "name": f"experiment_view_{view_id}",
        "label": "Experiment Planning",
        "multi_picker": False,
        "picker": False,
        "owns_color_bar": True,
        "icon": "mdi-flask-outline",
        "allowed_categories": None,
    }


def initialize(server, registry: VeraDataRegistry, view_id):
    state, ctrl = server.state, server.controller
    option = option_for(view_id)

    def key(name):
        return f"plan_{name}_{view_id}"

    view_key = f"grid_view_{view_id}"
    options_key = f"grid_options_{view_id}"
    update_fn_name = f"update_plan_plot_{view_id}"

    form_defaults = {
        "kind": "hold",
        "pv": "power",
        "hold_value": "",
        "hold_duration": "120",
        "low": "",
        "high": "",
        "lead": "2",
        "t_high": "15",
        "t_between": "15",
        "t_tail": "13",
        "plan_dt": PLAN_DEFAULTS["plan_dt"],
        "horizon": str(PLAN_DEFAULTS["horizon"]),
        "rod_cycle": f"{PLAN_DEFAULTS['rod_cycle_time']:g}",
    }
    pv_items = [{"text": "Power (W)", "value": "power"}] + [
        {"text": f"Flux @ {loc} (n/cm²/s)", "value": f"flux:{loc}"} for loc in PLAN_FLUX_LOCATIONS
    ]
    for name, value in {
        **form_defaults,
        "form_open": True,
        "controller": "",
        "pending": False,  # a controller request is in flight
        "solving": False,  # a planner we started is streaming
        "progress": 0,
        "status": "Idle — no plan requested.",
        "status_error": False,
        "has_plan": False,
        "summary": None,
        "replay_n": 0,
        "replay_k": 0,
        "playing": False,
        "readout": "",
    }.items():
        state.setdefault(key(name), value)

    # Lifecycle flags
    session = {
        "busy_pending": False,  # next plan_start replaces a running planner
        "plan_complete": False,  # the current planner already delivered its result
        "pending_clear": False,  # retire the shown plan on the replacement's 1st frame
        "listener": None,  # asyncio task reading the planner's PUB socket
        "player": None,  # asyncio task advancing the replay
        "plan": None,  # arrays of the plan on screen
        "pv": "power",  # pv of the plan on screen
        "next_pv": "power",  # pv of the requested plan, applied at its first frame
        "revision": 0,  # bumped per plan, so a new plan resets the zoom
        "ranges": None,  # fixed axes during replay
        "frames": [],
        "frame_i": 0,
        "last_draw": 0.0,
        "deferred": None,  # progress message awaiting a throttled redraw
    }

    def is_shown():
        return state[view_key].get("name") == option["name"]

    def set_status(text, error=False):
        state[key("status")] = text
        state[key("status_error")] = error

    def draw(upto=None):
        update_fn = getattr(ctrl, update_fn_name, None)
        plan = session["plan"]
        if update_fn is None or plan is None or not is_shown():
            return
        show_verify = session["pv"] == "power"
        update_fn(
            build_figure(
                plan,
                session["pv"],
                state["dark_mode"],
                upto,
                session["ranges"],
                show_verify,
                session["revision"],
            )
        )

    def update_availability():
        name, _ = planner_stream(registry)
        available = name is not None
        state[key("controller")] = name or ""
        others = [o for o in state[options_key] if o["name"] != option["name"]]
        state[options_key] = [*others, option] if available else others
        if is_shown() and not available:
            state[view_key] = empty.option_for(view_id)

    def redraw():
        draw(state[key("replay_k")] or None)

    slot_router(
        server, "experiment_availability", ["src_tree_meta"], on_active_state_change=False
    ).add(view_id, update_availability)
    slot_router(server, "experiment_redraw", ["dark_mode"], on_active_state_change=False).add(
        view_id, redraw, [view_key]
    )

    async def request(payload):
        """Send one controller request; errors come back as a status dict."""
        _, stream = planner_stream(registry)
        if stream is None:
            return {"status": "error", "message": "No stream with a request port is connected."}
        try:
            action = payload["action"].encode()
            reply = await asyncio.to_thread(
                stream.send_request, action, payload, PLAN_REQUEST_TIMEOUT_MS
            )
        except Exception as exc:  # network failure: report, don't crash the UI
            return {"status": "error", "message": str(exc)}
        return reply if isinstance(reply, dict) else {"status": "error", "message": "No reply."}

    def form_values():
        return {name: state[key(name)] for name in form_defaults}

    async def generate():
        try:
            payload = build_request(form_values())
        except (ValueError, KeyError) as exc:
            with state:
                set_status(f"Invalid input: {exc}", error=True)
            return
        if session["busy_pending"] or session["plan_complete"]:
            payload["force"] = True
        with state:
            state[key("pending")] = True
            set_status("Requesting a plan from the controller…")
        reply = await request(payload)
        with state:
            state[key("pending")] = False
            status = reply.get("status")
            if status == "busy":
                session["busy_pending"] = True
                set_status(
                    "A plan is already being computed. Click Generate plan again to replace it.",
                    error=True,
                )
                return
            if status != "ok":
                session["busy_pending"] = True
                set_status(f"Planner start failed: {reply.get('message', reply)}", error=True)
                return
            session["busy_pending"] = False
            session["plan_complete"] = False
            session["pending_clear"] = True  # keep the shown plan until new data
            session["next_pv"] = payload["pv"]
            state[key("progress")] = 0
            state[key("solving")] = True
            state[key("form_open")] = False
            set_status(
                f"Planner started (pid {reply.get('pid')}). The previous plan stays "
                "on screen until the new one streams."
            )
        start_listener(reply.get("pub_port") or PLANNER_PUB_PORT)

    async def cancel():
        with state:
            state[key("pending")] = True
        reply = await request({"action": "plan_cancel"})
        stop_listener()
        with state:
            state[key("pending")] = False
            state[key("solving")] = False
            session["pending_clear"] = False
            session["busy_pending"] = False
            if reply.get("status") == "ok":
                set_status(f"Plan cancelled. {reply.get('message', '')}".strip())
            else:
                set_status(
                    f"Cancel may not have reached the controller: {reply.get('message', reply)}",
                    error=True,
                )

    def start_listener(port):
        stop_listener()
        _, stream = planner_stream(registry)
        if stream is not None:
            session["listener"] = asynchronous.create_task(listen(stream.host, port))

    def stop_listener():
        task, session["listener"] = session["listener"], None
        if task is not None:
            task.cancel()

    async def listen(host, port):
        sub = zmq.asyncio.Context.instance().socket(zmq.SUB)
        sub.setsockopt(zmq.CONFLATE, 1)
        sub.setsockopt(zmq.LINGER, 0)
        sub.connect(f"tcp://{host}:{port}")
        sub.setsockopt_string(zmq.SUBSCRIBE, "")
        try:
            while True:
                if await sub.poll(300):
                    message = await sub.recv_json()
                    with state:
                        on_message(message)
                elif session["deferred"] is not None:
                    with state:
                        show_progress(session["deferred"])
        finally:
            sub.close()

    def on_message(msg):
        kind = msg.get("type")
        if kind == "plan_status":
            phase = msg.get("phase", "?")
            set_status(f"[{phase}] {msg.get('msg', '')}", error=phase == "error")
            if phase == "error":
                state[key("solving")] = False
                session["pending_clear"] = False
                stop_listener()
            return
        if kind not in ("plan_progress", "plan_result"):
            return
        if session["pending_clear"]:  # first frame of the replacement
            session["pending_clear"] = False
            session["pv"] = session["next_pv"]
            session["revision"] += 1
            stop_replay()
            state[key("summary")] = None
        if kind == "plan_progress":
            stop_replay()
            if time.monotonic() - session["last_draw"] < PROGRESS_REDRAW_S:
                session["deferred"] = msg
                return
            show_progress(msg)
            return
        show_result(msg)

    def show_progress(msg):
        session["deferred"] = None
        session["last_draw"] = time.monotonic()
        session["plan"] = plan_from_message(msg)
        session["ranges"] = None
        state[key("has_plan")] = True
        state[key("progress")] = int(msg.get("pct", 0))
        set_status(
            f"Solving: step {msg.get('i')}/{msg.get('n')}, {msg.get('elapsed_s', 0):.0f} s elapsed."
        )
        draw()

    def show_result(msg):
        session["deferred"] = None
        session["plan_complete"] = True
        meta = msg.get("meta") or {}
        session["pv"] = meta.get("pv", session["pv"])
        session["plan"] = plan_from_message(msg)
        state[key("has_plan")] = True
        state[key("progress")] = 100
        state[key("solving")] = False
        state[key("summary")] = summarize_result(msg)
        set_status("Plan ready. Advisory only: rods remain under operator control.")
        stop_listener()
        begin_replay()

    def begin_replay():
        plan = session["plan"]
        n = len(plan["times"])
        session["frames"] = replay_frames(n)
        if not session["frames"]:
            draw()
            return
        session["ranges"] = fixed_ranges(plan, session["pv"] == "power")
        session["frame_i"] = 0
        state[key("replay_n")] = n
        state[key("replay_k")] = n
        state[key("playing")] = True

    def stop_replay():
        state[key("playing")] = False
        state[key("replay_n")] = 0
        state[key("replay_k")] = 0
        state[key("readout")] = ""
        session["frames"] = []

    async def play():
        """Advance the sweep while playing and on screen; loops."""
        try:
            while state[key("playing")] and session["frames"]:
                if is_shown():
                    frames = session["frames"]
                    session["frame_i"] = (session["frame_i"] + 1) % len(frames)
                    with state:
                        state[key("replay_k")] = frames[session["frame_i"]]
                await asyncio.sleep(1 / REPLAY_FPS)
        finally:
            session["player"] = None

    def on_playing():
        if state[key("playing")] and session["player"] is None:
            session["player"] = asynchronous.create_task(play())

    def on_replay_k():
        k = state[key("replay_k")]
        if not k or session["plan"] is None:
            return
        n = state[key("replay_n")]
        state[key("readout")] = cursor_readout(session["plan"], k, session["pv"]) if k < n else ""
        draw(k)

    slot_router(server, "experiment_playing", [], on_active_state_change=False).add(
        view_id, on_playing, [key("playing")]
    )
    slot_router(server, "experiment_replay", [], on_active_state_change=False).add(
        view_id, on_replay_k, [key("replay_k")]
    )

    def toggle_form():
        state[key("form_open")] = not state[key("form_open")]

    kind = key("kind")
    with DivLayout(server, template_name=option["name"]) as layout:
        layout.root.style = "height: 100%; width: 100%; display: flex; flex-direction: column;"

        with html.Div(style=f"{SECTION_STYLE} {ROW_STYLE} flex-wrap: wrap;"):
            with vuetify.VBtn(small=True, depressed=True, click=toggle_form):
                vuetify.VIcon(
                    v_text=f"{key('form_open')} ? 'mdi-chevron-up' : 'mdi-tune'",
                    small=True,
                    left=True,
                )
                html.Span("{{ %s ? 'Hide setup' : 'Plan setup' }}" % key("form_open"))
            html.Span(
                "{{ %s }}" % key("status"),
                classes=(
                    f"'text-body-2 ' + ({key('status_error')} ? 'error--text' : 'text--secondary')",
                ),
                style="flex: 1 1 200px; min-width: 0;",
            )
            html.Span(
                "via {{ %s }}" % key("controller"),
                v_show=(key("controller"),),
                classes="text-caption text--secondary",
            )
            with vuetify.VBtn(
                small=True,
                text=True,
                color="error",
                v_show=(key("solving"),),
                disabled=(key("pending"),),
                click=cancel,
            ):
                vuetify.VIcon("mdi-stop", small=True, left=True)
                html.Span("Cancel plan")
        vuetify.VProgressLinear(
            value=(key("progress"),),
            v_show=(f"{key('solving')} || {key('progress')} > 0",),
            indeterminate=(f"{key('pending')} && !{key('solving')}",),
            height=3,
        )

        # Setup form
        with html.Div(v_show=(key("form_open"),), style=SECTION_STYLE):
            with html.Div(style=f"{ROW_STYLE} flex-wrap: wrap; gap: 12px 16px;"):
                vuetify.VSelect(
                    v_model=(kind,),
                    items=("plan_kinds", KINDS),
                    label="Experiment",
                    style=FIELD_STYLE,
                    **FIELD_PROPS,
                )
                vuetify.VSelect(
                    v_model=(key("pv"),),
                    items=(f"plan_pv_items_{view_id}", pv_items),
                    label="Process variable",
                    style=FIELD_STYLE,
                    **FIELD_PROPS,
                )
            with html.Div(style=f"{ROW_STYLE} flex-wrap: wrap; gap: 12px 16px; margin-top: 12px;"):
                hold = f"{kind} === 'hold'"
                wave = f"{kind} !== 'hold'"
                for name, label, hint, show in (
                    ("hold_value", "Hold value", "blank = current", hold),
                    ("hold_duration", "Hold duration", "s", hold),
                    ("low", "Low value", "blank = current", wave),
                    ("high", "High value", "e.g. 9.5e5", wave),
                    ("lead", "Lead-in at low", "s", wave),
                    ("t_high", "Time at high", "s", wave),
                    ("t_between", "Time between pulses", "s", f"{kind} === 'double'"),
                    ("t_tail", "Trailing time at low", "s", wave),
                ):
                    extra = (
                        {"suffix": "s"}
                        if hint == "s"
                        else {"placeholder": hint, "persistent_placeholder": True}
                    )
                    vuetify.VTextField(
                        v_model=(key(name),),
                        v_show=(show,),
                        label=label,
                        style=FIELD_STYLE,
                        **FIELD_PROPS,
                        **extra,
                    )
            with html.Div(style=f"{ROW_STYLE} flex-wrap: wrap; gap: 12px 16px; margin-top: 12px;"):
                vuetify.VSelect(
                    v_model=(key("plan_dt"),),
                    items=(
                        "plan_dt_items",
                        [{"text": f"{v:.2f} s", "value": v} for v in PLAN_DT_CHOICES],
                    ),
                    label="Plan step (finer = slower)",
                    style=FIELD_STYLE,
                    **FIELD_PROPS,
                )
                vuetify.VTextField(
                    v_model=(key("horizon"),),
                    label=f"MPC horizon ({HORIZON_RANGE[0]}–{HORIZON_RANGE[1]} steps)",
                    style=FIELD_STYLE,
                    **FIELD_PROPS,
                )
                vuetify.VTextField(
                    v_model=(key("rod_cycle"),),
                    label="Rod rotation (0 = off)",
                    suffix="s",
                    style=FIELD_STYLE,
                    **FIELD_PROPS,
                )
            with html.Div(style=f"{ROW_STYLE} margin-top: 12px;"):
                vuetify.VSpacer()
                vuetify.VBtn(
                    "Generate plan",
                    depressed=True,
                    color="primary",
                    loading=(key("pending"),),
                    disabled=(key("pending"),),
                    click=generate,
                )

        vuetify.VDivider()

        # Plots
        with html.Div(style="flex: 1; min-height: 200px; position: relative; padding: 4px 16px 0;"):
            with html.Div(
                style="width: 100%; height: 100%;",
                v_bind_style=(f"{{ visibility: {key('has_plan')} ? 'visible' : 'hidden' }}",),
            ):
                figure = plotly.Figure(
                    display_logo=False,
                    display_mode_bar=False,
                    style="width: 100%; height: 100%;",
                )
                setattr(ctrl, update_fn_name, figure.update)
            html.Div(
                "No plan yet. Open Plan setup and click Generate plan.",
                v_if=(f"!{key('has_plan')}",),  # v-show loses to d-flex's !important
                classes="text-body-2 text--secondary d-flex align-center justify-center",
                style="position: absolute; inset: 0;",
            )

        # Replay of the finished plan: play/pause and a scrub slider.
        with html.Div(v_show=(f"{key('replay_n')} > 1",), style=f"{SECTION_STYLE} {ROW_STYLE}"):
            with vuetify.VBtn(
                icon=True,
                small=True,
                click=f"{key('playing')} = !{key('playing')}",
                title="Play / pause the plan replay",
            ):
                vuetify.VIcon(v_text=f"{key('playing')} ? 'mdi-pause' : 'mdi-play'")
            vuetify.VSlider(
                v_model=(key("replay_k"),),
                min=1,
                max=(key("replay_n"),),
                dense=True,
                hide_details=True,
                start=f"{key('playing')} = false",
            )
        html.Div(
            "{{ %s }}" % key("readout"),
            v_show=(key("readout"),),
            classes="text-caption text--secondary",
            style="padding: 0 16px 4px; font-variant-numeric: tabular-nums;",
        )

        # Summary of the completed plan.
        with html.Div(v_if=(key("summary"),), style=f"{SECTION_STYLE} padding-bottom: 12px;"):
            with html.Div(style=f"{ROW_STYLE} flex-wrap: wrap; column-gap: 16px;"):
                html.Span(
                    "{{ %s.solve }}" % key("summary"), classes="text-body-2 font-weight-medium"
                )
                html.Span("Rod heights, now → end:", classes="text-caption text--secondary")
                with html.Div(
                    v_for=f"move in {key('summary')}.moves",
                    key="move.name",
                    style=f"{ROW_STYLE} gap: 6px;",
                ):
                    html.Div(
                        style="width: 8px; height: 16px; border-radius: 2px;",
                        v_bind_style="{ backgroundColor: move.color }",
                    )
                    html.Span(
                        "{{ move.name }} {{ move.text }}",
                        classes="text-body-2",
                        style="font-variant-numeric: tabular-nums;",
                    )
            html.Div(
                "{{ %s.verification }}" % key("summary"),
                v_show=(f"{key('summary')}.verification",),
                classes="text-caption text--secondary mt-1",
            )
            vuetify.VAlert(
                "{{ warning }}",
                v_for=f"warning in {key('summary')}.warnings",
                key="warning",
                type="warning",
                dense=True,
                text=True,
                classes="mt-2 mb-0",
            )
