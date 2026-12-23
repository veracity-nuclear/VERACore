import functools
import os
import time
from contextlib import contextmanager

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from trame_server.core import State

from vera_core.data.dtypes import NUM_NODES, VeraDtype
from vera_core.data.model import VeraOutCore
from vera_core.data.registry import VeraDataRegistry
from vera_core.data.thresholds import ThresholdCondition

MULTI_SEP = "\x1f"


def format_label(file, key, group=None, *, source_identifier=True):
    suffix = f" / Group {group}" if group is not None else ""
    base = key.replace("_", " ").upper()
    return f"{base}{suffix} | {file}" if source_identifier else f"{base}{suffix}"


def get_next_y_from_layout(layout):
    next_y = 0
    for item in layout:
        y, h = item.get("y", 0), item.get("h", 1)
        if y + h > next_y:
            next_y = y + h
    return next_y


def is_view_locked(state: State, view_id):
    view_loading = False
    if state.has(f"view_loading_{view_id}"):
        view_loading = state[f"view_loading_{view_id}"]
    return bool(state[f"locked_{view_id}"]) and not bool(view_loading)


def is_non_active_view(state: State, view_id: int, option: dict[str, str]) -> bool:
    return state[f"grid_view_{view_id}"]["name"] != option["name"] or is_view_locked(state, view_id)


def get_time(state: State, view_id) -> int | None:
    frozen_sels = state[f"locked_{view_id}"]
    if not frozen_sels or not isinstance(frozen_sels, dict):
        return state["selected_time"]
    return frozen_sels.get("selected_time", None)


def _layer_elevation(axial_mesh, layer):
    mesh = np.asarray(axial_mesh, dtype=float)
    if mesh.ndim == 2:
        mesh = mesh.mean(axis=1)
    if not 0 <= layer < mesh.shape[0]:
        return None
    return float(np.round(mesh[layer], 2))


def set_info(view_id, state: State, registry: VeraDataRegistry):
    if is_view_locked(state=state, view_id=view_id):
        return
    indices = get_safe_idxs(view_id, state, registry)
    if not indices:
        return
    j, i, layer, assy, src_id, ds_name, time, surface = indices
    vera_source = registry.get(src_id)
    dtype = vera_source.get_dataset_dtype(ds_name, state_idx=time)
    axial_mesh = vera_source.core.get_axial_mesh_means(dataset_type=dtype)
    exposure = (
        vera_source.get_dataset("exposure", state_idx=time)
        if vera_source.get_dataset_shape("exposure", state_idx=time) is not None
        else None
    )
    state[f"label_info_{view_id}"] = {
        "Exposure": np.round(exposure[0], decimals=3) if exposure is not None else "not recorded",
        "Assembly": vera_source.core.assembly_label(assy, dtype),
        "Layer": _layer_elevation(axial_mesh, layer) if dtype.has_axial_dim() else None,
        "Pin_x": int(i),
        "Pin_y": int(j),
    }


def _get_assy_idx(ds_dtype: VeraDtype, state: State, src_core: VeraOutCore, view_id: int):
    is_comp = ds_dtype.is_computational()
    is_detector = ds_dtype.is_detector()
    frozen_selections = state[f"locked_{view_id}"]
    if isinstance(frozen_selections, dict) and frozen_selections:
        i, j = (
            frozen_selections["selected_assembly_ij"]["i"],
            frozen_selections["selected_assembly_ij"]["j"],
        )
    else:
        i, j = state.selected_assembly_ij["i"], state.selected_assembly_ij["j"]
    assy = src_core.reduced_core_map_assembly(i, j, is_comp=is_comp, is_detector=is_detector)
    return assy


def get_safe_idxs(
    view_id: int,
    state: State,
    registry: VeraDataRegistry,
    sel_src_id: str | None = None,
    sel_dataset_name: str | None = None,
) -> tuple | None:
    """Returns (selected_j, selected_i, selected_layer, selected_assembly, src_id, dataset_name, selected_time, selected_surface)"""
    dataset_name = state[f"selected_array_{view_id}"] if not sel_dataset_name else sel_dataset_name
    src_id = state[f"selected_src_id_{view_id}"] if not sel_src_id else sel_src_id
    vera_source = registry.get(src_id)
    if vera_source is None:
        return None
    core = vera_source.core
    vdtype = vera_source.get_dataset_dtype(dataset_name)
    if vdtype == VeraDtype.UNKNOWN:
        return None
    sel_assy = _get_assy_idx(vdtype, state, core, view_id)
    if sel_assy < 0:
        return None
    frozen_selections = state[f"locked_{view_id}"]
    selections = (
        frozen_selections if frozen_selections and isinstance(frozen_selections, dict) else state
    )
    sel_j = int(selections["selected_j"])
    sel_i = int(selections["selected_i"])

    sel_layer = registry.global_axial_idx_to_src_idx(
        src_id,
        vdtype,
        int(np.clip(selections["selected_layer"], 0, len(registry.global_axial_mesh) - 1)),
    )

    core_shape = core.get_core_shape(dataset_type=vdtype)
    if len(core_shape) != 4:
        raise ValueError("core_shape must have 4 dim: npy, npx, nax, nass")
    npy, npx, nax, nass = core_shape
    ncy, ncx = npy + 1, npx + 1

    safe_y = ncy if vdtype.is_channel() else npy
    safe_x = ncx if vdtype.is_channel() else npx

    safe_j = int(np.clip(sel_j, 0, safe_y - 1))
    safe_i = int(np.clip(sel_i, 0, safe_x - 1))
    safe_layer = int(np.clip(sel_layer, 0, nax - 1))
    safe_assy_idx = int(np.clip(sel_assy, 0, nass - 1))

    sel_time = max(0, min(get_time(state, view_id), len(vera_source.states) - 1))
    surface = int(selections["selected_surface"])
    return (safe_j, safe_i, safe_layer, safe_assy_idx, src_id, dataset_name, sel_time, surface)


def convert_ji_to_node(selected_j, selected_i):
    return np.clip((selected_i + selected_j * int(NUM_NODES / 2)), 0, NUM_NODES - 1)


def has_src(registry: VeraDataRegistry, *args, **kwargs):
    return registry.default_src_id is not None


def requires_src(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if not has_src(*args, **kwargs):
            return
        return func(*args, **kwargs)

    return wrapper


def default_dataset_name(names: dict) -> str | None:
    """Source's default dataset, preferring pin_powers, then the pin category,
    then the first available. names maps category_title -> dataset_name."""
    if not names:
        return None
    if "pin_powers" in names.values():
        return "pin_powers"
    pin = VeraDtype.PIN.title
    if pin in names:
        return names[pin]
    return next(iter(names.values()))


def get_thresholds(state: State, view_id: int) -> list[ThresholdCondition]:
    selected_src_id = state[f"selected_src_id_{view_id}"]
    selected_array = state[f"selected_array_{view_id}"]
    thres_key = format_label(selected_src_id, selected_array)
    global_thres_key = format_label(selected_src_id, selected_array, source_identifier=False)
    thresholds_to_apply = state["thresholds"].get(thres_key, []) + state["thresholds"].get(
        global_thres_key, []
    )
    return thresholds_to_apply


def pick_group(groups: list, group: int | None = None):
    """
    The one selected group, or all of them when group is None.
    group is the user selected 1-based group index so must subtract -1 to convert to 0-based
    """
    if group is None or not groups or group < 1:
        return groups
    group -= 1
    return [groups[min(max(group, 0), len(groups) - 1)]]


def decode_tokens(tokens):
    """[(src_id, array_name, group)] from serialized multi-picker tokens.

    A two-field token means all groups (group None); this includes every token
    written before groups existed. `group` is 1-based. Malformed entries drop.
    """
    triples = []
    for token in tokens:
        src_id, sep, rest = token.partition(MULTI_SEP)
        if not sep:
            continue
        array_name, _, group = rest.partition(MULTI_SEP)
        triples.append((src_id, array_name, int(group) if group else None))
    return triples


def encode_tokens(triples):
    return [
        f"{s}{MULTI_SEP}{a}" if g is None else f"{s}{MULTI_SEP}{a}{MULTI_SEP}{g}"
        for s, a, g in triples
    ]


def get_multi_selected_src(state: State, view_id: int | str) -> list[tuple[str, str, int | None]]:
    """(src_id, dataset, group) per selection; group is 1-based, None = all."""
    return decode_tokens(state[f"multi_selected_{view_id}"])


ACTIVE_STATE_EVENT = "on_vera_out_active_state_index_changed"

# Set VERA_PROFILE_MS to log every view update slower than that many ms.
_PROFILE_MS = float(os.getenv("VERA_PROFILE_MS", "-1"))


@contextmanager
def profiled(label: str):
    """Log the block's duration when profiling is on and it is slow enough."""
    if _PROFILE_MS < 0:
        yield
        return
    start = time.perf_counter()
    try:
        yield
    finally:
        ms = (time.perf_counter() - start) * 1e3
        if ms >= _PROFILE_MS:
            print(f"[profile] {ms:8.1f} ms  {label}", flush=True)


class SlotRouter:
    """One state listener per view module, routing each change to the slots it affects."""

    def __init__(
        self, state: State, ctrl, global_keys, on_active_state_change=True, name="", draws=None
    ):
        self._name = name
        self._state = state
        self._global_keys = frozenset(global_keys)
        self._slots_by_key: dict[str, list] = {}
        self._updates: dict = {}
        if self._global_keys:
            state.change(*self._global_keys)(self._on_change)
        self._draws = on_active_state_change if draws is None else draws
        self._stale: set = set()  # hidden cards that missed an update
        if on_active_state_change:
            ctrl.add(ACTIVE_STATE_EVENT)(self._update_all)
        if self._draws:
            state.change("current_page", "grid_layout")(self._run_stale)

    def add(self, view_id, update, slot_keys=()):
        """Register `update()` for view_id, run on global keys and on `slot_keys`."""
        self._updates[view_id] = update
        new_keys = [key for key in slot_keys if key not in self._slots_by_key]
        for key in slot_keys:
            self._slots_by_key.setdefault(key, []).append(view_id)
        if new_keys:
            self._state.change(*new_keys)(self._on_change)

    def _is_hidden(self, view_id):
        """Whether the card is off the shown page. Loading cards always draw."""
        if self._state[f"view_loading_{view_id}"]:
            return False
        page = self._state["current_page"]
        return not any(
            card["i"] == view_id and card.get("page", 0) == page
            for card in self._state["grid_layout"]
        )

    def _run_stale(self, **_):
        """Draw the cards that missed an update and are now shown."""
        for view_id in list(self._stale):
            self._run(view_id)

    def _run(self, view_id):
        if self._draws and self._is_hidden(view_id):
            self._stale.add(view_id)
            return
        self._stale.discard(view_id)
        with profiled(f"{self._name} view {view_id}"):
            self._updates[view_id]()

    def _update_all(self, **_):
        for view_id in list(self._updates):
            self._run(view_id)

    def _on_change(self, **_):
        modified = set(self._state.modified_keys)
        if modified & self._global_keys:
            self._update_all()
            return
        view_ids = {
            vid for key in modified & self._slots_by_key.keys() for vid in self._slots_by_key[key]
        }
        for view_id in view_ids:
            self._run(view_id)


_routers: dict[tuple[int, str], SlotRouter] = {}


def slot_router(
    server, name: str, global_keys, on_active_state_change=True, draws=None
) -> SlotRouter:
    """The router for `name` on this server, created on first use.

    draws: skip cards on hidden pages. Defaults to on_active_state_change.
    """
    key = (id(server.state), name)
    if key not in _routers:
        _routers[key] = SlotRouter(
            server.state, server.controller, global_keys, on_active_state_change, name, draws
        )
    return _routers[key]


def new_figure(dark: bool, *data) -> go.Figure:
    """Figure themed through Plotly's default, which avoids a copy per figure."""
    template = "plotly_dark" if dark else "plotly"
    if pio.templates.default != template:  # setting it is slow too
        pio.templates.default = template
    return go.Figure(*data)
