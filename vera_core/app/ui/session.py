import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from trame_server.core import State

from vera_core.data.dtypes import FileOverrides
from vera_core.data.registry import VeraDataRegistry

SESSION_GLOBAL_KEYS = [
    "selected_assembly_ij",
    "selected_layer",
    "selected_time",
    "selected_i",
    "selected_j",
    "selected_surface",
    "dark_mode",
    "max_layer",
    "thresholds",
    "color_preset",
    "pages",
    "current_page",
]

SESSION_VERSION = 1


@dataclass
class ViewSession:
    view_id: int
    option: dict
    layout: dict | None
    selected_src_id: str
    selected_array: str
    selected_label: str
    multi_selected: list
    multi_label: str
    locked: dict | bool
    selected_group: int | None = None
    assembly_decimals: int = 2
    # Volume-view crop; defaulted so pre-crop sessions still deserialize.
    crop_enabled: bool = False
    crop_mode: str = "keep"
    crop_x: list = field(default_factory=lambda: [0.0, 1.0])
    crop_y: list = field(default_factory=lambda: [0.0, 1.0])
    crop_z: list = field(default_factory=lambda: [0.0, 1.0])
    camera: dict | None = None
    selected_time_axis: str = "state_count"
    time_axes: list[str] = field(default_factory=lambda: ["state_count"])


@dataclass
class Session:
    version: int
    stream_ports: dict
    file_paths: dict[str, str]
    file_overrides: FileOverrides
    default_src_id: str | None
    globals: dict[str, object]
    views: list[ViewSession]
    recipes: list[dict] = field(default_factory=list)


def recipe_sources(recipe) -> set:
    """The src_ids a recipe depends on — used for load validation and save filtering."""
    if recipe["kind"] == "derive":
        return {recipe["src_id"]}
    if recipe["kind"] == "diff":
        return {recipe["ref_src_id"], recipe["comp_src_id"]}
    return set()


def build_session(
    state: State, registry: "VeraDataRegistry", all_view_ids: list, frozen=False
) -> Session:
    placed = state.grid_layout or []
    views = []
    vid_layouts = {entry["i"]: entry for entry in placed}
    for vid in all_view_ids:
        option = state[f"grid_view_{vid}"]
        views.append(
            ViewSession(
                view_id=vid,
                option=option,
                layout=vid_layouts.get(vid, None),
                selected_src_id=state[f"selected_src_id_{vid}"],
                selected_array=state[f"selected_array_{vid}"],
                selected_label=state[f"selected_label_{vid}"],
                selected_group=state[f"selected_group_{vid}"],
                multi_selected=list(state[f"multi_selected_{vid}"]),
                multi_label=state[f"multi_label_{vid}"],
                locked=state[f"locked_{vid}"],
                assembly_decimals=int(state[f"assembly_decimals_{vid}"])
                if state.has(f"assembly_decimals_{vid}")
                else 2,
                crop_enabled=bool(state[f"crop_enabled_{vid}"]),
                crop_mode=state[f"crop_mode_{vid}"],
                crop_x=list(state[f"crop_x_{vid}"]),
                crop_y=list(state[f"crop_y_{vid}"]),
                crop_z=list(state[f"crop_z_{vid}"]),
                camera=state[f"camera_{vid}"] if state.has(f"camera_{vid}") else None,
                selected_time_axis=state[f"selected_time_axis_{vid}"],
                time_axes=list(state[f"time_axes_{vid}"]),
            )
        )

    open_ports = state.ports_opened
    file_paths = {
        src_id: src_prov
        for src_id, src_prov in registry.all_sources().items()
        if src_id not in open_ports
    }
    globals_ = {k: state[k] for k in SESSION_GLOBAL_KEYS if state.has(k)}
    globals_["frozen"] = bool(frozen)
    recipes = state.derived_recipes if state.has("derived_recipes") else []
    all_recipes = state.recipes if state.has("recipes") else []
    recipes = [r for r in all_recipes if recipe_sources(r) <= set(file_paths)]
    file_overrides = state["file_overrides"]
    session = Session(
        version=SESSION_VERSION,
        file_paths=file_paths,
        stream_ports=open_ports,
        file_overrides=file_overrides,
        default_src_id=registry.default_src_id,
        globals=globals_,
        views=views,
        recipes=recipes,
    )
    return session


def save_session(
    state, registry: VeraDataRegistry, all_view_ids: list, out_path: str, frozen: bool = False
):
    session = build_session(state, registry, all_view_ids, frozen=frozen)
    Path(out_path).write_text(json.dumps(asdict(session), indent=2))
