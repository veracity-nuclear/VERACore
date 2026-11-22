import weakref

import numpy as np
from trame.ui.html import DivLayout
from trame.widgets import html, vtk, vuetify
from vtkmodules.vtkCommonDataModel import vtkImageData, vtkPiecewiseFunction
from vtkmodules.vtkFiltersSources import vtkCylinderSource
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkColorTransferFunction,
    vtkPolyDataMapper,
    vtkRenderer,
    vtkRenderWindow,
    vtkRenderWindowInteractor,
    vtkVolume,
    vtkVolumeProperty,
)
from vtkmodules.vtkRenderingVolumeOpenGL2 import vtkSmartVolumeMapper

from vera_core.data.dtypes import VeraDtype
from vera_core.data.model import VeraDataSource, VeraOutCore
from vera_core.data.registry import VeraDataRegistry
from vera_core.data.thresholds import apply_thresholds
from vera_core.widgets import vera

from ..color_presets import rgb_points
from ..features import StreamMenu
from ..helpers import get_thresholds, get_time, is_non_active_view, slot_router
from ..views import empty
from ..views.volume_view import bg_for_theme, load_volume, pin_volume, schedule_fit

ROD_MAP = "control_rod_map"
ROD_NAMES = "control_rod_names"
ROD_STROKE = "control_rod_stroke"
ROD_MAX_POSITION = 960  # console units at full withdrawal

ROD_COLORS = {"TR": "#00d9ff", "RR": "#ff00ff", "S1": "#ffff00", "S2": "#00ff88"}
FALLBACK_COLORS = ("#ff9800", "#90caf9", "#f48fb1", "#c5e1a5")
ROD_RADIUS_CELLS = 0.8
DEFAULT_PIN_OPACITY = 0.15
NO_VALUE = "—"


def option_for(view_id):
    return {
        "name": f"control_rod_view_{view_id}",
        "label": "Control Rods",
        "multi_picker": False,
        "icon": "mdi-arrow-up-down-bold",
        # Rod cells index the pin lattice, so only PIN datasets line up with them.
        "allowed_categories": [VeraDtype.PIN.title],
    }


def rod_color(name, index):
    return ROD_COLORS.get(name, FALLBACK_COLORS[index % len(FALLBACK_COLORS)])


def _decode(name):
    return name.decode() if isinstance(name, bytes) else str(name)


def rod_cells(rod_map, names, pins_per_cell=(1, 1)):
    """{name: (row, col)} of each rod in the rod_map"""
    npy, npx = pins_per_cell
    cells = {}
    for rod_id, name in enumerate(names, start=1):
        found = np.argwhere(np.asarray(rod_map) == rod_id)
        if len(found):
            row, col = found.mean(axis=0)
            cells[name] = (row * npy + (npy - 1) / 2, col * npx + (npx - 1) / 2)
    return cells


def rod_z(position, stroke_bottom, stroke_height):
    """(bottom, top) of a rod's poison section"""
    fraction = min(max(position / ROD_MAX_POSITION, 0.0), 1.0)
    bottom = stroke_bottom + stroke_height * fraction
    return bottom, bottom + stroke_height


def rod_stroke(axial_mesh, stroke=None):
    """(bottom, height)"""
    z_bottom, z_top = (axial_mesh[0], axial_mesh[-1]) if stroke is None else stroke
    return float(z_bottom - axial_mesh[0]), float(z_top - z_bottom)


_layouts: "weakref.WeakKeyDictionary[VeraOutCore, tuple]" = weakref.WeakKeyDictionary()


def rod_layout(core: VeraOutCore):
    """(names, {name: (row, col)}, (stroke_bottom, stroke_height)) for a core
    that defines rods on its core-map grid, else None.

    Only found layouts are cached: a streamed core may receive rod data later.
    """
    if core in _layouts:
        return _layouts[core]
    names = core.get(ROD_NAMES)
    rod_map = core.get(ROD_MAP)
    if names is None or rod_map is None or np.shape(rod_map) != np.shape(core.reduced_core_map):
        return None
    names = [_decode(n) for n in np.asarray(names).ravel()]
    pins_per_cell = (max(core.npy or 1, 1), max(core.npx or 1, 1))
    stroke = core.get(ROD_STROKE)
    layout = (
        names,
        rod_cells(rod_map, names, pins_per_cell),
        rod_stroke(core.axial_mesh, None if stroke is None else np.ravel(stroke)[:2]),
    )
    _layouts[core] = layout
    return layout


def has_rod_data(src: VeraDataSource):
    layout = rod_layout(src.core)
    return layout is not None and all(name in src.active_state for name in layout[0])


def rod_position(st, name):
    dataset = st.get(name)
    return float(dataset[0]) if dataset is not None else None


def _opacity_points(opacity):
    """Values near zero (empty lattice cells) are transparent, all else `opacity`."""
    return [
        (-10.0, opacity),
        (-1e-20, opacity),
        (-5e-21, 0.0),
        (5e-21, 0.0),
        (1e-20, opacity),
        (10.0, opacity),
    ]


def _overlay_button(icon, **kwargs):
    with vuetify.VBtn(icon=True, small=True, **kwargs):
        vuetify.VIcon(icon, small=True)


def initialize(server, registry: VeraDataRegistry, view_id):
    state = server.state
    option = option_for(view_id)
    state[f"grid_options_{view_id}"] = state[f"grid_options_{view_id}"] + [option]

    view_key = f"grid_view_{view_id}"
    options_key = f"grid_options_{view_id}"
    src_key = f"selected_src_id_{view_id}"
    array_key = f"selected_array_{view_id}"
    color_key = f"color_range_{view_id}_0"
    rods_key = f"control_rods_{view_id}"
    message_key = f"control_rods_message_{view_id}"
    opacity_key = f"control_rods_pin_opacity_{view_id}"

    state.setdefault(rods_key, [])
    state.setdefault(message_key, "")
    state.setdefault(opacity_key, DEFAULT_PIN_OPACITY)

    # VTK pipeline: one translucent volume plus one cylinder actor per rod.
    ren = vtkRenderer()
    ren.SetBackground(*bg_for_theme(state["dark_mode"]))
    ren_win = vtkRenderWindow()
    ren_win.AddRenderer(ren)
    ren_win.OffScreenRenderingOn()
    iren = vtkRenderWindowInteractor()
    iren.SetInteractorStyle(vtkInteractorStyleTrackballCamera())
    iren.SetRenderWindow(ren_win)

    opacity_fn = vtkPiecewiseFunction()
    color_fn = vtkColorTransferFunction()
    volume_property = vtkVolumeProperty()
    volume_property.SetColor(color_fn)
    volume_property.SetScalarOpacity(opacity_fn)
    volume_data = vtkImageData()
    mapper = vtkSmartVolumeMapper()
    mapper.SetInputData(volume_data)
    mapper.SetAutoAdjustSampleDistances(True)
    volume = vtkVolume()
    volume.SetMapper(mapper)
    volume.SetProperty(volume_property)
    ren.AddVolume(volume)
    ren.GetActiveCamera().Pitch(90)
    ren.GetActiveCamera().OrthogonalizeViewUp()

    ctx = {
        "ren": ren,
        "ren_win": ren_win,
        "fitted": False,
        "fit_task_running": False,
        "fit_bounds": None,
        "pending_camera": None,
        "view_update": lambda: None,
    }
    rod_actors: dict[str, tuple[vtkCylinderSource, vtkActor]] = {}

    def is_shown():
        return state[view_key].get("name") == option["name"]

    def render():
        ren_win.Render()
        ctx["view_update"]()

    def sync_rod_actors(names):
        """Keep exactly one actor per rod name, colored to match the strip."""
        for name in set(rod_actors) - set(names):
            ren.RemoveActor(rod_actors.pop(name)[1])
        for index, name in enumerate(names):
            if name in rod_actors:
                continue
            source = vtkCylinderSource()
            source.SetResolution(48)
            rod_mapper = vtkPolyDataMapper()
            rod_mapper.SetInputConnection(source.GetOutputPort())
            actor = vtkActor()
            actor.SetMapper(rod_mapper)
            actor.RotateX(90)  # the source's axis is y; rods run along z
            color = rod_color(name, index).lstrip("#")
            actor.GetProperty().SetColor(*(int(color[i : i + 2], 16) / 255 for i in (0, 2, 4)))
            ren.AddActor(actor)
            rod_actors[name] = (source, actor)

    def place_rods(src: VeraDataSource, state_idx):
        """Move every rod to its height in states[state_idx]; returns the strip rows."""
        layout = rod_layout(src.core)
        if layout is None:
            sync_rod_actors([])
            return []
        names, cells, (stroke_bottom, stroke_height) = layout
        sync_rod_actors(names)
        x_min, _, y_min, _, z_min, _ = volume_data.GetBounds()
        pitch_x, pitch_y, _ = volume_data.GetSpacing()
        radius = ROD_RADIUS_CELLS * min(pitch_x, pitch_y)
        st = src.states[state_idx]
        strip = []
        for index, name in enumerate(names):
            source, actor = rod_actors[name]
            position = rod_position(st, name)
            visible = position is not None and name in cells
            actor.SetVisibility(visible)
            if visible:
                row, col = cells[name]
                bottom, top = rod_z(position, z_min + stroke_bottom, stroke_height)
                source.SetHeight(stroke_height)
                source.SetRadius(radius)
                actor.SetPosition(x_min + row * pitch_x, y_min + col * pitch_y, (bottom + top) / 2)
            strip.append(
                {
                    "name": name,
                    "color": rod_color(name, index),
                    "position": NO_VALUE if position is None else f"{position:.0f}",
                }
            )
        # Fit to the full stroke so a withdrawn rod stays in frame.
        top_of_travel = z_min + stroke_bottom + 2 * stroke_height
        ctx["fit_bounds"] = volume_data.GetBounds()[:5] + (
            max(volume_data.GetBounds()[5], top_of_travel),
        )
        return strip

    def update_scene(**kwargs):
        if is_non_active_view(state, view_id, option):
            return
        src_id, array_name = state[src_key], state[array_key]
        src = registry.get(src_id) if src_id else None
        if src is None or not array_name:
            return
        time = get_time(state, view_id)
        time = src.active_state_index if time is None else int(time)
        time = max(0, min(time, len(src.states) - 1))
        array = src.get_dataset(array_name, state_idx=time)
        if array.dataset_type != VeraDtype.PIN:
            return
        thresholds = get_thresholds(state, view_id)
        if thresholds:
            array = apply_thresholds(array, thresholds)
        built = pin_volume(array, src.core)
        if built is None:
            return
        load_volume(volume_data, *built)
        state[rods_key] = place_rods(src, time)
        state[message_key] = (
            "" if has_rod_data(src) else f"{src_id} has no control rod data; showing pins only."
        )
        if not ctx["fitted"]:
            schedule_fit(ctx)
        render()

    def update_color(**kwargs):
        lo, hi = state[color_key]
        color_fn.RemoveAllPoints()
        for t, r, g, b in rgb_points(state["color_preset"]):
            color_fn.AddRGBPoint(lo + t * (hi - lo), r, g, b)
        if is_shown():
            render()

    def update_opacity(**kwargs):
        opacity_fn.RemoveAllPoints()
        for point in _opacity_points(float(state[opacity_key])):
            opacity_fn.AddPoint(*point)
        if is_shown():
            render()

    def update_background(**kwargs):
        ren.SetBackground(*bg_for_theme(state["dark_mode"]))
        if is_shown():
            render()

    def update_availability(**kwargs):
        # A shown card keeps its option: on session load a stream source is
        # pending (not yet in the registry) until its first state arrives.
        available = is_shown() or any(has_rod_data(registry.get(s)) for s in registry.src_ids())
        others = [o for o in state[options_key] if o["name"] != option["name"]]
        state[options_key] = [*others, option] if available else others
        src_id = state[src_key]
        if is_shown() and src_id not in registry and src_id not in StreamMenu.streams:
            state[view_key] = empty.option_for(view_id)

    slot_router(server, "control_rod_scene", ["thresholds"]).add(
        view_id, update_scene, [view_key, f"locked_{view_id}", src_key, array_key]
    )
    slot_router(server, "control_rod_color", ["color_preset"], on_active_state_change=False).add(
        view_id, update_color, [color_key]
    )
    slot_router(server, "control_rod_opacity", [], on_active_state_change=False).add(
        view_id, update_opacity, [opacity_key]
    )
    slot_router(server, "control_rod_theme", ["dark_mode"], on_active_state_change=False).add(
        view_id, update_background
    )
    slot_router(
        server, "control_rod_availability", ["src_tree_meta"], on_active_state_change=False
    ).add(view_id, update_availability)

    update_color()
    update_opacity()
    update_availability()  # a source given on the command line exists already

    with DivLayout(server, template_name=option["name"]) as layout:
        layout.root.style = "height: 100%; display: flex; flex-direction: row;"
        with html.Div(style="flex: 1; min-width: 0; display: flex; flex-direction: column;"):
            with html.Div(style="flex: 1; min-height: 0; position: relative;"):
                html_view = vtk.VtkRemoteView(
                    ren_win,
                    ref=option["name"],
                    interactive_ratio=2,
                    interactive_quality=40,
                    still_quality=90,
                )
                ctx["view_update"] = html_view.update
                with html.Div(
                    style="position: absolute; top: 4px; right: 4px; display: flex; gap: 2px;"
                ):
                    with vuetify.VMenu(offset_y=True, close_on_content_click=False, left=True):
                        with vuetify.Template(v_slot_activator="{ on, attrs }"):
                            _overlay_button("mdi-opacity", v_bind="attrs", v_on="on")
                        with vuetify.VCard(style="padding: 8px 16px; min-width: 220px;"):
                            vuetify.VSlider(
                                v_model=(opacity_key,),
                                label="Pin opacity",
                                min=0.02,
                                max=1,
                                step=0.01,
                                dense=True,
                                hide_details=True,
                            )
                    _overlay_button("mdi-crop-free", click=html_view.reset_camera)
                html.Div(
                    "{{ %s }}" % message_key,
                    v_show=(message_key,),
                    classes="text-caption text--secondary",
                    style="position: absolute; top: 8px; left: 12px;",
                )

            # One entry per rod: color chip, name, live position.
            with html.Div(
                style=(
                    "flex: 0 0 auto; display: flex; flex-wrap: wrap; justify-content: center;"
                    " gap: 8px 32px; padding: 12px 16px;"
                    " border-top: 1px solid rgba(128, 128, 128, 0.3);"
                ),
            ):
                with html.Div(
                    v_for=f"rod in {rods_key}",
                    key="rod.name",
                    style="display: flex; align-items: center; gap: 10px;",
                ):
                    html.Div(
                        style="width: 12px; height: 32px; border-radius: 3px;",
                        v_bind_style="{ backgroundColor: rod.color }",
                    )
                    with html.Div():
                        html.Div("{{ rod.name }}", classes="text-subtitle-1 font-weight-bold")
                        html.Div(
                            "{{ rod.position }} / %d" % ROD_MAX_POSITION,
                            classes="text-caption text--secondary",
                            style="font-variant-numeric: tabular-nums;",
                        )

        with html.Div(
            style="flex: 0 0 auto; width: 70px; padding: 4px 0; display: flex; align-self: stretch;"
        ):
            vera.VerticalColorMapEditor(
                v_model=color_key,
                color_preset=("color_preset",),
                units=(f"color_units_{view_id}",),
            )
