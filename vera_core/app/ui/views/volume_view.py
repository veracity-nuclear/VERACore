import asyncio
from dataclasses import dataclass

import numpy as np
import vtk.util.numpy_support as np_s
from trame.app import asynchronous
from trame.ui.html import DivLayout
from trame.widgets import html, vtk, vuetify
from vtkmodules.vtkCommonDataModel import vtkImageData, vtkPiecewiseFunction
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkRenderingCore import (
    vtkColorTransferFunction,
    vtkRenderer,
    vtkRenderWindow,
    vtkRenderWindowInteractor,
    vtkVolume,
    vtkVolumeProperty,
)
from vtkmodules.vtkRenderingVolumeOpenGL2 import vtkSmartVolumeMapper

from vera_core.data.dtypes import VeraDtype
from vera_core.data.registry import VeraDataRegistry
from vera_core.data.thresholds import apply_thresholds
from vera_core.widgets import vera

from ..color_presets import rgb_points
from ..helpers import get_thresholds, get_time, is_view_locked, slot_router

_OPACITY_POINTS = [
    (-10.0, 1.0),
    (-1e-20, 1.0),
    (-5e-21, 0.0),
    (5e-21, 0.0),
    (1e-20, 1.0),
    (10.0, 1.0),
]


_views = {}

_CROP_SUBVOLUME = 1 << 13
_CROP_INVERTED_SUBVOLUME = ((1 << 27) - 1) & ~(1 << 13)
_FIT_POLL_S = 0.1
_FIT_TIMEOUT_TICKS = 50  # ~5 s


def _camera_state(cam):
    """Serialize the parts of a vtkCamera that define orientation and zoom."""
    return {
        "position": list(cam.GetPosition()),
        "focal_point": list(cam.GetFocalPoint()),
        "view_up": list(cam.GetViewUp()),
        "view_angle": cam.GetViewAngle(),
        "parallel": bool(cam.GetParallelProjection()),
        "parallel_scale": cam.GetParallelScale(),
    }


def _apply_camera(ctx, cam_dict):
    cam = ctx["ren"].GetActiveCamera()
    cam.SetPosition(*cam_dict["position"])
    cam.SetFocalPoint(*cam_dict["focal_point"])
    cam.SetViewUp(*cam_dict["view_up"])
    cam.SetViewAngle(cam_dict.get("view_angle", 30.0))
    cam.SetParallelProjection(cam_dict.get("parallel", False))
    if cam_dict.get("parallel"):
        cam.SetParallelScale(cam_dict.get("parallel_scale", 1.0))
    ctx["ren"].ResetCameraClippingRange()


def _size_is_real(size):
    return size[0] > 10 and size[1] > 10 and tuple(size) != (300, 300)


def schedule_fit(ctx):
    """Fit the camera once the client has synced its real canvas size.

    Fits to ctx["fit_bounds"] when set (xmin, xmax, ymin, ymax, zmin, zmax),
    else to every visible prop.
    """
    if ctx is None or ctx["fit_task_running"]:
        return

    async def _fit():
        try:
            last = None
            stable = 0
            for _ in range(_FIT_TIMEOUT_TICKS):
                size = ctx["ren_win"].GetSize()
                if _size_is_real(size) and size == last:
                    stable += 1
                    if stable >= 3:
                        break
                else:
                    stable = 0
                last = size
                await asyncio.sleep(_FIT_POLL_S)
            cam = ctx["pending_camera"]
            ctx["pending_camera"] = None
            if cam is not None:
                _apply_camera(ctx, cam)
            else:
                ctx["ren"].ResetCamera(*ctx.get("fit_bounds") or ())
                ctx["ren"].ResetCameraClippingRange()
            ctx["fitted"] = True
            ctx["ren_win"].Render()
            ctx["view_update"]()
        finally:
            ctx["fit_task_running"] = False

    ctx["fit_task_running"] = True
    asynchronous.create_task(_fit())


def option_for(view_id):
    return {
        "name": f"volume_view_{view_id}",
        "label": "Volume View",
        "icon": "mdi-rotate-3d",
        "allowed_categories": [
            VeraDtype.PIN.title,
            VeraDtype.COMP_PIN.title,
            VeraDtype.CHANNEL.title,
        ],
    }


def _is_active(state, view_id):
    if is_view_locked(state, view_id):
        return False
    option = state[f"grid_view_{view_id}"]
    return bool(option) and option.get("name") == f"volume_view_{view_id}"


def _build_view(server, view_id, state):
    """Construct one slot's VTK pipeline and template at startup."""
    ren = vtkRenderer()
    ren.SetBackground(0.1176, 0.1176, 0.1176)
    ren_win = vtkRenderWindow()
    ren_win.AddRenderer(ren)
    ren_win.OffScreenRenderingOn()

    iren = vtkRenderWindowInteractor()
    iren.SetInteractorStyle(vtkInteractorStyleTrackballCamera())
    iren.SetRenderWindow(ren_win)

    opacity_fn = vtkPiecewiseFunction()
    for point in _OPACITY_POINTS:
        opacity_fn.AddPoint(*point)

    color_fn = vtkColorTransferFunction()
    for t, r, g, b in rgb_points(state["color_preset"]):
        color_fn.AddRGBPoint(t, r, g, b)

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
        "iren": iren,
        "color_fn": color_fn,
        "volume_data": volume_data,
        "mapper": mapper,
        "has_data": False,
        "fitted": False,
        "fit_task_running": False,
        "pending_camera": None,
        # (preset, lo, hi) last written to color_fn.
        "applied_color": None,
        "view_update": lambda: None,
        "reset_camera": lambda: None,
    }
    _views[view_id] = ctx
    with DivLayout(server, template_name=f"volume_view_{view_id}") as layout:
        layout.root.style = "height: 100%; display: flex; flex-direction: row;"
        with html.Div(style=("flex: 1; min-width: 0;display: flex; flex-direction: column;")):
            with html.Div(style="flex: 1; min-height: 0; position: relative;"):
                html_view = vtk.VtkRemoteView(
                    ren_win,
                    ref=f"volume_view_{view_id}",
                    interactive_ratio=2,
                    interactive_quality=40,
                    still_quality=90,
                )
                with html.Div(
                    style=("position: absolute; top: 4px; right: 4px;display: flex; gap: 2px;")
                ):
                    with vuetify.VMenu(offset_y=True, close_on_content_click=False):
                        with vuetify.Template(v_slot_activator="{ on, attrs }"):
                            with vuetify.VBtn(icon=True, small=True, v_bind="attrs", v_on="on"):
                                vuetify.VIcon("mdi-box-cutter", small=True)
                        with vuetify.VCard(style="padding: 8px 12px; min-width: 240px;"):
                            vuetify.VSwitch(
                                v_model=f"crop_enabled_{view_id}",
                                label="Crop",
                                dense=True,
                                hide_details=True,
                            )
                            with vuetify.VBtnToggle(
                                v_model=f"crop_mode_{view_id}",
                                mandatory=True,
                                dense=True,
                                disabled=(f"!crop_enabled_{view_id}",),
                                style="margin: 8px 0;",
                            ):
                                with vuetify.VBtn(value="keep", small=True):
                                    html.Span("Keep inside")
                                with vuetify.VBtn(value="remove", small=True):
                                    html.Span("Remove")
                            vuetify.VRangeSlider(
                                v_model=f"crop_x_{view_id}",
                                min=0,
                                max=1,
                                step=0.01,
                                label="X",
                                dense=True,
                                hide_details=True,
                                disabled=(f"!crop_enabled_{view_id}",),
                            )
                            vuetify.VRangeSlider(
                                v_model=f"crop_y_{view_id}",
                                min=0,
                                max=1,
                                step=0.01,
                                label="Y",
                                dense=True,
                                hide_details=True,
                                disabled=(f"!crop_enabled_{view_id}",),
                            )
                            vuetify.VRangeSlider(
                                v_model=f"crop_z_{view_id}",
                                min=0,
                                max=1,
                                step=0.01,
                                label="Z",
                                dense=True,
                                hide_details=True,
                                disabled=(f"!crop_enabled_{view_id}",),
                            )
                    with vuetify.VBtn(icon=True, small=True, click=html_view.reset_camera):
                        vuetify.VIcon("mdi-crop-free", small=True)
            ctx["view_update"] = html_view.update
            ctx["reset_camera"] = html_view.reset_camera

        with html.Div(
            style=(
                "flex: 0 0 auto; width: 70px; padding: 4px 0;display: flex; align-self: stretch;"
            )
        ):
            vera.VerticalColorMapEditor(
                v_model=f"color_range_{view_id}_0",
                color_preset=("color_preset",),
                units=(f"color_units_{view_id}",),
            )

    return ctx


def _apply_crop(ctx, state, view_id):
    """Configure the mapper's cropping box from normalized slider state."""
    mapper = ctx["mapper"]
    if not state[f"crop_enabled_{view_id}"]:
        mapper.CroppingOff()
        return

    xmin, xmax, ymin, ymax, zmin, zmax = ctx["volume_data"].GetBounds()
    fx = [float(v) for v in state[f"crop_x_{view_id}"]]
    fy = [float(v) for v in state[f"crop_y_{view_id}"]]
    fz = [float(v) for v in state[f"crop_z_{view_id}"]]

    def span(lo, hi, frac):
        return lo + frac * (hi - lo)

    mapper.SetCroppingRegionPlanes(
        span(xmin, xmax, fx[0]),
        span(xmin, xmax, fx[1]),
        span(ymin, ymax, fy[0]),
        span(ymin, ymax, fy[1]),
        span(zmin, zmax, fz[0]),
        span(zmin, zmax, fz[1]),
    )
    if state[f"crop_mode_{view_id}"] == "remove":
        mapper.SetCroppingRegionFlags(_CROP_INVERTED_SUBVOLUME)
    else:
        mapper.SetCroppingRegionFlags(_CROP_SUBVOLUME)
    mapper.CroppingOn()


def _update_crop(server, view_id):
    state = server.state
    ctx = _views.get(view_id)
    if ctx is None or not ctx["has_data"] or not _is_active(state, view_id):
        return
    _apply_crop(ctx, state, view_id)
    ctx["ren_win"].Render()
    ctx["view_update"]()


# Hex cores arrive in doubled coordinates: each assembly sits on the map cell at
# its center, with empty cells between neighbors. Shaped assemblies are drawn
# as prisms around those centers, matching the core view.
SHAPED = ("hexagon", "cylinder")
# Lateral voxels per map cell for shaped assemblies. Memory grows with its square.
SHAPE_SUBDIVISIONS = 8
# The circle inscribed in the hexagon, as a fraction of the hexagon's half-width.
INSCRIBED = np.sqrt(3) / 2


def _lattice_pitch(filled: np.ndarray) -> tuple[int, int]:
    """(row, column) pitch in cells: the smallest gap between assemblies in one
    column, and between used columns."""
    row_gaps = [np.diff(np.flatnonzero(col)) for col in filled.T]
    py = min((int(g.min()) for g in row_gaps if g.size), default=2)
    used = np.flatnonzero(filled.any(axis=0))
    px = int(np.diff(used).min()) if used.size > 1 else 1
    return py, px


@dataclass(frozen=True)
class VolumeGrid:
    """Where map cells land in pin_volume's voxels.

    per_cell: voxels per map cell, (rows, cols); the pin lattice when square.
    pad: map cells added before row 0 and column 0 so edge shapes fit.
    shape: "hexagon" or "cylinder", or None for the square layout.
    half: (half-height b in rows, half-width a in columns) of a shaped slot.
        Flat-top hexagons of this size touch their neighbors; a cylinder is
        the ellipse inscribed in the hexagon.
    """

    per_cell: tuple[int, int]
    pad: tuple[float, float] = (0.0, 0.0)
    shape: str | None = None
    half: tuple[float, float] = (0.5, 0.5)

    def voxel(self, row: float, col: float) -> tuple[float, float]:
        """Voxel index of the center of map cell (row, col)."""
        return tuple(
            (cell + 0.5 + pad) * n - 0.5
            for cell, pad, n in zip((row, col), self.pad, self.per_cell, strict=True)
        )


def _filled(reduced_core_map) -> np.ndarray:
    return np.nan_to_num(reduced_core_map) > 0


def volume_grid(array, core) -> VolumeGrid:
    """The voxel layout pin_volume uses for this dataset."""
    shape = core.get_assembly_shape(dataset=array)
    # Shapes apply to one value per assembly; pin lattices keep the square layout.
    if shape not in SHAPED or array.shape[:2] != (1, 1):
        return VolumeGrid(per_cell=tuple(array.shape[:2]))
    py, px = _lattice_pitch(_filled(core.get_map(array)))
    b, a = py / 2, 2 / 3 * px
    return VolumeGrid(
        per_cell=(SHAPE_SUBDIVISIONS, SHAPE_SUBDIVISIONS),
        pad=(max(0.0, b - 0.5), max(0.0, a - 0.5)),
        shape=shape,
        half=(b, a),
    )


def _shape_owners(filled: np.ndarray, grid: VolumeGrid) -> np.ndarray:
    """Flat map index of the assembly owning each lateral voxel, -1 outside all."""
    k = grid.per_cell[0]
    b, a = grid.half
    pad_y, pad_x = grid.pad
    n_rows, n_cols = filled.shape
    ys = (np.arange(int(np.ceil((n_rows + 2 * pad_y) * k))) + 0.5) / k - pad_y
    xs = (np.arange(int(np.ceil((n_cols + 2 * pad_x) * k))) + 0.5) / k - pad_x
    owners = np.full((len(ys), len(xs)), -1)
    for j, i in np.argwhere(filled):
        v = np.abs(ys - (j + 0.5)) / b
        u = np.abs(xs - (i + 0.5)) / a
        rows = np.flatnonzero(v <= 1)
        cols = np.flatnonzero(u <= 1)
        v, u = v[rows, None], u[None, cols]
        if grid.shape == "cylinder":
            inside = (u / INSCRIBED) ** 2 + v**2 <= 1
        else:
            inside = u + v / 2 <= 1
        block = owners[np.ix_(rows, cols)]
        block[inside] = j * n_cols + i
        owners[np.ix_(rows, cols)] = block
    return owners


def _shaped_layout(array, reduced_core_map, grid: VolumeGrid) -> np.ndarray:
    """(rows, cols, axial) voxels with each assembly's column cut to shape."""
    filled = _filled(reduced_core_map)
    columns = np.zeros((filled.size, array.shape[2]), dtype=np.float32)
    ids = reduced_core_map[filled].astype(int) - 1
    columns[np.flatnonzero(filled)] = np.asarray(array)[0, 0][:, ids].T
    owners = _shape_owners(filled, grid)
    return np.where(owners[..., None] >= 0, columns[owners], 0).astype(np.float32)


def pin_volume(array, core):
    axial_mesh = core.get_axial_mesh(dataset=array)
    if axial_mesh is None:
        return None
    reduced_core_map = core.get_map(array)
    grid = volume_grid(array, core)
    if grid.shape is not None:
        volume_array = _shaped_layout(array, reduced_core_map, grid)
        subdivisions = SHAPE_SUBDIVISIONS
    else:
        volume_array = _square_layout(array, reduced_core_map)
        subdivisions = 1

    volume_array = np.repeat(volume_array, core.get_axial_mesh_pixels(dataset=array), axis=2)
    for axis in range(3):
        if volume_array.shape[axis] < 2:
            volume_array = np.repeat(volume_array, 2, axis=axis)
    cm_per_axial_pixel = float(np.diff(axial_mesh).sum() / volume_array.shape[2])
    row_pitch = core.pin_pitch / core.aspect_ratio / subdivisions
    col_pitch = core.pin_pitch / subdivisions
    return volume_array, (row_pitch, col_pitch, cm_per_axial_pixel)


def _square_layout(array, reduced_core_map) -> np.ndarray:
    """(rows, cols, axial) voxels with each assembly's pin lattice in its cell."""
    assembly_shape = array.shape[:2]
    expanded_core_shape = (
        reduced_core_map.shape[0] * assembly_shape[0],
        reduced_core_map.shape[1] * assembly_shape[1],
    )
    volume_array = np.zeros((*expanded_core_shape, array.shape[2]), dtype=np.float32)

    for assembly_id in range(array.shape[3]):
        rows, cols = np.where(reduced_core_map == assembly_id + 1)
        if len(rows) == 0:
            continue
        if len(rows) > 1:
            raise ValueError(
                f"Assembly {assembly_id + 1} appears multiple times in "
                f"reduced_core_map; expected one match, found {len(rows)}."
            )
        core_row, core_col = int(rows[0]), int(cols[0])
        row_slice = slice(core_row * assembly_shape[0], (core_row + 1) * assembly_shape[0])
        col_slice = slice(core_col * assembly_shape[1], (core_col + 1) * assembly_shape[1])
        volume_array[row_slice, col_slice] = array[:, :, :, assembly_id]
    return volume_array


def load_volume(volume_data: vtkImageData, volume_array, spacing):
    """Replace the image's scalars with volume_array at the given spacing."""
    scalars = volume_array.transpose(2, 1, 0).ravel()  # single contiguous copy
    vtk_array = np_s.numpy_to_vtk(scalars, deep=True)
    volume_data.SetDimensions(*volume_array.shape)
    volume_data.SetSpacing(*spacing)
    pd = volume_data.GetPointData()
    while pd.GetNumberOfArrays() > 0:
        pd.RemoveArray(0)
    pd.SetScalars(vtk_array)
    volume_data.Modified()


def _update_volume(server, registry: VeraDataRegistry, view_id):
    state = server.state
    ctx = _views.get(view_id)
    if ctx is None or not _is_active(state, view_id):
        return
    src_id = state[f"selected_src_id_{view_id}"]
    array_name = state[f"selected_array_{view_id}"]
    vera_out_file = registry.get(src_id)
    if vera_out_file is None or not array_name:
        return
    array = vera_out_file.get_dataset(array_name, state_idx=get_time(state, view_id))
    if array.dataset_type.title not in option_for(0)["allowed_categories"]:
        return

    thresholds_to_apply = get_thresholds(state, view_id)
    if thresholds_to_apply:
        array = apply_thresholds(array, thresholds_to_apply)

    built = pin_volume(array, vera_out_file.core)
    if built is None:
        return
    load_volume(ctx["volume_data"], *built)
    ctx["has_data"] = True

    if ctx["pending_camera"] is not None or not ctx["fitted"]:
        schedule_fit(ctx)

    _apply_crop(ctx, state, view_id)
    # The state's range is already set, so this one render is final.
    _apply_color(ctx, state, view_id)
    ctx["view_update"]()


def _apply_color(ctx, state, view_id) -> bool:
    """Write the card's color range into color_fn. False when already applied."""
    lo, hi = state[f"color_range_{view_id}_0"]
    applied = (state.color_preset, float(lo), float(hi))
    if applied == ctx["applied_color"]:
        return False
    color_fn = ctx["color_fn"]
    color_fn.RemoveAllPoints()
    for t, r, g, b in rgb_points(state.color_preset):
        color_fn.AddRGBPoint(lo + t * (hi - lo), r, g, b)
    ctx["applied_color"] = applied
    return True


def _update_color(server, view_id):
    state = server.state
    ctx = _views.get(view_id)
    if ctx is None or not ctx["has_data"] or not _is_active(state, view_id):
        return
    if not _apply_color(ctx, state, view_id):
        return
    ctx["ren_win"].Render()
    ctx["view_update"]()


DARK_BG = (30 / 255, 30 / 255, 30 / 255)
LIGHT_BG = (1.0, 1.0, 1.0)


def bg_for_theme(is_dark):
    return DARK_BG if is_dark else LIGHT_BG


def _update_background(server, view_id):
    state = server.state
    ctx = _views.get(view_id)
    if ctx is None:
        return
    ctx["ren"].SetBackground(*bg_for_theme(state["dark_mode"]))
    if ctx["has_data"] and _is_active(state, view_id):
        ctx["ren_win"].Render()
        ctx["view_update"]()


def initialize(server, registry: VeraDataRegistry, view_id):
    state, ctrl = server.state, server.controller

    option = option_for(view_id)
    state[f"grid_options_{view_id}"] = state[f"grid_options_{view_id}"] + [option]
    state[f"crop_enabled_{view_id}"] = False
    state[f"crop_mode_{view_id}"] = "keep"
    state[f"crop_x_{view_id}"] = [0.0, 1.0]
    state[f"crop_y_{view_id}"] = [0.0, 1.0]
    state[f"crop_z_{view_id}"] = [0.0, 1.0]
    state[f"camera_{view_id}"] = None

    _build_view(server, view_id, state)

    @ctrl.add(f"reset_volume_{view_id}_camera")
    def _reset(*args, **kwargs):
        ctx = _views.get(view_id)
        if ctx is None:
            return
        ctx["ren"].ResetCameraClippingRange()
        ctx["ren"].ResetCamera()
        ctx["reset_camera"]()
        ctx["view_update"]()

    @ctrl.add("snapshot_volume_cameras")
    def _snapshot_camera(**kwargs):
        """Write this slot's live camera into state."""
        ctx = _views.get(view_id)
        if ctx is None:
            return
        if _is_active(state, view_id):
            state[f"camera_{view_id}"] = _camera_state(ctx["ren"].GetActiveCamera())
        else:
            state[f"camera_{view_id}"] = None

    def _on_camera_changed():
        ctx = _views.get(view_id)
        if ctx is None:
            return
        cam = state[f"camera_{view_id}"]
        if not cam:
            return
        if ctx["has_data"] and _is_active(state, view_id) and ctx["fitted"]:
            _apply_camera(ctx, cam)
            ctx["ren_win"].Render()
            ctx["view_update"]()
        else:
            ctx["pending_camera"] = cam
            if ctx["has_data"]:
                schedule_fit(ctx)

    def _on_volume_inputs_changed():
        if _is_active(state, view_id):
            _update_volume(server, registry, view_id)

    # _update_color, _update_background and _update_crop check _is_active themselves.
    slot_router(server, "volume_view", ["thresholds"]).add(
        view_id,
        _on_volume_inputs_changed,
        [
            f"grid_view_{view_id}",
            f"locked_{view_id}",
            f"selected_array_{view_id}",
            f"selected_src_id_{view_id}",
        ],
    )
    slot_router(
        server, "volume_view_color", ["color_preset"], on_active_state_change=False, draws=True
    ).add(view_id, lambda: _update_color(server, view_id), [f"color_range_{view_id}_0"])
    slot_router(server, "volume_view_theme", ["dark_mode"], on_active_state_change=False).add(
        view_id, lambda: _update_background(server, view_id)
    )
    slot_router(server, "volume_view_crop", [], on_active_state_change=False).add(
        view_id,
        lambda: _update_crop(server, view_id),
        [
            f"crop_enabled_{view_id}",
            f"crop_mode_{view_id}",
            f"crop_x_{view_id}",
            f"crop_y_{view_id}",
            f"crop_z_{view_id}",
        ],
    )
    slot_router(server, "volume_view_camera", [], on_active_state_change=False).add(
        view_id, _on_camera_changed, [f"camera_{view_id}"]
    )
