from trame.ui.html import DivLayout
from trame.widgets import html, vuetify

from vera_core.data.analysis.assembly_surface_slice import AssemblySurfaceSlice
from vera_core.data.dtypes import VeraDtype
from vera_core.data.model import VeraDataSource
from vera_core.data.registry import VeraDataRegistry

# from vera_core.data.renders import AssemblySurfaceView, Selection
from vera_core.widgets import vera

from ..helpers import get_safe_idxs, is_non_active_view, pick_group, set_info, slot_router
from . import MAX_VIS_GROUPS
from .save_image import register_photo_state


def option_for(view_id):
    return {
        "name": f"assembly_surface_view_{view_id}",
        "label": "Assembly Surface View",
        "multi_picker": False,
        "icon": "mdi-arrow-expand-all",
        "allowed_categories": [
            VeraDtype.COMP_ASSY_SURFACE.title,
            VeraDtype.COMP_NODAL_SURFACE.title,
        ],
    }


def initialize(server, registry: VeraDataRegistry, view_id):
    state = server.state

    option = option_for(view_id)
    state[f"grid_options_{view_id}"] = state[f"grid_options_{view_id}"] + [option]

    selected_array_key = f"selected_array_{view_id}"
    selected_src_key = f"selected_src_id_{view_id}"
    selected_group_key = f"selected_group_{view_id}"

    n_groups_key = f"n_groups_{view_id}"
    group_keys = [f"assy_surface_cells_{view_id}_{g}" for g in range(MAX_VIS_GROUPS)]
    decimals_key = f"assembly_decimals_{view_id}"
    lock_flag = f"locked_{view_id}"
    info = f"label_info_{view_id}"

    state.setdefault(n_groups_key, 0)
    state.setdefault(decimals_key, 2)
    for gk in group_keys:
        state.setdefault(gk, [])

    msg_key, msg_show_key = register_photo_state(state, view_id, name=option["name"])

    # saved_sel: Selection | None = None

    def update_assembly_surface_view():
        if is_non_active_view(state, view_id, option):
            return
        indices = get_safe_idxs(view_id, state, registry)
        if not indices:
            return
        _, _, selected_layer, selected_assembly, selected_src_id, selected_array, time, _ = indices
        vera_source: VeraDataSource = registry.get(selected_src_id)

        assembly_surface_slice = AssemblySurfaceSlice.create_assembly_surface_slice(
            vera_source=vera_source,
            selected_array=selected_array,
            assembly_id=selected_assembly,
            z=selected_layer,
            state=time,
        )
        if not assembly_surface_slice:
            return

        serialized_data = assembly_surface_slice.serialize_data_groups()
        serialized_data = pick_group(serialized_data, state[selected_group_key])
        for g, image in enumerate(serialized_data):
            if g >= MAX_VIS_GROUPS:
                break
            # (4_faces, n_nodes) for this assembly, group, layer
            state[group_keys[g]] = image

        for g in range(len(serialized_data), MAX_VIS_GROUPS):
            state[group_keys[g]] = []

        # sel = AssemblySurfaceView(vera_source).select(
        #     array,
        #     state=vera_source.active_state_index,
        #     assembly=selected_assembly,
        #     z=selected_layer,
        # )
        # sel.title = format_label(selected_src_id, selected_array)
        # nonlocal saved_sel
        # saved_sel = sel
        state[n_groups_key] = len(serialized_data)
        set_info(view_id, state, registry)

    slot_router(server, "assembly_surface_view", ["selected_assembly_ij", "selected_layer"]).add(
        view_id,
        update_assembly_surface_view,
        [
            selected_array_key,
            selected_src_key,
            selected_group_key,
            f"grid_view_{view_id}",
            lock_flag,
        ],
    )

    def on_surface_click(i, j, surface):
        """Committed click: set the selected pin and the global surface."""
        state.selected_i = i
        state.selected_j = j
        state.selected_surface = int(surface)

    with DivLayout(server, template_name=option["name"]) as layout:
        layout.root.style = "height: 100%; display: flex; flex-direction: row;"
        with html.Div(style=("flex: 1; min-width: 0;display: flex; flex-direction: column;")):
            with html.Div(
                style=(
                    "flex: 1; min-height: 0;display: flex; flex-direction: row; flex-wrap: wrap;"
                )
            ):
                for g in range(MAX_VIS_GROUPS):
                    with html.Div(
                        v_if=(f"{n_groups_key} > {g}",),
                        style=(
                            "flex: 1 1 45%; min-width: 0; min-height: 0;"
                            "display: flex; flex-direction: column; position: relative;"
                        ),
                    ):
                        html.Div(
                            f"Group {g + 1}",
                            v_if=(f"{n_groups_key} > 1",),
                            classes="text-caption text-center font-weight-medium",
                            style="flex: 0 0 auto;",
                        )
                        # Assembly surface view + its own colorbar, side by side.
                        with html.Div(
                            style=("flex: 1; min-height: 0;display: flex; flex-direction: row;")
                        ):
                            with html.Div(
                                style="flex: 1; min-width: 0; min-height: 0; position: relative;"
                            ):
                                vera.AssemblySurfaceView(
                                    value=(group_keys[g], []),
                                    selected_i=("selected_i", 7),
                                    selected_j=("selected_j", 7),
                                    selected_surface=("selected_surface", -1),
                                    color_preset=("color_preset",),
                                    color_range=(f"color_range_{view_id}_{g}", [0, 1]),
                                    click=(
                                        on_surface_click,
                                        "[$event.i, $event.j, $event.surface]",
                                    ),
                                    dark=("dark_mode",),
                                    busy=("trame__busy",),
                                    decimals=(decimals_key, 2),
                                )
                            with html.Div(
                                style=(
                                    "flex: 0 0 auto; width: 70px; padding: 4px 0;"
                                    "display: flex; align-self: stretch;"
                                )
                            ):
                                vera.VerticalColorMapEditor(
                                    v_model=f"color_range_{view_id}_{g}",
                                    color_preset=("color_preset",),
                                    units=(f"color_units_{view_id}",),
                                )
            # Footer: caption with the decimals selector alongside.
            with html.Div(
                style=(
                    "flex: 0 0 auto; display: flex; align-items: center;"
                    "justify-content: center; gap: 16px;"
                    "min-height: 44px; padding: 6px 16px;"
                )
            ):
                html.Div(
                    "Exposure {{ " + info + ".Exposure }}"
                    " · ({{ " + info + ".Assembly }})"
                    " · Axial - {{ " + info + ".Layer }}"
                    " · Surface - {{ ['W','N','E','S'][selected_surface] || '-' }}",
                    classes="text-caption",
                )
                vuetify.VSelect(
                    v_model=decimals_key,
                    items=("[0,1,2,3,4]",),
                    label="Decimals",
                    dense=True,
                    hide_details=True,
                    style="flex: 0 0 auto; max-width: 90px;",
                )
            #     take_photo(
            #         state=state,
            #         saved_sel=lambda: saved_sel,
            #         show_labels_key=True,
            #         decimals_key=decimals_key,
            #         msg_key=msg_key,
            #         msg_show_key=msg_show_key,
            #         n_groups_key=n_groups_key,
            #     )
            # notification(msg_key, msg_show_key)
