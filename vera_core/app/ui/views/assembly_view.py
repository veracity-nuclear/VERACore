from trame.ui.html import DivLayout
from trame.widgets import html, vuetify

from vera_core.data.analysis.assembly_slice import AssemblySlice
from vera_core.data.model import VeraDataSource
from vera_core.data.registry import VeraDataRegistry

# from vera_core.data.renders import AssemblyView, Selection
from vera_core.widgets import vera

from ..helpers import (
    get_safe_idxs,
    get_thresholds,
    is_non_active_view,
    pick_group,
    set_info,
    slot_router,
)
from . import MAX_VIS_GROUPS
from .save_image import register_photo_state


def option_for(view_id):
    return {
        "name": f"assembly_view_{view_id}",
        "label": "Assembly View",
        "multi_picker": False,
        "icon": "mdi-dots-grid",
        "allowed_categories": [dtype.title for dtype in AssemblySlice.ALLOWED_DTYPES],
    }


def initialize(server, registry: VeraDataRegistry, view_id):
    state = server.state

    option = option_for(view_id)
    state[f"grid_options_{view_id}"] = state[f"grid_options_{view_id}"] + [option]

    selected_array_key = f"selected_array_{view_id}"
    selected_src_key = f"selected_src_id_{view_id}"
    selected_group_key = f"selected_group_{view_id}"

    n_groups_key = f"n_groups_{view_id}"
    state.setdefault(n_groups_key, 0)
    assembly_keys = [f"assembly_array_{view_id}_{g}" for g in range(MAX_VIS_GROUPS)]
    for ak in assembly_keys:
        state.setdefault(ak, [])
    info = f"label_info_{view_id}"
    decimals_key = f"assembly_decimals_{view_id}"
    state.setdefault(decimals_key, 2)
    assembly_shape_key = f"assembly_view_shape_{view_id}"
    state.setdefault(assembly_shape_key, "rectangular")

    msg_key, msg_show_key = register_photo_state(state, view_id, option["name"])

    # saved_sel: Selection | None = None

    def update_assembly_view():
        if is_non_active_view(state, view_id, option):
            return
        indices = get_safe_idxs(view_id, state, registry)
        if not indices:
            return
        _, _, selected_layer, selected_assembly, selected_src_id, selected_array, time, _ = indices
        vera_source: VeraDataSource = registry.get(selected_src_id)

        assembly_slice = AssemblySlice.create_assembly_slice(
            vera_source=vera_source,
            selected_array=selected_array,
            z=selected_layer,
            assembly_id=selected_assembly,
            state=time,
            thresholds_to_apply=get_thresholds(state, view_id),
        )
        if not assembly_slice:
            return
        # sel = AssemblyView(vera_source).select(
        #     array,
        #     state=vera_source.active_state_index,
        #     assembly=selected_assembly,
        #     z=selected_layer,
        #     thresholds=thresholds_to_apply,
        # )
        # sel.title = format_label(selected_src_id, selected_array)
        # nonlocal saved_sel
        # saved_sel = sel

        images = pick_group(assembly_slice.serialize_data_groups(), state[selected_group_key])
        num_groups = min(len(images), MAX_VIS_GROUPS)
        for idx in range(MAX_VIS_GROUPS):
            state[assembly_keys[idx]] = images[idx] if idx < num_groups else []
        state[n_groups_key] = num_groups
        dtype = vera_source.get_dataset_dtype(selected_array, state_idx=time)
        state[assembly_shape_key] = vera_source.core.get_assembly_shape(dataset_type=dtype)
        set_info(view_id, state, registry)

    slot_router(
        server,
        "assembly_view",
        ["assembly_view_size", "selected_assembly_ij", "selected_layer", "thresholds"],
    ).add(
        view_id,
        update_assembly_view,
        [
            selected_array_key,
            selected_src_key,
            selected_group_key,
            f"grid_view_{view_id}",
            f"locked_{view_id}",
        ],
    )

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
                        # Assembly view + its own colorbar, side by side.
                        with html.Div(
                            style=("flex: 1; min-height: 0;display: flex; flex-direction: row;")
                        ):
                            with html.Div(
                                style="flex: 1; min-width: 0; min-height: 0; position: relative;"
                            ):
                                vera.AssemblyView(
                                    value=(assembly_keys[g], []),
                                    selected_i=("selected_i", 7),
                                    selected_j=("selected_j", 7),
                                    color_preset=("color_preset",),
                                    color_range=(f"color_range_{view_id}_{g}", [0, 1]),
                                    click="setAll({ selected_i: $event.i, selected_j: $event.j})",
                                    dark=("dark_mode",),
                                    busy=("trame__busy",),
                                    decimals=(decimals_key, 2),
                                    assembly_shape=(assembly_shape_key, "rectangular"),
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
            with html.Div(
                style=(
                    "flex: 0 0 auto; position: relative;"
                    "display: flex; align-items: center; justify-content: center;"
                    "min-height: 44px; padding: 6px 16px;"
                )
            ):
                html.Div(
                    "Exposure {{ " + info + ".Exposure }}"
                    " · ({{ " + info + ".Assembly }})"
                    " · Axial - {{ " + info + ".Layer }}",
                    classes="text-caption text-center text-truncate",
                    style="max-width: calc(100% - 120px);",
                )
                with html.Div(
                    style="position: absolute; right: 16px; top: 50%; transform: translateY(-50%);",
                ):
                    vuetify.VSelect(
                        v_model=decimals_key,
                        items=("[0,1,2,3,4]",),
                        label="Decimals",
                        dense=True,
                        hide_details=True,
                        style="max-width: 72px;",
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
