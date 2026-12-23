from trame.ui.vuetify import SinglePageLayout
from trame.widgets import client, grid, html, vuetify
from trame_server.core import Controller, Server, State

from vera_core.data.registry import VeraDataRegistry

from . import assets
from .color_presets import PRESETS, css_gradient
from .features import (
    DatasetPicker,
    DeriveMenu,
    DiffMenu,
    FileMenu,
    LocateMenu,
    SaveSession,
    StreamMenu,
    ThresholdMenu,
    VersionChecker,
)

MAX_TICKS = 60
# Frozen mode (session global "frozen": true) presents a fixed template: controls
# that change what is loaded or shown are hidden. Not access control.
EDITABLE = "!frozen"
GRID_MARGIN = 10
GRID_ROW_HEIGHT = 30
FROZEN_GRID_MARGIN = 4  # px between cards when frozen
# Card height is rows * row_height + (rows - 1) * margin, so keep
# row_height + margin constant: frozen cards keep their size and the
# narrower gaps go to the views.
FROZEN_ROW_HEIGHT = GRID_ROW_HEIGHT + GRID_MARGIN - FROZEN_GRID_MARGIN
# Dataset name over the top-left of a frozen card's view; clicks pass through.
FROZEN_LABEL_STYLE = "; ".join(
    [
        "position: absolute",
        "top: 2px",
        "left: 6px",
        "max-width: calc(100% - 12px)",
        "z-index: 2",
        "opacity: 0.6",
        "pointer-events: none",
        "line-height: 1.2",
    ]
)

PAGE_CARDS = "page_cards"
SHOW_PAGE_STRIP = "has_data && (!frozen || pages.length > 1)"
PAGE_STRIP_PX = 28
PAGE_STRIP_STYLE = "; ".join(
    [
        "position: sticky",
        "top: 0",
        "z-index: 3",
        "display: flex",
        "align-items: center",
        f"height: {PAGE_STRIP_PX}px",
        "padding: 0 4px",
    ]
)

GRID_CSS = ".grid-settling .vue-grid-item { transition: none !important; }"

FOOTER_LABEL = """
(function (received) {
    var names = Object.keys(received);
    if (names.length === 0) return 'State ' + selected_time + ' / ' + max_time;
    if (names.length === 1) return received[names[0]] + ' states received';
    return names.map(function (name) { return name + ': ' + received[name]; }).join(' · ');
})(stream_states_received)
"""
AUTO_SCROLL = "{ autoScroll: { enabled: true, container: '.v-main', margin: 80, speed: 600 } }"


def build_color_map_menu():
    with vuetify.VMenu(offset_y=True):
        with vuetify.Template(v_slot_activator="{ on, attrs }"):
            with vuetify.VBtn(icon=True, v_bind="attrs", v_on="on", disabled=("!has_data",)):
                vuetify.VIcon("mdi-palette")
        with vuetify.VList(dense=True):
            for name, _points in PRESETS:
                with vuetify.VListItem(click=f"color_preset = {name!r}"):
                    with vuetify.VListItemTitle(classes="d-flex align-center"):
                        html.Div(
                            style=(
                                "width: 44px; height: 14px; border-radius: 2px;"
                                f" background: {css_gradient(name)};"
                            )
                        )
                        html.Span(name, classes="ml-3")
                        vuetify.VIcon(
                            "mdi-check",
                            small=True,
                            v_if=(f"color_preset === {name!r}",),
                            classes="ml-auto",
                        )


def build_color_scope_toggle():
    """Switch every color bar between the displayed state and all states."""
    with vuetify.VBtn(
        small=True,
        text=True,
        disabled=("!has_data",),
        click="color_all_states = !color_all_states",
        title="Color range scope",
    ):
        vuetify.VIcon(
            v_text="color_all_states ? 'mdi-layers-triple' : 'mdi-layers-outline'",
            small=True,
            left=True,
        )
        html.Span("{{ color_all_states ? 'Color: all states' : 'Color: this state' }}")


def build_toolbar(tb, ctrl: Controller, registry):
    tb.clear()
    tb.height = 36
    html.Img(src=assets.LOGO, height=25, click=ctrl.open_version_dialog, style="cursor: pointer;")
    VersionChecker.build_version_notice(ctrl)
    build_color_map_menu()
    build_color_scope_toggle()

    vuetify.VSpacer()
    with html.Div(style="width: 25px", classes="mr-2"):
        vuetify.VProgressCircular(
            indeterminate=True,
            v_show=("trame__busy",),
            style="background-color: lightgray; border-radius: 50%",
            background_opacity=1,
            bg_color="#01549b",
            color="#04a94d",
            size=16,
            width=3,
        )

    vuetify.VSpacer()

    vuetify.VSwitch(
        v_model=("dark_mode",),
        change="$vuetify.theme.dark = $event",
        hide_details=True,
        dense=True,
        inset=True,
        prepend_icon="mdi-white-balance-sunny",
        append_icon="mdi-moon-waning-crescent",
        classes="mt-0",
    )

    # Buttons that change what is loaded; hidden when frozen.
    with html.Div(v_if=(EDITABLE,), classes="d-flex align-center"):
        with vuetify.VBtn(icon=True, click=ctrl.open_file_dialog):
            vuetify.VIcon("mdi-folder-open")

        with vuetify.VBtn(icon=True, click="show_session_dialog = true", disabled=("!has_data",)):
            vuetify.VIcon("mdi-content-save")

        with vuetify.VBtn(icon=True, click=ctrl.open_stream_dialog):
            vuetify.VIcon("mdi-access-point")

        with vuetify.VBtn(icon=True, click="show_derived_dialog = true", disabled=("!has_data",)):
            vuetify.VIcon("mdi-calculator-variant")

        # with vuetify.VBtn(icon=True, click="show_locate_dialog = true", disabled=("!has_data",)):   # add
        #     vuetify.VIcon("mdi-crosshairs-gps")

        with vuetify.VBtn(icon=True, click="show_threshold_dialog = true", disabled=("!has_data",)):
            vuetify.VIcon("mdi-table-filter")

        with vuetify.VBtn(icon=True, click="show_diff_dialog = true", disabled=("!has_data",)):
            vuetify.VIcon("mdi-delta")

        with vuetify.VBtn(icon=True, click=ctrl.grid_add_view, disabled=("!has_data",)):
            vuetify.VIcon("mdi-plus")


def build_page_strip(ctrl: Controller):
    """Tabs above the grid. Double-click renames a tab; x deletes the shown page."""
    with html.Div(
        v_if=(SHOW_PAGE_STRIP,),
        style=PAGE_STRIP_STYLE,
        v_bind_style=(
            "dark_mode ? { backgroundColor: '#121212' } : { backgroundColor: '#f5f5f5' }",
        ),
    ):
        with vuetify.VTabs(
            v_model=("current_page",),
            height=PAGE_STRIP_PX,
            show_arrows=True,
            background_color="transparent",
            slider_size=2,
            # Only as wide as its tabs (Vuetify's default is 100%), so the add
            # button sits right after the last tab; min-width 0 lets it shrink
            # to scroll arrows when the tabs overflow.
            style="flex: 0 1 auto; min-width: 0; width: auto;",
        ):
            with vuetify.VTab(
                v_for="(name, index) in pages",
                key="index",
                classes="text-none px-3",
                style="min-width: 0;",
            ):
                vuetify.VTextField(
                    v_if=("!frozen && page_edit_index === index",),
                    value=("name",),
                    autofocus=True,
                    dense=True,
                    hide_details=True,
                    single_line=True,
                    classes="ma-0 pa-0 text-body-2",
                    style="width: 120px;",
                    # Vuetify fires change on Enter and on blur.
                    change=(ctrl.rename_page, "[index, $event]"),
                )
                html.Span(
                    "{{ name }}",
                    v_else=True,
                    dblclick="if (!frozen) { page_edit_index = index }",
                    classes="text-body-2",
                    title=("frozen ? name : 'Double-click to rename'",),
                )
                with vuetify.VBtn(
                    v_if=("!frozen && index === current_page && pages.length > 1",),
                    icon=True,
                    x_small=True,
                    classes="ml-1",
                    title="Delete page (its cards move to the neighboring page)",
                    click=(ctrl.delete_page, "[index]"),
                ):
                    vuetify.VIcon("mdi-close", x_small=True)
        with vuetify.VBtn(
            v_if=(EDITABLE,),
            icon=True,
            small=True,
            title="Add page",
            click=ctrl.add_page,
        ):
            vuetify.VIcon("mdi-plus", small=True)


def build_grid_card(ctrl: Controller):
    with grid.GridItem(
        v_for=f"item in {PAGE_CARDS}",
        key="item.i",
        v_bind="item",
        style="touch-action: none;",
        is_draggable=(EDITABLE,),
        is_resizable=(EDITABLE,),
        drag_ignore_from=".drag_ignore",
        resize_option=(AUTO_SCROLL,),
        drag_option=(AUTO_SCROLL,),
    ):
        with vuetify.VCard(
            style="height: 100%; display: flex; flex-direction: column;",
            key=("`card_${item.i}_${get(`grid_view_${item.i}`).name}`",),
        ):
            # Frozen cards have no title bar; the dataset name overlays the view.
            with vuetify.VCardTitle(v_if=(EDITABLE,), classes="py-1 px-1", style="flex: 0 0 auto;"):
                # When frozen the menu stays shut, so the view's icon and label
                # still show but the view type cannot change.
                with vuetify.VMenu(offset_y=True, disabled=("frozen",)):
                    with vuetify.Template(v_slot_activator="{ on, attrs }"):
                        with vuetify.VBtn(icon=True, small=True, v_bind="attrs", v_on="on"):
                            vuetify.VIcon(v_text="get(`grid_view_${item.i}`).icon")
                        html.Div(
                            "{{ get(`grid_view_${item.i}`).label }}",
                            classes="ml-1 text-subtitle-2",
                        )
                    with vuetify.VList(dense=True):
                        with vuetify.VListItem(
                            v_for="(option, index) in get(`grid_options_${item.i}`)",
                            key="index",
                            click="""
                                set(`grid_view_${item.i}`, option);
                            """,
                        ):
                            with vuetify.VListItemIcon():
                                vuetify.VIcon(v_text="option.icon")
                            vuetify.VListItemTitle("{{ option.label }}")

                vuetify.VSpacer()

                with vuetify.Template(
                    v_if=(
                        "!frozen && get(`grid_view_${item.i}`).picker !== false && !get(`grid_view_${item.i}`).multi_picker",
                    )
                ):
                    DatasetPicker.build_dataset_picker(
                        ctrl,
                        "selected_label_${item.i}",
                        "select_dataset",
                        "[item.i, src, entry.value]",
                        "get(`grid_view_${item.i}`).allowed_categories",
                        group_arg="selected_group_${item.i}",
                    )
                with vuetify.Template(
                    v_if=(
                        "!frozen && get(`grid_view_${item.i}`).picker !== false && get(`grid_view_${item.i}`).multi_picker",
                    )
                ):
                    DatasetPicker.build_dataset_multi_picker(
                        ctrl,
                        "multi_label_${item.i}",
                        "multi_selected_${item.i}",
                        "toggle_multi_array",
                        "[item.i, src, entry.value]",
                        "get(`grid_view_${item.i}`).allowed_categories",
                    )

                vuetify.VSpacer()

                with vuetify.VBtn(
                    v_if=(EDITABLE,),
                    icon=True,
                    x_small=True,
                    click=(ctrl.toggle_lock, "[item.i]"),
                ):
                    vuetify.VIcon(
                        v_text="""
                        (
                            get(`locked_${item.i}`) === true ||
                            (
                                typeof get(`locked_${item.i}`) === 'object' &&
                                Object.keys(get(`locked_${item.i}`) || {}).length > 0
                            )
                        )
                        ? 'mdi-lock'
                        : 'mdi-lock-open-variant'
                        """,
                        small=True,
                    )

                vuetify.VSpacer()

                with vuetify.VBtn(
                    v_if=(EDITABLE,),
                    icon=True,
                    x_small=True,
                    click=(ctrl.grid_remove_view, "[item.i]"),
                ):
                    vuetify.VIcon("mdi-delete-forever-outline", small=True)

            vuetify.VDivider(v_if=(EDITABLE,))

            style = "; ".join(
                [
                    "position: relative",
                    "flex: 1 1 0",
                    "min-height: 0",
                    "overflow : auto",
                ]
            )
            with vuetify.VCardText(style=style, classes="drag_ignore"):
                client.ServerTemplate(name=("get(`grid_view_${item.i}`).name",))
                # Frozen: "<view type> · <dataset>" over the view's top-left.
                with html.Div(
                    v_if=("frozen",),
                    classes="text-caption text-truncate",
                    style=FROZEN_LABEL_STYLE,
                ):
                    html.Span(
                        "{{ get(`grid_view_${item.i}`).label }}",
                        classes="font-weight-medium",
                    )
                    html.Span(
                        " · {{ get(`grid_view_${item.i}`).multi_picker"
                        " ? get(`multi_label_${item.i}`) : get(`selected_label_${item.i}`) }}",
                        v_if=("get(`grid_view_${item.i}`).picker !== false",),
                    )


def build_content(layout, state: State, ctrl: Controller, registry: VeraDataRegistry):
    layout.content.style = (
        "overflow-y: auto; height: calc(100vh - 71px); margin: 36px 72px 35px 0px; padding: 0;"
    )
    DeriveMenu.build_derived_dialog(state, ctrl, registry)
    DiffMenu.build_diff_dialog(state, ctrl, registry)
    ThresholdMenu.build_threshold_dialog(ctrl)
    FileMenu.build_file_menu_dialog(ctrl)
    FileMenu.build_core_prompt_dialog(ctrl)
    SaveSession.build_session_menu_dialog(ctrl)
    StreamMenu.build_stream_dialog(ctrl)
    LocateMenu.build_locate_dialog(state, ctrl, registry)
    VersionChecker.build_version_dialog(ctrl)

    build_axial_slider()
    build_page_strip(ctrl)
    with vuetify.VContainer(
        fluid=True,
        classes="pa-0 fill-height",
        style="user-select: none;",
        # Fill only what the page strip leaves, so a page whose cards fit
        # does not scroll by the strip's height.
        v_bind_style=(
            f"({SHOW_PAGE_STRIP}) ? {{ height: 'calc(100% - {PAGE_STRIP_PX}px)' }} : {{}}",
        ),
    ):
        # Empty state: prompt the user to open a file.
        with html.Div(
            v_if=("!has_data",),
            classes="d-flex flex-column align-center justify-center",
            style="width: 100%; height: 100%; gap: 12px;",
        ):
            html.Div("No file loaded.", classes="text-h6 text--secondary")
            with vuetify.VBtn(color="primary", click=ctrl.open_file_dialog):
                vuetify.VIcon("mdi-folder-open", left=True)
                html.Span("Open File")

        with grid.GridLayout(
            v_if=("has_data",),
            key=("`${grid_rebuild_key}_${shown_page}`",),
            layout=(PAGE_CARDS, []),
            # Positions go to grid_layout by card id; see grid_layout_updated.
            layout_updated=(ctrl.grid_layout_updated, "[$event]"),
            classes=("grid_settling ? 'grid-settling' : ''",),
            layout_created="grid_settling = true",
            layout_ready="requestAnimationFrame(() => requestAnimationFrame(() => { grid_settling = false }))",
            is_draggable=(EDITABLE,),
            is_resizable=(EDITABLE,),
            margin=(
                f"frozen ? [{FROZEN_GRID_MARGIN}, {FROZEN_GRID_MARGIN}]"
                f" : [{GRID_MARGIN}, {GRID_MARGIN}]",
            ),
            row_height=(f"frozen ? {FROZEN_ROW_HEIGHT} : {GRID_ROW_HEIGHT}",),
            vertical_compact=True,
            style="width: 100%; min-height: 100%; align-self: flex-start; padding-bottom: 50vh;",
        ):
            build_grid_card(ctrl)


STREAMING = "Object.keys(stream_states_received).length > 0"
RESUME_AT_END = "stream_live = selected_time >= max_time"


def build_live_control():
    """Live controls and stream identification."""
    with html.Div(
        v_if=(STREAMING,),
        classes="d-flex align-center",
        style="gap: 8px;",
    ):
        with vuetify.VChip(
            v_if=("stream_live",),
            x_small=True,
            label=True,
            color="red",
            text_color="white",
        ):
            vuetify.VIcon("mdi-circle", x_small=True, left=True)
            html.Span("LIVE")

        with vuetify.Template(v_else=True):
            html.Span(
                "{{ stream_lag }}",
                classes="text-caption text--secondary",
                style="font-variant-numeric: tabular-nums;",
            )

            with vuetify.VBtn(
                x_small=True,
                outlined=True,
                click="stream_live = true; selected_time = max_time",
            ):
                vuetify.VIcon("mdi-skip-forward", x_small=True, left=True)
                html.Span("Go live")

        with vuetify.VChip(
            v_for="(label, name) in stream_labels",
            key="name",
            x_small=True,
            outlined=True,
            label=True,
            title=("name",),
            style="white-space: nowrap;",
        ):
            html.Span("{{ Object.keys(stream_labels).length > 1 ? name + ': ' + label : label }}")


def build_footer(ft):
    ft.clear()
    ft.height = 35
    with vuetify.VBtn(
        icon=True,
        small=True,
        disabled=("selected_time == 0",),
        click="stream_live = false; selected_time--",
    ):
        vuetify.VIcon("mdi-minus")
    html.Div(
        "{{ %s }}" % FOOTER_LABEL.strip(),
        classes="text-center",
        style="min-width: 100px; padding: 0 8px; white-space: nowrap; font-variant-numeric: tabular-nums;",
    )
    with vuetify.VBtn(
        icon=True,
        small=True,
        disabled=("selected_time == max_time",),
        click=f"selected_time++; {RESUME_AT_END}",
    ):
        vuetify.VIcon("mdi-plus")
    build_live_control()
    vuetify.VDivider(vertical=True, classes="mx-2")
    vuetify.VSlider(
        v_model=("selected_time",),
        min=0,
        max=("max_time", 0),
        dense=True,
        hide_details=True,
        ticks=(f"max_time <= {MAX_TICKS} ? 'always' : false",),
        tick_size="4",
        height=35,
        # Pause on grab so incoming states don't pull the thumb mid-drag.
        # "end" fires on every release (unlike "change"); "change" covers keys.
        start="stream_live = false",
        end=f"selected_time = $event; {RESUME_AT_END}",
        change=f"selected_time = $event; {RESUME_AT_END}",
    )


def build_axial_slider():
    """Vertical slider on the right edge that controls the selected axial layer.

    Implementation: a native <input type="range"> rendered vertically. The
    Vuetify slider could not be sized vertically in this stack, and rotating a
    horizontal one breaks its click-position math. The native input sizes with
    a plain inline height, has correct browser-native pointer handling, and
    fires `change` on release (commit-on-release, no per-pixel server traffic).
    writing-mode + direction make it vertical with min (layer 0) at the bottom;
    the orient attribute covers Firefox, -webkit-appearance covers older
    Chromium/Safari.
    """
    strip = "; ".join(
        [
            "position: fixed",
            "top: 36px",
            "right: 0",
            "bottom: 35px",
            "width: 56px",
            "z-index: 4",
            "border-left: 1px solid #e0e0e0",
        ]
    )
    with html.Div(
        style=strip,
        v_bind_style=(
            "dark_mode "
            "? { backgroundColor: '#1e1e1e', borderLeft: '1px solid #333' } "
            ": { backgroundColor: 'white', borderLeft: '1px solid #e0e0e0' }"
        ),
        classes="d-flex flex-column align-center py-1",
    ):
        html.Div("Axial", classes="text-caption mb-1")
        with html.Div(
            style=(
                "flex: 1 1 0; min-height: 0; width: 100%; display: flex; justify-content: center;"
            )
        ):
            html.Input(
                type="range",
                min=0,
                max=("max_layer",),
                step=1,
                orient="vertical",
                value=("selected_layer",),
                change="selected_layer = Number($event.target.value)",
                style=(
                    "writing-mode: vertical-lr;"
                    " direction: rtl;"
                    " -webkit-appearance: slider-vertical;"
                    " width: 24px;"
                    " height: 100%;"
                ),
            )
        with vuetify.VBtn(
            icon=True,
            small=True,
            disabled=("selected_layer == max_layer",),
            click="selected_layer++",
        ):
            vuetify.VIcon("mdi-plus")
        with vuetify.VBtn(
            icon=True,
            small=True,
            disabled=("selected_layer == 0",),
            click="selected_layer--",
        ):
            vuetify.VIcon("mdi-minus")
        html.Div(
            "{{ selected_layer + 1 }} / {{ max_layer + 1 }}",
            classes="text-center text-caption mt-1",
            style="width: 100%;",
        )


def build_layout(server: Server, state: State, ctrl: Controller, registry: VeraDataRegistry):
    with SinglePageLayout(server) as layout:
        layout.root.classes = "{ busy: trame__busy }"
        client.ClientTriggers(mounted="$vuetify.theme.dark = dark_mode")
        client.Style(GRID_CSS)
        with layout.toolbar as tb:
            build_toolbar(tb, ctrl, registry)
        with layout.content:
            build_content(layout, state, ctrl, registry)
        with layout.footer as ft:
            build_footer(ft)
