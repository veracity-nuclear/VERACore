from trame.app.asynchronous import StateQueue
from trame.widgets import html, vuetify
from trame_server.core import Controller, State

from vera_core.data.readers.rom_reciever import RomStream, StreamWindow
from vera_core.data.registry import VeraDataRegistry

from .DatasetPicker import refresh_src_tree

STREAM_WINDOW = StreamWindow(max_states=100, max_age_s=10)

stream_menu_state_initialized = False
streams: dict[str, RomStream] = {}


def stream_src_ids(registry: VeraDataRegistry) -> list[str]:
    """Registry source ids backed by a live stream, in registry order."""
    return [src_id for src_id in registry.src_ids() if src_id in streams]


def register_stream_menu_state_ctrl(
    state: State, ctrl: Controller, registry: VeraDataRegistry, state_queue: StateQueue
):
    """
    Register trame state for stream menu

    state.show_stream_dialog : show flag for stream menu UI
    state.stream_port : state that stores the user selected port for the stream being added
    state.stream_source_name : state that stores the user selected name for the stream being added
    state.stream_error : state that stores any error/exception methods generated when adding a new stream
    state.stream_connecting : state that is set to true while a stream has been added by user but not established connection yet
    """
    state.show_stream_dialog = False
    state.stream_port = None
    state.stream_source_name = ""
    state.stream_error = ""
    state.stream_connecting = False
    state.ports_opened = {}

    def _make_stream_watcher(
        stream_source_name: str,
        stream: RomStream,
    ):
        stream_id = stream.stream_id

        @state.change(stream_id)
        def _on_stream_data_ready(**kwargs):
            if stream_source_name in registry.src_ids():
                return
            stream_source = stream.source
            if stream_source is None:
                return
            was_empty = registry.default_src_id is None
            registry.add_src(stream_source, stream_source_name)
            refresh_src_tree(state, registry)
            state.has_data = True
            if was_empty:
                ctrl.activate_src()
            state.stream_connecting = False
            state.show_stream_dialog = False
            state.stream_port = None
            state.stream_source_name = ""

        state_count_key = f"{stream_id}_state_count"

        @state.change(state_count_key)
        def _on_state_received(**kwargs):
            if stream_source_name not in registry.src_ids():
                return
            src = stream.source
            dropped = src.drop_front(stream.window.excess(src))
            with state:
                state.selected_time = len(src.states) - 1
                if dropped:
                    state.dirty("selected_time")
                if registry.max_state > state.max_time:
                    state.max_time = registry.max_state

        error_key = f"{stream_id}_error"

        @state.change(error_key)
        def _on_stream_error(**kwargs):
            state.stream_error = state[error_key]
            state.stream_connecting = False
            streams.pop(stream_source_name, None)

        return (
            _on_stream_data_ready,
            _on_state_received,
            _on_stream_error,
        )

    @ctrl.set("open_stream_dialog")
    def open_stream_dialog():
        state.stream_error = ""
        state.show_stream_dialog = True

    @ctrl.set("connect_stream")
    def connect_stream(
        stream_port,
        stream_source_name,
    ):
        port = int(stream_port)

        stream = RomStream(
            port=port,
            stream_id=stream_source_name,
            queue=state_queue,
            window=STREAM_WINDOW,
        )

        # Register UI listeners before networking begins.
        _make_stream_watcher(
            stream_source_name,
            stream,
        )

        streams[stream_source_name] = stream
        state.ports_opened[stream_source_name] = port

        state.stream_connecting = True
        state.stream_error = ""
        stream.start()

    global stream_menu_state_initialized
    stream_menu_state_initialized = True


def build_stream_dialog(ctrl: Controller):
    global stream_menu_state_initialized
    if not stream_menu_state_initialized:
        raise RuntimeError("register_stream_menu_state_ctrl() must be called first")
    with vuetify.VDialog(v_model=("show_stream_dialog",), max_width=480, persistent=True):
        with vuetify.VCard():
            vuetify.VCardTitle("Connect Data Stream", classes="text-subtitle-1")
            vuetify.VDivider()
            with vuetify.VCardText(classes="pt-4"):
                with html.Div(
                    v_if=("stream_connecting",),
                    classes="d-flex flex-column align-center justify-center py-6",
                    style="gap: 12px;",
                ):
                    vuetify.VProgressCircular(indeterminate=True, color="primary", size=40)
                    html.Div(
                        "Waiting for data on stream...",
                        classes="text-caption text--secondary",
                    )

                # Idle form
                with html.Div(v_if=("!stream_connecting",)):
                    vuetify.VTextField(
                        v_model=("stream_source_name",),
                        label="Source name",
                        placeholder="my_stream",
                        hide_details=True,
                        dense=True,
                        classes="mb-3",
                    )
                    vuetify.VTextField(
                        v_model=("stream_port",),
                        label="Port",
                        placeholder="8000",
                        type="number",
                        hide_details=True,
                        dense=True,
                    )
                    vuetify.VAlert(
                        "{{ stream_error }}",
                        v_show=("stream_error",),
                        type="error",
                        dense=True,
                        text=True,
                        classes="mt-3 mb-0",
                    )

            vuetify.VDivider()
            with vuetify.VCardActions():
                vuetify.VSpacer()
                vuetify.VBtn("Cancel", text=True, click="show_stream_dialog = false")
                vuetify.VBtn(
                    "Connect",
                    color="primary",
                    click=(ctrl.connect_stream, "[stream_port, stream_source_name]"),
                    disabled=("!stream_port || !stream_source_name || stream_connecting",),
                )
