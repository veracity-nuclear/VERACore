from pathlib import Path

from trame.app.asynchronous import StateQueue
from trame.app.dev import remove_change_listeners
from trame.widgets import html, vuetify
from trame_server.core import Controller, State

from vera_core.data.readers.stream import DataStream, StreamWindow, generate_stream_identifier
from vera_core.data.readers.stream_adapter import StreamAdapter
from vera_core.data.registry import VeraDataRegistry

from .DatasetPicker import refresh_src_tree
from .file_picker_entry import launch_picker

STREAM_WINDOW = StreamWindow(max_states=700, max_age_s=60)
CONFIG_FILTER = "json"
DEFAULT_HOST = "127.0.0.1"

stream_menu_state_initialized = False
streams: dict[str, DataStream] = {}


def stream_src_ids(registry: VeraDataRegistry) -> list[str]:
    """Registry source ids backed by a live stream, in registry order."""
    return [src_id for src_id in registry.src_ids() if src_id in streams]


def _optional_port(value) -> int | None:
    return None if value in (None, "") else int(value)


def _optional_host(value) -> str | None:
    """Stripped host name or IPv4 address, or None when blank."""
    host = str(value or "").strip()
    if not host:
        return None
    if any(c.isspace() or c in ":/" for c in host):
        raise ValueError(host)
    return host


def _total_received(src) -> int:
    """States a stream source has delivered"""
    return src.first_state_number + len(src.states)


def next_selected(selected: int, newest: int, dropped: int, live: bool) -> int:
    """State index to show after a drain.

    Live: the newest state. Paused: the same physical state as before, whose
    index fell by the number dropped, clamped to the oldest once it ages out.
    """
    if live:
        return newest
    return min(max(selected - dropped, 0), newest)


def lag_label(times: list | None, selected: int, newest: int) -> str:
    """How far the shown state is behind the newest"""
    if selected >= newest:
        return ""
    if times and times[selected] is not None and times[newest] is not None:
        return f"−{(times[newest] - times[selected]) / 1e6:.1f} s"
    return f"−{newest - selected} states"


def set_states_received(state: State, stream_source_name: str, count: int | None):
    """Record how many states a stream has delivered, or forget the stream
    when count is None."""
    received = dict(state.stream_states_received)
    if count is None:
        received.pop(stream_source_name, None)
    else:
        received[stream_source_name] = count
    state.stream_states_received = received


def set_stream_label(state: State, src_id: str, label: str | None):
    labels = dict(state.stream_labels)

    if label is None:
        labels.pop(src_id, None)
    else:
        labels[src_id] = label

    state.stream_labels = labels


def get_stream(src_id: str) -> DataStream | None:
    """Live stream behind a source id, or None."""
    return streams.get(src_id)


def forget_stream(server, state: State, src_id: str) -> None:
    """Close the stream behind src_id, if any, and drop its state and listeners."""
    stream = streams.pop(src_id, None)
    if stream is not None:
        stream.close()
    set_states_received(state, src_id, None)
    set_stream_label(state, src_id, None)
    if state.ports_opened.pop(src_id, None) is None:
        return
    stream_full_id = generate_stream_identifier(src_id)
    count_key = f"{stream_full_id}_state_count"
    state[stream_full_id] = None
    state[count_key] = None
    remove_change_listeners(server, stream_full_id, count_key)
    state.dirty("ports_opened")


def register_stream_menu_state_ctrl(
    state: State,
    ctrl: Controller,
    registry: VeraDataRegistry,
    state_queue: StateQueue,
    adapters: dict[str, type[StreamAdapter]],
):
    """
    Register trame state for stream menu

    state.show_stream_dialog : show flag for stream menu UI
    state.stream_adapters : installed adapters, as items for the adapter selector
    state.stream_adapter : name of the adapter for the stream being added
    state.stream_host : host of the data stream; empty means DEFAULT_HOST
    state.stream_port : state that stores the user selected port for the stream being added
    state.stream_request_host : optional host for requests to the backend; empty means the stream host
    state.stream_request_port : optional port for requests to the backend; empty means the adapter's default
    state.stream_config_path : optional path to a config file for the stream, set by the picker
    state.stream_config_name : file name of stream_config_path, for display
    state.stream_source_name : state that stores the user selected name for the stream being added
    state.stream_error : state that stores any error/exception methods generated when adding a new stream
    state.stream_connecting : state that is set to true while a stream has been added by user but not established connection yet
    """
    state.show_stream_dialog = False
    state.stream_adapters = [
        {"text": adapter.label or name, "value": name} for name, adapter in adapters.items()
    ]
    state.stream_adapter = next(iter(adapters), None)
    state.stream_host = ""
    state.stream_port = None
    state.stream_request_host = ""
    state.stream_request_port = None
    state.stream_config_path = ""
    state.stream_config_name = ""
    state.stream_source_name = ""
    state.stream_error = ""
    state.stream_connecting = False
    state.ports_opened = {}
    state.stream_states_received = {}
    state.stream_labels = {}
    # Follow the newest state; this is turned off/false when the user scrubs.
    state.stream_live = True
    state.stream_lag = ""

    def _update_lag():
        """Lag of the shown state behind the newest, against the first stream."""
        ids = stream_src_ids(registry)
        if not ids:
            state.stream_lag = ""
            return
        src = registry.get(ids[0])
        newest = len(src.states) - 1
        selected = min(max(int(state.selected_time), 0), newest)
        state.stream_lag = lag_label(src.time_axes().get("time_us"), selected, newest)

    @state.change("selected_time", "stream_live")
    def _on_selection_moved(**kwargs):
        _update_lag()

    def _reset_form():
        state.stream_host = ""
        state.stream_port = None
        state.stream_request_host = ""
        state.stream_request_port = None
        state.stream_config_path = ""
        state.stream_config_name = ""
        state.stream_source_name = ""

    def _make_stream_watcher(
        stream_source_name: str,
        stream: DataStream,
    ):
        stream_id = stream.stream_id

        def is_current():
            return streams.get(stream_source_name) is stream

        @state.change(stream_id)
        def _on_stream_data_ready(**kwargs):
            if not is_current() or stream_source_name in registry.src_ids():
                return
            stream_source = stream.source
            if stream_source is None:
                return
            stream.drain()
            was_empty = registry.default_src_id is None
            registry.add_src(stream_source, stream_source_name)
            state.stream_live = True
            set_states_received(state, stream_source_name, _total_received(stream_source))
            set_stream_label(state, stream_source_name, stream.display_label)
            refresh_src_tree(state, registry)
            state.has_data = True
            if was_empty:
                ctrl.activate_src()
            state.stream_connecting = False
            state.show_stream_dialog = False
            _reset_form()

        state_count_key = f"{stream_id}_state_count"

        @state.change(state_count_key)
        def _on_state_received(**kwargs):
            src = stream.source
            if not is_current() or src is None or stream_source_name not in registry.src_ids():
                return
            dropped = stream.drain()
            newest = registry.max_state
            with state:
                set_states_received(state, stream_source_name, _total_received(src))
                state.max_time = newest
                state.selected_time = next_selected(
                    int(state.selected_time), newest, dropped, state.stream_live
                )
                if dropped:
                    state.dirty("selected_time")
                _update_lag()

        error_key = f"{stream_id}_error"

        @state.change(error_key)
        def _on_stream_error(**kwargs):
            if not is_current():
                return
            state.stream_error = state[error_key]
            state.stream_connecting = False
            streams.pop(stream_source_name, None)
            state.ports_opened.pop(stream_source_name, None)
            state.dirty("ports_opened")

        return (
            _on_stream_data_ready,
            _on_state_received,
            _on_stream_error,
        )

    @ctrl.set("open_stream_dialog")
    def open_stream_dialog():
        state.stream_error = ""
        state.show_stream_dialog = True

    @ctrl.set("pick_stream_config")
    async def pick_stream_config():
        state.stream_error = ""
        try:
            path = await launch_picker(
                "--mode", "open", "--filter", CONFIG_FILTER, "--prompt", "Open stream config"
            )
        except Exception as e:
            state.stream_error = f"Picker error: {e}"
            return
        if not path:
            return  # picker cancelled; keep any earlier choice
        with state:
            state.stream_config_path = path
            state.stream_config_name = Path(path).name

    @ctrl.set("connect_stream")
    def connect_stream(
        stream_port,
        stream_source_name,
        request_port=None,
        config_path=None,
        host=None,
        request_host=None,
        adapter_name=None,
    ):
        # Sessions saved before adapters were named use the only one installed.
        if adapter_name is None and len(adapters) == 1:
            adapter_name = next(iter(adapters))
        if adapter_name not in adapters:
            state.stream_error = (
                f"Stream adapter '{adapter_name}' is not installed. "
                f"Installed: {', '.join(adapters) or 'none'}."
            )
            return
        try:
            port = int(stream_port)
            request_port = _optional_port(request_port)
        except (TypeError, ValueError):
            state.stream_error = "Ports must be whole numbers."
            return
        try:
            host = _optional_host(host) or DEFAULT_HOST
            request_host = _optional_host(request_host) or host
        except ValueError as e:
            state.stream_error = (
                f"Invalid host '{e}'. Enter a host name or IPv4 address without a scheme or port."
            )
            return
        if stream_source_name in registry.src_ids():
            state.stream_error = (
                f"A source named '{stream_source_name}' is already loaded. "
                "Remove it first or choose another name."
            )
            return

        try:
            stream = DataStream(
                adapter=adapters[adapter_name](Path(config_path) if config_path else None),
                port=port,
                stream_id=stream_source_name,
                host=host,
                request_host=request_host,
                queue=state_queue,
                window=STREAM_WINDOW,
                request_port=request_port,
            )
        except (OSError, ValueError) as e:  # missing, unreadable or invalid config file
            state.stream_error = f"Could not set up the adapter: {e}"
            return

        # A connect still pending under this name is superseded: stop it.
        previous = streams.get(stream_source_name)
        if previous is not None:
            previous.close()

        _make_stream_watcher(
            stream_source_name,
            stream,
        )

        streams[stream_source_name] = stream
        state.ports_opened[stream_source_name] = {
            "adapter": adapter_name,
            "host": host,
            "stream_port": port,
            "request_host": request_host,
            "request_port": request_port,
            "config_file": config_path,
        }
        state.dirty("ports_opened")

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
                        classes="mb-4",
                    )

                    vuetify.VSelect(
                        v_if=("stream_adapters.length > 1",),
                        v_model=("stream_adapter",),
                        items=("stream_adapters",),
                        label="Adapter",
                        hide_details=True,
                        dense=True,
                        classes="mb-4",
                    )

                    with html.Div(classes="d-flex mb-4", style="gap: 16px;"):
                        vuetify.VTextField(
                            v_model=("stream_host",),
                            label="Host",
                            placeholder=DEFAULT_HOST,
                            hide_details=True,
                            dense=True,
                        )
                        vuetify.VTextField(
                            v_model=("stream_port",),
                            label="Port",
                            placeholder="8000",
                            type="number",
                            hide_details=True,
                            dense=True,
                        )

                    with html.Div(classes="d-flex mb-4", style="gap: 16px;"):
                        vuetify.VTextField(
                            v_model=("stream_request_host",),
                            label="Request host (optional)",
                            placeholder="Same as host",
                            hide_details=True,
                            dense=True,
                        )
                        vuetify.VTextField(
                            v_model=("stream_request_port",),
                            label="Request port (optional)",
                            placeholder="Adapter default",
                            type="number",
                            hide_details=True,
                            dense=True,
                        )

                    with html.Div(classes="d-flex align-center", style="gap: 8px; min-width: 0;"):
                        with vuetify.VBtn(small=True, outlined=True, click=ctrl.pick_stream_config):
                            vuetify.VIcon("mdi-file-cog-outline", small=True, left=True)
                            html.Span("Config file")
                        html.Span(
                            "{{ stream_config_name || 'None' }}",
                            title=("stream_config_path",),
                            classes="text-caption text--secondary text-truncate",
                        )
                        with vuetify.VBtn(
                            v_if=("stream_config_path",),
                            icon=True,
                            x_small=True,
                            click="stream_config_path = ''; stream_config_name = ''",
                        ):
                            vuetify.VIcon("mdi-close", small=True)

                    vuetify.VAlert(
                        "{{ stream_error }}",
                        v_show=("stream_error",),
                        type="error",
                        dense=True,
                        text=True,
                        classes="mt-4 mb-0",
                    )

            vuetify.VDivider()
            with vuetify.VCardActions():
                vuetify.VSpacer()
                vuetify.VBtn("Cancel", text=True, click="show_stream_dialog = false")
                vuetify.VBtn(
                    "Connect",
                    color="primary",
                    click=(
                        ctrl.connect_stream,
                        "[stream_port, stream_source_name, stream_request_port, stream_config_path,"
                        " stream_host, stream_request_host, stream_adapter]",
                    ),
                    disabled=("!stream_port || !stream_source_name || stream_connecting",),
                )
