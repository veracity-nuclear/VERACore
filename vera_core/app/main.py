import asyncio
import os
from functools import partial
from multiprocessing import Queue
from pathlib import Path
from queue import Empty

from trame.app import dev, get_server
from trame.app.asynchronous import StateQueue, create_task
from trame_server.core import Server

from vera_core.version import __version__

from ..data import VeraDataRegistry
from ..data.model import CoreOverride, CorePropMissing
from ..data.readers.h5 import open_vera_file_data_source
from . import ui

# The user can set this via an environment variable
DATA_PATH_ENV_NAME = "VERA_CORE_DATA_PATH"


async def _monitor_state_queue(server: Server, queue, delay: float = 0.05):
    """Apply queued updates as one batch, then yield to the event loop."""
    while True:
        updates = {}
        while not queue.empty():
            try:
                updates.update(queue.get_nowait())
            except Empty:
                break
        if updates:
            with server.state:
                server.state.update(updates)
        await asyncio.sleep(delay)


def _reload(registry: VeraDataRegistry, state_queue: StateQueue, layout_file: str, frozen: bool):
    server = get_server()
    if server is None:
        return
    dev.reload(ui)
    ui.initialize(server, registry, state_queue, layout_file, frozen)


def main(server: Server | None | str = None, **kwargs):
    print("Launching VERACore", __version__)
    # Get or create server
    if server is None:
        server = get_server(client_type="vue2")

    if isinstance(server, str):
        server = get_server(server, client_type="vue2")

    if server is None:
        # if get_server returns a None
        return
    server.options["desktop_debug"] = False
    data_kwargs = {
        "help": "Data file to load",
        "dest": "data_file",
    }

    default = os.getenv(DATA_PATH_ENV_NAME)
    if default is not None:
        # If the environment variable has been provided, use that for the default
        data_kwargs["default"] = default
    # else:
    #     # Otherwise, the CLI argument is required
    #     data_kwargs["required"] = True

    server.cli.add_argument("--data", **data_kwargs, default=None)

    server.cli.add_argument(
        "--npin",
        type=int,
        default=None,
        help="Override number of pins across an assembly",
    )
    server.cli.add_argument(
        "--nax",
        type=int,
        default=None,
        help="Override number of axial layers",
    )
    server.cli.add_argument("--layout", default=None)
    server.cli.add_argument("--frozen", action="store_true", default=False)
    args, _ = server.cli.parse_known_args()
    data_file = args.data_file
    layout_file = args.layout

    raw_queue = Queue()
    state_queue = StateQueue(raw_queue)
    registry: VeraDataRegistry = VeraDataRegistry()

    if data_file is not None:
        file_path = Path(data_file)

        if not file_path.is_file():
            raise FileNotFoundError(f"{data_file} must be an existing path to a file")
        core_overrides: CoreOverride = {}
        if args.npin is not None:
            core_overrides["npin"] = args.npin

        if args.nax is not None:
            core_overrides["nax"] = args.nax
        try:
            vera_out_file = open_vera_file_data_source(
                data_file,
                core_overrides=core_overrides,
            )

        except CorePropMissing as prop:
            if "npin" in prop.missing and args.npin is None:
                print("npin missing, auto applying npin = 1")
                core_overrides["npin"] = 1
                vera_out_file = open_vera_file_data_source(
                    data_file,
                    core_overrides=core_overrides,
                )
            else:
                raise

        registry.add_src(src=vera_out_file, src_id=file_path.stem)

    if layout_file is not None:
        layout_path = Path(layout_file)
        if not layout_path.is_file():
            raise FileNotFoundError(f"{layout_file} must be an existing path to a file")

    f = partial(
        _reload,
        registry=registry,
        state_queue=state_queue,
        layout_file=layout_file,
        frozen=args.frozen,
    )

    # Make UI auto reload
    server.controller.on_server_reload.add(f)

    # Init application
    print("Initializing UI")
    ui.initialize(server, registry, state_queue, layout_file, args.frozen)

    @server.controller.add("on_server_ready")
    def start_stream(**kwargs):
        create_task(_monitor_state_queue(server, raw_queue))
        server.controller.run_launch_version_check()

    # Start server
    kwargs.setdefault("disable_logging", False)

    server.start(**kwargs)


if __name__ == "__main__":
    main()
