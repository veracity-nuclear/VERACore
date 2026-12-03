import json
import threading
import time
from collections import deque
from dataclasses import dataclass

import msgpack
import msgpack_numpy
import numpy as np
import zmq

from vera_core.data.dtypes import VeraDataset, VeraDtype
from vera_core.data.model import DatasetSource, VeraDataSource, VeraOutCore, VeraOutState
from vera_core.data.readers.mock import DictDatasetSource
from vera_core.data.readers.rom import RomBasis

DUMMY_STATE = VeraOutState(source=DictDatasetSource(arrays={}), idx=0, core=None)


def generate_stream_identifier(stream_id: str | int | float) -> str:
    return f"vera_data_stream_{stream_id}"


PIN_TEMP_KEY = "pin_temp_field"  # key of the pin temperature dict in a state message
PIN_TEMP_UNITS = {"Fuel Temp Profile": "C", "Fuel Temp r05": "C", "Pin Power": "kW"}


def pin_temperature_datasets(field: dict, pin_names, axial_mesh, atol: float = 1e-3) -> dict:
    """
    Reorder a pin temperature field to core_map pin order and place its planes on
    the core axial mesh. Core planes with no temperature plane are NaN.

    Returns:
        "Fuel Temp Profile": (n_radial, 1, 1, nax, nass) from t_prof_z_c
        "Fuel Temp r05":     (1, 1, nax, nass) from t_axial_r05_c
    """
    # Every core_map pin must be in the field; extra field pins (non-fuel
    # positions) have no cell in the pin view and are ignored.
    pin_names = [str(name) for name in pin_names]
    labels = [str(label) for label in field["labels"]]
    position = {label: i for i, label in enumerate(labels)}
    if len(position) != len(labels):
        duplicates = sorted({label for label in labels if labels.count(label) > 1})
        raise ValueError(f"Duplicate pin labels in temperature field: {duplicates}")
    missing = [name for name in pin_names if name not in position]
    if missing:
        raise ValueError(f"core_map pins missing from temperature field: {missing}")
    order = np.array([position[name] for name in pin_names])

    mesh = np.asarray(axial_mesh, dtype=float)
    midpoints = (mesh[:-1] + mesh[1:]) / 2
    plane_z = np.asarray(field["plane_z_cm"], dtype=float)
    plane = np.abs(plane_z[:, None] - midpoints[None, :]).argmin(axis=1)
    off_mesh = np.abs(midpoints[plane] - plane_z) > atol
    if off_mesh.any() or len(np.unique(plane)) != len(plane):
        raise ValueError(
            f"Temperature planes {plane_z} do not match axial mesh midpoints {midpoints}"
        )

    nax, nass = len(midpoints), len(order)

    profile_in = np.asarray(field["t_prof_z_c"], dtype=float)[
        :, order, :
    ]  # (n_temp_planes, nass, n_radial)
    profile = np.full((profile_in.shape[2], 1, 1, 1, nax, nass), np.nan)
    profile[:, 0, 0, 0, plane, :] = profile_in.transpose(2, 0, 1)

    r05_in = np.asarray(field["t_axial_r05_c"], dtype=float)[order]  # (nass, n_temp_planes)
    r05 = np.full((1, 1, nax, nass), np.nan)
    r05[0, 0, plane, :] = r05_in.T

    return {
        "Fuel Temp Profile": profile,
        "Fuel Temp r05": r05,
        "Pin Power": np.asarray(field["p_kw"], dtype=float)[order],
        "Pin Relative Power": np.asarray(field["rel"], dtype=float)[order],
    }


@dataclass(frozen=True)
class StreamWindow:
    max_states: int | None = None
    max_age_s: float | None = None

    def excess(self, src: VeraDataSource) -> int:
        """Number of oldest states in `src` that fall outside the window."""
        n = len(src.states)
        drop = n - self.max_states if self.max_states else 0
        times = src.time_axes().get("time_us")
        if self.max_age_s and times and times[-1] is not None:
            cutoff = times[-1] - self.max_age_s * 1e6
            old = 0
            while old < n - 1 and times[old] is not None and times[old] < cutoff:
                old += 1
            drop = max(drop, old)
        return max(drop, 0)


class LiveRomDatasetSource(DatasetSource):
    """Scalars in memory, ROM-backed fields reconstructed on load.

    A state keeps its reduced coordinates and the scale applied to them. Fields
    named by the basis are expanded on demand and served from the basis' shared
    cache, so retained memory does not grow with the field size.

    Scalars report shape (1,) and unknown names return None, matching
    H5DatasetSource. A scalar name shadows a basis name of the same name.
    """

    def __init__(
        self,
        scalars: dict[str, float],
        reduced_state: np.ndarray | None = None,
        bases: RomBasis | list[RomBasis] | None = None,
        scale: float = 1.0,
        provenance: str = "<rom>",
        dataset_dtypes: dict[tuple, VeraDtype] | None = None,
        units: dict[str, str] | None = None,
        forecasts: dict | None = None,
        arrays: dict[str, np.ndarray] | None = None,
    ):
        self._arrays = arrays or {}
        self._scalars = {k: np.float64(v) for k, v in scalars.items()}
        self._forecasts = forecasts or {}
        self._reduced_state = (
            None if reduced_state is None else np.asarray(reduced_state, dtype=np.float64)
        )

        if self._reduced_state is None or bases is None:
            bases = []
        elif isinstance(bases, RomBasis):
            bases = [bases]
        self._basis_map = {
            name: (basis, basis.new_token()) for basis in bases for name in basis.names()
        }
        self._names = [*self._scalars, *self._arrays, *sorted(self._basis_map)]
        self._scale = float(scale)
        self._provenance = provenance
        self._dataset_dtypes = dataset_dtypes or {}
        self._units = units or {}
        self.load_count: dict[str, int] = {}

    @property
    def provenance(self) -> str:
        return self._provenance

    def names(self) -> list[str]:
        return self._names

    def shape(self, name: str) -> tuple[int, ...] | None:
        if name in self._scalars:
            return (1,)
        if name in self._arrays:
            return self._arrays[name].shape
        basis = self._basis_map.get(name, None)
        return basis[0].shape(name) if basis is not None else None

    def sample(self, name: str, indices):
        """One element of a ROM field, or None when the caller must use load().

        Optional fast path for consumers that read a single point across many
        states. Returns None for scalars, unknown names and partial indices,
        which the caller should treat as "not applicable" rather than "missing".
        """
        if name in self._scalars or name in self._arrays:
            return None
        if self._reduced_state is None:
            return None
        basis_tuple = self._basis_map.get(name, None)
        if basis_tuple is None:
            return None
        basis = basis_tuple[0]
        flat = basis.flat_index(name, indices)
        if flat is None:
            return None
        return basis.sample(name, flat, self._reduced_state, self._scale)

    def load(self, name: str) -> VeraDataset | None:
        # The dtype is resolved on the same shape that shape() advertises, so a
        # scalar categorized as SCALAR by VeraOutState carries that dtype here
        # too.
        dtype_key = self.shape(name)
        if dtype_key is None:
            return None
        self.load_count[name] = self.load_count.get(name, 0) + 1
        if name in self._scalars:
            array = np.array([self._scalars[name]])
        elif name in self._arrays:
            array = self._arrays[name]
        else:
            if self._reduced_state is None:
                return None
            basis_tuple = self._basis_map.get(name, None)
            if basis_tuple is None:
                return None
            basis, token = basis_tuple
            array = basis.expand(token, name, self._reduced_state, self._scale)
        dtype = self._dataset_dtypes.get(dtype_key, VeraDtype.UNKNOWN)
        return VeraDataset(array, dtype, name, self._units.get(name, "unitless"))

    def forecasts(self, name: str):
        if name not in self._forecasts or "time_us" not in self._scalars:
            return None
        forecast = self._forecasts[name]
        t_0 = self._scalars["time_us"]
        return t_0, forecast


class RomStream:
    """Handle for one live ROM connection."""

    def __init__(
        self,
        port: int,
        stream_id: str,
        host: str = "127.0.0.1",
        queue=None,
        request_port: int | None = None,
        config_path: str | None = None,
        window: StreamWindow | None = None,
        request_host: str | None = None,
    ):
        self.port = port
        self.stream_id = generate_stream_identifier(stream_id)
        self.queue = queue
        self.host = host
        self.request_host = request_host or host
        self.window = window or StreamWindow()
        self.pending: deque[VeraOutState] = deque(maxlen=self.window.max_states)

        self.source: VeraDataSource | None = None
        self.error: Exception | None = None

        self._stop_signal = threading.Event()
        self.request_port = request_port

        config = None
        if config_path is not None:
            with open(config_path) as file:
                config = json.load(file)

        self._thread = threading.Thread(
            target=_data_receiver,
            args=(self, config),
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop_signal.set()

    def send_request(
        self,
        topic_action: bytes,
        request: dict,
        timeout_ms: int = 3000,
        port: int | None = None,
    ) -> dict:
        """Send a request and wait for its response."""
        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.REQ)

        if port is None:
            port = self.request_port

        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(f"tcp://{self.request_host}:{port}")

        try:
            sock.send_json(
                {
                    **request,
                    "action": topic_action.decode(),
                }
            )

            if not sock.poll(timeout=timeout_ms):
                return {"status": "error", "message": "request timed out"}

            return sock.recv_json()

        finally:
            sock.close()

    def get_core_config(self, controller_port):
        try:
            reply = self.send_request(
                b"list_runners",
                {},
                timeout_ms=1500,
                port=controller_port,
            )

            config = reply.get("core_config")
            return int(config) if str(config).strip() else None
        except (ValueError, TypeError, zmq.ZMQError):
            return None

    def drain(self) -> int:
        """Move received states into the source and trim it to the window"""
        src = self.source
        if src is None:
            return 0
        while self.pending:
            state = self.pending.popleft()
            if src.active_state is DUMMY_STATE:
                src.replace_state(0, state)
            else:
                src.add_state(state)
        return src.drop_front(self.window.excess(src))

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()


def _build_config(config, stream: RomStream, config_idx: int | None = None):
    if config_idx is not None and str(config_idx) in config:
        config = config[str(config_idx)]
    elif "rom" not in config:
        config = next(iter(config.values()))

    rom = config["rom"]
    mappings = config.get("mappings")
    basis = RomBasis(
        basis_matrix=np.array(rom["U_map"], dtype=float),
        full_state_shape=tuple(rom["full_state_shape"]),
        derived_datasets=rom["full_state_datasets"],
    )
    bases = [basis]
    if (
        "computational_U_map" in rom
        and "computational_full_state_datasets" in rom
        and "computational_full_state_shape" in rom
    ):
        comp_basis = RomBasis(
            basis_matrix=np.array(rom["computational_U_map"], dtype=float),
            full_state_shape=tuple(rom["computational_full_state_shape"]),
            derived_datasets=rom["computational_full_state_datasets"],
        )
        bases.append(comp_basis)
    core = VeraOutCore(
        dataset_source=DictDatasetSource(
            {
                key: np.array(value) if isinstance(value, list) else value
                for key, value in config["core"].items()
            }
        )
    )
    vera_source = VeraDataSource(
        core=core,
        states=[DUMMY_STATE],
        provenance=f"stream from {stream.host}:{stream.port}",
        close_callback=stream.close,
        state_caching=False,
    )
    scale_name = rom["scale_name"]
    return vera_source, bases, scale_name, mappings


def _receive_config_request(stream):
    config = stream.send_request(
        b"CONFIG",
        {
            "action": "config",
            "name": "rom",
        },
    )

    if config.get("status") == "error":
        return None

    return _build_config(config, stream)


def _receive_config(
    socket: zmq.Socket,
    stream: RomStream,
):
    """Receive CONFIG and construct the static VERA/ROM objects."""
    while not stream._stop_signal.is_set():
        try:
            message_type, payload = socket.recv_multipart()
        except zmq.Again:
            continue

        if message_type != b"CONFIG":
            continue

        config = msgpack.unpackb(
            payload,
            object_hook=msgpack_numpy.decode,
            raw=False,
        )
        return _build_config(config, stream)
    return None


def _receive_states(
    socket: zmq.Socket,
    stream: RomStream,
    vera_source: VeraDataSource,
    bases: list[RomBasis] | None,
    scale_name: str | None,
    pub_mode: bool = False,
    mappings: dict | None = None,
):
    """Receive and append live ROM states."""
    has_received_state = False
    idx = 0

    router_mode = stream.request_port is None and not pub_mode

    if router_mode:
        socket.send(b"READY")

    while not stream._stop_signal.is_set():
        try:
            if router_mode:
                message_type, payload = socket.recv_multipart()

                if message_type != b"STATE":
                    continue

                message = msgpack.unpackb(
                    payload,
                    object_hook=msgpack_numpy.decode,
                    raw=False,
                )

            elif pub_mode:
                try:
                    frames = socket.recv_multipart()
                except zmq.Again:
                    continue

                if len(frames) != 2:
                    continue

                topic, payload = frames

                envelope = msgpack.unpackb(
                    payload,
                    object_hook=msgpack_numpy.decode,
                    raw=False,
                )
                message = envelope["data"]

            else:
                result = socket.recv_json()

                if result.get("type") != "result":
                    continue

                message = result["data"]

        except zmq.Again:
            continue

        core = vera_source.core

        scalars = {
            key: value.item() if isinstance(value, np.ndarray) else value
            for key, value in message.items()
            if isinstance(value, (int, float, bool, np.number))
            or (isinstance(value, np.ndarray) and value.ndim == 0)
        }

        field = message.get(PIN_TEMP_KEY)

        if field is not None:
            scalars |= {key: float(value) for key, value in field.items() if np.ndim(value) == 0}

        forecasts = {
            key: np.asarray(value, dtype=float)
            for key, value in message.items()
            if "forecast" in key and np.ndim(value) == 2
        }

        if "time_us" not in scalars:
            if "timestamp" in scalars:
                scalars["time_us"] = int(scalars["timestamp"] * 1e6)
            else:
                scalars["time_us"] = time.time_ns() // 1000

        arrays = {}
        if mappings is not None:
            for dataset_name in mappings.values():
                if dataset_name is not None and dataset_name in message:
                    arrays[dataset_name] = np.asarray(message[dataset_name], dtype=np.float64)

        if PIN_TEMP_KEY in message:
            arrays |= pin_temperature_datasets(
                message[PIN_TEMP_KEY],
                core.get("pin_names"),
                core.get("axial_mesh"),
            )

        reduced_state = message.get("reduced_state") or message.get("rom_state")
        scale = 1.0
        if reduced_state is not None and scale_name is not None:
            scale = scalars[scale_name]

        ds_source = LiveRomDatasetSource(
            scalars=scalars,
            reduced_state=reduced_state,
            bases=bases if reduced_state is not None else None,
            scale=scale,
            provenance=f"rom stream {stream.stream_id}",
            dataset_dtypes=core.shape_to_dtype,
            forecasts=forecasts,
            arrays=arrays,
            units=PIN_TEMP_UNITS,
        )

        state = VeraOutState(
            source=ds_source,
            idx=idx + 1,
            core=core,
        )

        stream.pending.append(state)

        if stream.queue is not None and not has_received_state:
            has_received_state = True
            stream.queue.update(
                {
                    stream.stream_id: True,
                }
            )

        idx += 1

        if stream.queue is not None and (idx - 1) % 3 == 0:
            stream.queue.update(
                {
                    f"{stream.stream_id}_state_count": idx,
                }
            )

        if router_mode:
            socket.send(b"READY")


def _data_receiver(stream: RomStream, config=None):
    context = zmq.Context()

    pub_mode = config is not None and stream.request_port is None
    router_mode = config is None and stream.request_port is None

    if router_mode:
        socket = context.socket(zmq.DEALER)
    else:
        socket = context.socket(zmq.SUB)
        socket.setsockopt(zmq.SUBSCRIBE, b"")

    socket.setsockopt(zmq.RCVTIMEO, 200)

    try:
        # Inside the try so a bad host is reported instead of killing the thread.
        socket.connect(f"tcp://{stream.host}:{stream.port}")

        if router_mode:
            socket.send(b"HELLO")

        if config is not None:
            if stream.request_port is not None:
                core_config = stream.get_core_config(stream.request_port)
            else:
                core_config = None

            config_result = _build_config(
                config,
                stream,
                core_config,
            )

        elif router_mode:
            config_result = _receive_config(
                socket,
                stream,
            )

        else:
            config_result = _receive_config_request(
                stream,
            )

        if config_result is None:
            print("config_result was None", flush=True)
            return

        vera_source, bases, scale_name, mappings = config_result
        stream.source = vera_source

        _receive_states(
            socket,
            stream,
            vera_source,
            bases,
            scale_name,
            pub_mode=pub_mode,
            mappings=mappings,
        )

    except Exception as exc:
        stream.error = exc

        if stream.queue is not None:
            stream.queue.update(
                {
                    f"{stream.stream_id}_error": f"{type(exc).__name__}: {exc}",
                }
            )

    finally:
        print("closing stream socket", flush=True)
        socket.close()
        context.term()
