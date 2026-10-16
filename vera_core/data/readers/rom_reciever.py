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
        reduced_state: np.ndarray,
        bases: RomBasis | list[RomBasis],
        scale: float = 1.0,
        provenance: str = "<rom>",
        dataset_dtypes: dict[tuple, VeraDtype] | None = None,
        units: dict[str, str] | None = None,
        forecasts: dict | None = None,
    ):
        self._scalars = {k: np.float64(v) for k, v in scalars.items()}
        self._forecasts = forecasts or {}
        self._reduced_state = np.asarray(reduced_state, dtype=np.float64)

        if isinstance(bases, RomBasis):
            bases = [bases]
        self._basis_map = {
            name: (basis, basis.new_token()) for basis in bases for name in basis.names()
        }
        self._names = [*self._scalars, *sorted(self._basis_map)]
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
        basis = self._basis_map.get(name, None)
        return basis[0].shape(name) if basis is not None else None

    def sample(self, name: str, indices):
        """One element of a ROM field, or None when the caller must use load().

        Optional fast path for consumers that read a single point across many
        states. Returns None for scalars, unknown names and partial indices,
        which the caller should treat as "not applicable" rather than "missing".
        """
        if name in self._scalars:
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
        else:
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
    ):
        self.port = port
        self.stream_id = generate_stream_identifier(stream_id)
        self.queue = queue
        self.host = host
        self.window = window or StreamWindow()
        self.pending: deque[VeraOutState] = deque(maxlen=self.window.max_states)

        self.source: VeraDataSource | None = None
        self.error: Exception | None = None

        self._stop_signal = threading.Event()
        self._request_port = request_port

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
    ) -> dict:
        """Send a request to the ROM server and wait for its response."""
        ctx = zmq.Context.instance()

        if self._request_port is None:
            sock = ctx.socket(zmq.DEALER)
            port = self.port
        else:
            sock = ctx.socket(zmq.REQ)
            port = self._request_port

        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(f"tcp://{self.host}:{port}")

        try:
            if self._request_port is None:
                sock.send_multipart(
                    [
                        b"REQUEST",
                        topic_action,
                        msgpack.packb(
                            request,
                            default=msgpack_numpy.encode,
                            use_bin_type=True,
                        ),
                    ]
                )
            else:
                sock.send_json(
                    {
                        **request,
                        "action": topic_action.decode(),
                    }
                )

            if not sock.poll(timeout=timeout_ms):
                return {"status": "error", "message": "request timed out"}

            if self._request_port is None:
                message_type, payload = sock.recv_multipart()

                if message_type != b"RESPONSE":
                    return {
                        "status": "error",
                        "message": f"unexpected reply {message_type!r}",
                    }

                return msgpack.unpackb(
                    payload,
                    object_hook=msgpack_numpy.decode,
                    raw=False,
                )

            return sock.recv_json()

        finally:
            sock.close()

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


def _build_config(config, stream: RomStream):
    rom = config["rom"]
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
        provenance=f"stream from port {stream.port}",
        close_callback=stream.close,
        state_caching=False,
    )
    scale_name = rom["scale_name"]
    return vera_source, bases, scale_name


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
    bases: list[RomBasis],
    scale_name: str,
):
    """Receive and append live ROM states."""
    has_received_state = False
    idx = 0
    router_mode = stream._request_port is None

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

        ds_source = LiveRomDatasetSource(
            scalars=scalars,
            reduced_state=message["reduced_state"],
            bases=bases,
            scale=scalars[scale_name],
            provenance=f"rom stream {stream.stream_id}",
            dataset_dtypes=core.shape_to_dtype,
            forecasts=forecasts,
        )

        state = VeraOutState(
            source=ds_source,
            idx=idx + 1,
            core=core,
        )

        # The UI thread moves this into the source in drain().
        stream.pending.append(state)

        if stream.queue is not None and not has_received_state:
            has_received_state = True
            stream.queue.update({stream.stream_id: True})

        idx += 1

        if stream.queue is not None and (idx - 1) % 3 == 0:
            stream.queue.update({f"{stream.stream_id}_state_count": idx})

        if router_mode:
            socket.send(b"READY")


def _data_receiver(stream: RomStream, config=None):
    context = zmq.Context()
    router_mode = stream._request_port is None

    if router_mode:
        socket = context.socket(zmq.DEALER)
    else:
        socket = context.socket(zmq.SUB)
        socket.setsockopt(zmq.SUBSCRIBE, b"")

    socket.setsockopt(zmq.RCVTIMEO, 200)
    socket.connect(f"tcp://{stream.host}:{stream.port}")

    try:
        if router_mode:
            socket.send(b"HELLO")

        if config is not None:
            config_result = _build_config(config, stream)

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
            return

        vera_source, bases, scale_name = config_result
        stream.source = vera_source

        _receive_states(
            socket,
            stream,
            vera_source,
            bases,
            scale_name,
        )

    except Exception as exc:
        stream.error = exc

        if stream.queue is not None:
            stream.queue.update({f"{stream.stream_id}_error": str(exc)})
    finally:
        socket.close()
        context.term()
