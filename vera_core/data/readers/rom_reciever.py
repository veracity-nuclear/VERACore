"""VeraCore ROM stream using the explicitly selected NETL TRIGA adapter."""

import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vera_core.data.dtypes import VeraDataset, VeraDtype
from vera_core.data.model import DatasetSource, VeraDataSource, VeraOutCore, VeraOutState
from vera_core.data.readers.mock import DictDatasetSource
from vera_core.data.readers.netl_triga_adapter import UNITS, NetlTrigaAdapter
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
        self._basis_map = {}
        for basis in bases:
            token = basis.new_token()
            self._basis_map.update({name: (basis, token) for name in basis.names()})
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
    """One live ROM connection. All wire protocol details live in its adapter."""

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
        if config_path is None:
            raise ValueError("NETL TRIGA requires a local ROM catalog JSON")
        self.port = port
        self.stream_id = generate_stream_identifier(stream_id)
        self.queue = queue
        self.host = host
        self.request_host = request_host or host
        self.request_port = port + 1 if request_port is None else request_port
        self.window = window or StreamWindow()
        self.pending: deque[VeraOutState] = deque(maxlen=self.window.max_states)
        self.source: VeraDataSource | None = None
        self.error: Exception | None = None
        self.adapter = NetlTrigaAdapter(Path(config_path))
        self._stop_signal = threading.Event()
        self._thread = threading.Thread(target=_data_receiver, args=(self,), daemon=True)

    @property
    def metadata(self) -> dict | None:
        return self.adapter.metadata

    @property
    def display_label(self) -> str:
        return self.adapter.display_label

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop_signal.set()

    def drain(self) -> int:
        """Move pending states into the source and trim its retention window."""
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

    @property
    def flux_locations(self) -> list[str]:
        """Positions whose thermal flux the twin can plan for."""
        return self.adapter.flux_locations

    @property
    def supported_actions(self) -> frozenset[str]:
        return self.adapter.supported_actions

    def send_request(
        self,
        action: str,
        values: dict | None = None,
        timeout_ms: int = 3000,
    ) -> dict:
        if self.source is None or not self.is_alive:
            raise RuntimeError("Stream is not connected.")

        if action not in self.supported_actions:
            raise ValueError(f"Unsupported stream action: {action}")

        return self.adapter.send_request(
            host=self.request_host,
            port=self.request_port,
            action=action,
            values=values,
            timeout_ms=timeout_ms,
        )


def _build_source(stream: RomStream, loaded):
    config = loaded.config
    rom = config["rom"]
    bases = [
        RomBasis(
            basis_matrix=loaded.matrices["U_map"],
            full_state_shape=tuple(rom["full_state_shape"]),
            derived_datasets=rom["full_state_datasets"],
        ),
        RomBasis(
            basis_matrix=loaded.matrices["computational_U_map"],
            full_state_shape=tuple(rom["computational_full_state_shape"]),
            derived_datasets=rom["computational_full_state_datasets"],
        ),
    ]
    core = VeraOutCore(
        dataset_source=DictDatasetSource(
            {
                key: np.array(value) if isinstance(value, list) else value
                for key, value in config["core"].items()
            }
        )
    )
    source = VeraDataSource(
        core=core,
        states=[DUMMY_STATE],
        provenance=f"stream from {stream.host}:{stream.port}",
        close_callback=stream.close,
        state_caching=False,
    )
    return source, bases


def _data_receiver(stream: RomStream):
    try:
        with stream.adapter.session(
            stream.host,
            stream.port,
            stream.request_host,
            stream.request_port,
            stream._stop_signal,
        ) as (loaded, states):
            if stream._stop_signal.is_set():
                return
            source, bases = _build_source(stream, loaded)
            stream.source = source
            for idx, state in enumerate(states, start=1):
                ds = LiveRomDatasetSource(
                    scalars=state.scalars,
                    reduced_state=state.reduced_state,
                    bases=bases,
                    scale=state.scale,
                    provenance=f"rom stream {stream.stream_id}",
                    dataset_dtypes=source.core.shape_to_dtype,
                    forecasts=state.forecasts,
                    arrays=state.arrays,
                    units=UNITS,
                )
                stream.pending.append(VeraOutState(source=ds, idx=idx, core=source.core))
                if stream.queue is not None:
                    if idx == 1:
                        stream.queue.update({stream.stream_id: True})
                    if (idx - 1) % 3 == 0:
                        stream.queue.update({f"{stream.stream_id}_state_count": idx})
    except Exception as exc:
        stream.error = exc
        if stream.queue is not None:
            stream.queue.update({f"{stream.stream_id}_error": f"{type(exc).__name__}: {exc}"})
