"""A live stream of states, read through a StreamAdapter."""

import threading
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from vera_core.data.dtypes import VeraDataset, VeraDtype
from vera_core.data.model import DatasetSource, VeraDataSource, VeraOutCore, VeraOutState
from vera_core.data.readers.mock import DictDatasetSource
from vera_core.data.readers.stream_adapter import StreamAdapter, StreamEndpoint, StreamState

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


class StreamDatasetSource(DatasetSource):
    """The datasets of one streamed state.

    Scalars report shape (1,) and unknown names return None, matching
    H5DatasetSource. A scalar shadows a field of the same name.
    """

    def __init__(
        self,
        state: StreamState,
        dataset_dtypes: Mapping[tuple, VeraDtype],
        units: Mapping[str, str],
        provenance: str,
    ):
        self._scalars = {k: np.float64(v) for k, v in state.scalars.items()}
        self._fields = state.fields
        self._forecasts = state.forecasts
        self._dataset_dtypes = dataset_dtypes
        self._units = units
        self._provenance = provenance

    @property
    def provenance(self) -> str:
        return self._provenance

    def names(self) -> list[str]:
        return list(dict.fromkeys([*self._scalars, *self._fields]))

    def shape(self, name: str) -> tuple[int, ...] | None:
        if name in self._scalars:
            return (1,)
        field = self._fields.get(name)
        return None if field is None else tuple(field.shape)

    def sample(self, name: str, indices):
        """One element of a computed field, or None when the caller must use load()."""
        field = None if name in self._scalars else self._fields.get(name)
        if field is None or isinstance(field, np.ndarray) or len(indices) != len(field.shape):
            return None
        return float(field[indices])

    def load(self, name: str) -> VeraDataset | None:
        shape = self.shape(name)
        if shape is None:
            return None
        if name in self._scalars:
            array = np.array([self._scalars[name]])
        else:
            array = np.asarray(self._fields[name])
        dtype = self._dataset_dtypes.get(shape, VeraDtype.UNKNOWN)
        return VeraDataset(array, dtype, name, self._units.get(name, "unitless"))

    def forecasts(self, name: str):
        if name not in self._forecasts or "time_us" not in self._scalars:
            return None
        return self._scalars["time_us"], self._forecasts[name]


class DataStream:
    """One live connection. All wire protocol details live in its adapter."""

    def __init__(
        self,
        adapter: StreamAdapter,
        port: int,
        stream_id: str,
        host: str = "127.0.0.1",
        queue=None,
        request_port: int | None = None,
        window: StreamWindow | None = None,
        request_host: str | None = None,
    ):
        self.adapter = adapter
        self.endpoint = StreamEndpoint(
            host=host,
            port=port,
            request_host=request_host or host,
            request_port=adapter.default_request_port(port)
            if request_port is None
            else request_port,
        )
        self.stream_id = generate_stream_identifier(stream_id)
        self.queue = queue
        self.window = window or StreamWindow()
        self.pending: deque[VeraOutState] = deque(maxlen=self.window.max_states)
        self.source: VeraDataSource | None = None
        self.error: Exception | None = None
        self._stop_signal = threading.Event()
        self._thread = threading.Thread(target=_data_receiver, args=(self,), daemon=True)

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

        return self.adapter.send_request(self.endpoint, action, values or {}, timeout_ms)


def _build_source(stream: DataStream, core_datasets: Mapping[str, object]) -> VeraDataSource:
    core = VeraOutCore(
        dataset_source=DictDatasetSource(
            {
                key: np.array(value) if isinstance(value, list) else value
                for key, value in core_datasets.items()
            }
        )
    )
    return VeraDataSource(
        core=core,
        states=[DUMMY_STATE],
        provenance=f"stream from {stream.endpoint.host}:{stream.endpoint.port}",
        close_callback=stream.close,
        state_caching=False,
    )


def _data_receiver(stream: DataStream):
    try:
        with stream.adapter.session(stream.endpoint, stream._stop_signal) as (
            core_datasets,
            states,
        ):
            if stream._stop_signal.is_set():
                return
            source = _build_source(stream, core_datasets)
            stream.source = source
            for idx, state in enumerate(states, start=1):
                ds = StreamDatasetSource(
                    state,
                    dataset_dtypes=source.core.shape_to_dtype,
                    units=stream.adapter.units,
                    provenance=f"stream {stream.stream_id}",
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
