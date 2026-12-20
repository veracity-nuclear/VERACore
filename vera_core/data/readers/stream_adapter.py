"""
A stream adapter connects VeraCore to one kind of live backend. It is a
StreamAdapter subclass registered under the ``vera_core.adapters`` entry-point
group. The entry-point name identifies it in saved sessions, so keep it stable:

    [project.entry-points."vera_core.adapters"]
    my_twin = "my_package.adapter:MyAdapter"

Smallest useful adapter:

    class MyAdapter(StreamAdapter):
        label = "My twin"
        units = {"power": "W"}

        @contextmanager
        def session(self, endpoint, stopping):
            core = {"core_map": [[1, 2]], "core_sym": 1, "npin": 1, "axial_mesh": [0.0, 10.0]}
            yield core, self._states(endpoint, stopping)

        def _states(self, endpoint, stopping):
            while not stopping.wait(0.1):
                yield StreamState(
                    scalars={"time_us": time.time_ns() // 1000, "power": 1.0},
                    fields={"pin_powers": np.ones((1, 1, 1, 2))},
                )
"""

import threading
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Protocol

import numpy as np

__all__ = ["Field", "StreamAdapter", "StreamEndpoint", "StreamState"]


@dataclass(frozen=True)
class StreamEndpoint:
    """Where the user asked to connect."""

    host: str
    port: int
    request_host: str
    request_port: int


class Field(Protocol):
    """A dataset's values: a NumPy array, or an object that computes them when read.

    VeraCore keeps every state in its window, so a large field should hold only
    what it needs to compute its values. Reading a field must be thread-safe and
    always give the same values.
    """

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape, without computing the values."""

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        """Every value."""

    def __getitem__(self, index: tuple[int, ...]) -> float:
        """One value. Time plots read one point from every state."""


@dataclass(frozen=True)
class StreamState:
    """One state."""

    scalars: Mapping[str, float]
    """Include time_us (Unix microseconds) to get a time axis."""
    fields: Mapping[str, Field] = field(default_factory=dict)
    """Listed in VeraCore only when their shape matches the core."""
    forecasts: Mapping[str, np.ndarray] = field(default_factory=dict)
    """Scalar name -> (n, 2) array of seconds ahead, value."""


class StreamAdapter(ABC):
    """One connection. A new instance is made for every connect.

    session() runs on the stream's receiver thread. send_request() may be called
    from other threads while it runs.
    """

    label: ClassVar[str] = ""
    """Name in the connect dialog; the entry-point name when empty."""
    units: Mapping[str, str] = {}
    """Dataset name -> unit."""
    supported_actions: frozenset[str] = frozenset()
    """Actions send_request() accepts."""

    def __init__(self, config_path: Path | None = None):
        """config_path is the file picked in the connect dialog, if any. Raise
        ValueError or OSError when it is required or unusable."""
        self.config_path = config_path

    @staticmethod
    def default_request_port(port: int) -> int:
        """The request port when the user leaves it blank."""
        return port

    @property
    def display_label(self) -> str:
        """Short text identifying the connected model, read after the first state."""
        return self.label

    @abstractmethod
    def session(
        self, endpoint: StreamEndpoint, stopping: threading.Event
    ) -> AbstractContextManager[tuple[Mapping[str, object], Iterable[StreamState]]]:
        """Connect, and yield the core and an iterable of states.

        The core holds what stays fixed: CORE datasets by name, as in a VERA
        file (core_map, axial_mesh, npin, ...).

        The iterable must check `stopping` at least every second or so. It ends
        when the stream ends. An exception is reported to the user.
        """

    def send_request(
        self, endpoint: StreamEndpoint, action: str, values: dict, timeout_ms: int
    ) -> dict:
        """Send one of supported_actions and return the reply. Raise on failure."""
        raise NotImplementedError
