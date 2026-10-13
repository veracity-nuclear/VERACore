import threading
from collections import OrderedDict

import numpy as np


def _selection(info: dict[str, int | None]) -> tuple[int, int] | None:
    """(axis, index) a derived dataset takes from the full state, or None for all of it."""
    axis, idx = info.get("full_state_axis"), info.get("full_state_idx")
    return None if axis is None or idx is None else (int(axis), int(idx))


def _drop_axis(shape: tuple[int, ...], selection: tuple[int, int] | None) -> tuple[int, ...]:
    if selection is None:
        return shape
    axis, _ = selection
    return shape[:axis] + shape[axis + 1 :]


class RomBasis:
    """Projection basis shared by every state of a dataset source that contains reduced states to be mapped to full state."""

    def __init__(
        self,
        basis_matrix: np.ndarray,
        full_state_shape: tuple[int, ...],
        derived_datasets: dict[str, dict[str, int | None]],
        cache_size: int | None = None,
    ):
        self._full_state_shape = tuple(int(n) for n in full_state_shape)
        expected_rows = int(np.prod(self._full_state_shape))
        if basis_matrix.ndim != 2 or basis_matrix.shape[0] != expected_rows:
            raise ValueError(
                f"Basis has shape {basis_matrix.shape}, but full_state_shape "
                f"{self._full_state_shape} requires {expected_rows} rows"
            )
        self._flat_basis = basis_matrix
        self._selections = {name: _selection(info) for name, info in derived_datasets.items()}
        self._shapes = {
            name: _drop_axis(self._full_state_shape, sel) for name, sel in self._selections.items()
        }
        self._names = list(derived_datasets)
        self._sub_bases: dict[str, np.ndarray] = {}
        self._cache: OrderedDict = OrderedDict()
        self._cache_size = cache_size if cache_size is not None else max(len(self._names), 1)
        self._lock = threading.Lock()
        self._next_token = 0

    def names(self) -> list[str]:
        return self._names

    def shape(self, name: str) -> tuple[int, ...] | None:
        """Shape of the expanded dataset, without expanding it."""
        return self._shapes.get(name)

    def new_token(self) -> int:
        """Cache identity for one state. Not reused, so entries cannot collide."""
        with self._lock:
            token = self._next_token
            self._next_token += 1
        return token

    def flat_index(self, name: str, indices) -> int | None:
        """Row of the full-state basis addressed by derived-dataset indices."""
        shape = self.shape(name)
        if shape is None:
            return None
        idx = indices if isinstance(indices, tuple) else (indices,)
        if len(idx) != len(shape):
            return None
        sel = self._selections[name]
        if sel is not None:
            axis, dataset_idx = sel
            idx = idx[:axis] + (dataset_idx,) + idx[axis:]
        try:
            return int(np.ravel_multi_index(idx, self._full_state_shape))
        except (ValueError, TypeError):
            return None

    def sample(self, name: str, flat_index: int, reduced_state, scale: float) -> float:
        """One element of the expansion, a dot product against one row."""
        return float(self._flat_basis[flat_index] @ reduced_state) * scale

    def _sub_basis(self, name: str) -> np.ndarray:
        sub = self._sub_bases.get(name)
        if sub is not None:
            return sub
        sel = self._selections[name]
        if sel is None:
            sub = self._flat_basis
        else:
            axis, idx = sel
            n_modes = self._flat_basis.shape[1]
            full = self._flat_basis.reshape(*self._full_state_shape, n_modes)
            view = full[(slice(None),) * axis + (idx,)]
            sub = np.ascontiguousarray(view).reshape(-1, n_modes)
        with self._lock:
            return self._sub_bases.setdefault(name, sub)

    def expand(self, token: int, name: str, reduced_state, scale: float) -> np.ndarray:
        key = (token, name)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        sub = self._sub_basis(name)
        coeffs = (np.asarray(reduced_state) * scale).astype(sub.dtype, copy=False)
        array = (sub @ coeffs).reshape(self._shapes[name])
        array.flags.writeable = False
        with self._lock:
            self._cache[key] = array
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return array
