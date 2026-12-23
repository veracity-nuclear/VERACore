import h5py
import numpy as np

from ..dtypes import VeraDataset, VeraDtype
from ..model import DatasetSource, VeraDataSource, VeraOutCore, VeraOutState


def _get_units(h5_ref: h5py.Dataset):
    units = "Unitless"
    if "physical_units" in h5_ref.attrs:
        units = h5_ref.attrs["physical_units"]
    elif "units" in h5_ref.attrs:
        units = h5_ref.attrs["units"]
    if isinstance(units, np.ndarray):
        units = units.item() if units.size == 1 else units.tolist()[0]
    if isinstance(units, bytes):
        units = units.decode()
    return str(units)


def _search_for_datasets(group: h5py.Group) -> dict[str, tuple[int, ...]]:
    datasets = {}

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            datasets[name] = (1,) if obj.shape == () else tuple(obj.shape)

    group.visititems(visit)
    return datasets


class H5DatasetSource(DatasetSource):
    def __init__(
        self, file: h5py.File, dir: str, dataset_dtyes: dict[tuple, VeraDtype] | None = None
    ):
        self._f = file
        self._dir = dir
        if dir not in self._f:
            raise ValueError(f"'{dir}' is not a group in the file:", file.filename)
        group = self._f[dir]
        if not isinstance(group, h5py.Group):
            raise ValueError(f"The directory {dir} is not a group in h5 file {file.filename}")
        datasets = _search_for_datasets(group)
        self._names = list(datasets)
        self._shapes = datasets
        self._dataset_dtypes = dataset_dtyes or {}

    @property
    def provenance(self):
        return self._f.filename

    def names(self):
        return self._names

    def _get_h5dataset_ref(self, name: str) -> h5py.Dataset | None:
        p = f"{self._dir}/{name}"
        if p in self._f:
            h5_ref = self._f[p]
        elif name in self._f:
            h5_ref = self._f[name]
        else:
            return None
        if not isinstance(h5_ref, h5py.Dataset):
            return None
        return h5_ref

    def _is_flat_assembly(self, raw_shape: tuple[int, ...] | None) -> bool:
        """2D assembly data stored as (nax, nass); exposed as (1, nax, nass)."""
        return (
            raw_shape is not None
            and len(raw_shape) == 2
            and self._dataset_dtypes.get(raw_shape) == VeraDtype.ASSEMBLY
        )

    def sample(self, name: str, indices):
        h5_ref = self._get_h5dataset_ref(name)
        if h5_ref is None:
            return None
        if h5_ref.shape == ():
            return h5_ref[()]
        if self._is_flat_assembly(h5_ref.shape):
            indices = indices[1:]
        return h5_ref[indices]

    def _raw_shape(self, name):
        if name in self._shapes:
            return self._shapes[name]
        h5_ref = self._get_h5dataset_ref(name)
        if h5_ref is None:
            return None
        if h5_ref.shape == ():
            return (1,)
        return tuple(h5_ref.shape)

    def shape(self, name):
        raw = self._raw_shape(name)
        return (1, *raw) if self._is_flat_assembly(raw) else raw

    def load(self, name):
        h5_ref = self._get_h5dataset_ref(name)

        if h5_ref is None:
            return None
        units = _get_units(h5_ref)
        raw = h5_ref[()]
        shape = np.shape(raw)
        dtype = self._dataset_dtypes.get(shape, VeraDtype.UNKNOWN)
        arr = raw if isinstance(raw, np.ndarray) else np.array([raw])
        if self._is_flat_assembly(shape):
            arr = arr[np.newaxis, ...]
        return VeraDataset(arr, dtype, name, units)


def open_vera_file_data_source(
    file_path: str, core_overrides: dict | None = None, active_state_idx: int = 0
) -> VeraDataSource:
    file = h5py.File(file_path, "r", locking=False)
    core_dataset_src = H5DatasetSource(file, "CORE")
    core = VeraOutCore(core_dataset_src, overrides=core_overrides)
    state_keys = [key for key in file if key.startswith("STATE_")]
    indices = [(key, int(key.split("_")[1])) for key in state_keys]
    sorted_indices = sorted(indices, key=lambda i: i[1])

    dataset_source = H5DatasetSource
    states = [
        VeraOutState(
            dataset_source(file=file, dir=state_dir, dataset_dtyes=core.shape_to_dtype), idx, core
        )
        for state_dir, idx in sorted_indices
    ]
    close_callback = file.close
    vs = VeraDataSource(
        core=core,
        states=states,
        active_state_idx=active_state_idx,
        provenance=file_path,
        filename=file_path,
        close_callback=close_callback,
    )
    return vs
