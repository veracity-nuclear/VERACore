"""Adapter for NETL TRIGA TwinHost, protocol version 1.

The server publishes MessagePack state envelopes; describe identifies the ROM.
All geometry and projected basis matrices are loaded from a local corral. The
server's reduced model (the "rom" request) identifies that basis and supplies
the fuel element labels, power rows and temperature planes.
"""

import io
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import msgpack
import msgpack_numpy
import numpy as np
import zmq

THERMAL_POINT = "point::thermal_"  # reduced model key prefix, then the location
PIN_MAP = "pins"  # the twin's pin map in its reduced model
# Array in the reduced model that identifies each kind of basis.
FINGERPRINT_KEYS = {"dmdc": "a", "quasi-static": "z_ref"}
# A temperature plane belongs to a mesh layer within this distance, as in the twin.
PLANE_TOLERANCE_CM = 0.5
FORECAST_TIME_KEY = "ekf_forecast_t"
# Series -> the message key of the forecast that continues it.
FORECASTS = {
    "ekf_power": "ekf_forecast_power",
    "ekf_indication": "ekf_forecast_indication",
    "ekf_fuel_temp_tc": "ekf_forecast_fuel_temp_tc",
    "pin_peak_temp": "pin_forecast_peak",
    "tc_TC1_model": "tc_forecast_TC1",
    "tc_TC2_model": "tc_forecast_TC2",
}

UNITS = {
    "Pin Power": "kW",
    "Fuel Temp Profile": "C",
    "Fuel Temp TC": "C",
    "pin_peak_temp": "C",
    "tc_TC1_model": "C",
    "tc_TC2_model": "C",
    "pool_temp_K": "K",
    "fuel_temp": "K",
    "fuel_temp_tc": "K",
    "ekf_fuel_temp": "K",
    "ekf_fuel_temp_tc": "K",
    "power": "W",
    "field_power": "W",
    "ekf_power": "W",
    "sample_activity_ci": "Ci",
}


@dataclass(frozen=True)
class RomSelection:
    kind: str
    config: int


@dataclass(frozen=True)
class LoadedRom:
    selection: RomSelection
    config: dict
    matrices: dict[str, np.ndarray]
    rank: int
    scale_name: str
    basis_path: Path


@dataclass(frozen=True)
class PinModel:
    """The twin's fuel elements, and where they go in VeraCore's core map."""

    rows: np.ndarray  # (elements, rank) power rows, twin order
    order: np.ndarray  # (core pins,) twin element index of each core pin
    n_fuelled: int
    field_planes: np.ndarray  # temperature planes that lie on the mesh
    layers: np.ndarray  # mesh layer of each of those planes
    n_layers: int

    def powers(self, reduced: np.ndarray, power_w: float) -> dict[str, np.ndarray]:
        """Element powers as the twin computes them, in core map order."""
        integrals = np.clip(self.rows @ reduced, 0.0, None)
        total = integrals.sum()
        shares = integrals / total if total > 0 else np.zeros_like(integrals)
        return {
            "Pin Power": (shares * power_w / 1e3)[self.order],
            "Pin Relative Power": (shares * self.n_fuelled)[self.order],
        }

    def profile(self, field: np.ndarray) -> np.ndarray:
        """(planes, elements, radial) to (radial, 1, 1, 1, layers, core pins).

        Layers without a temperature plane are NaN.
        """
        out = np.full((field.shape[2], 1, 1, 1, self.n_layers, len(self.order)), np.nan)
        selected = field[self.field_planes][:, self.order]
        out[:, 0, 0, 0, self.layers] = selected.transpose(2, 0, 1)
        return out


@dataclass(frozen=True)
class StreamState:
    scalars: dict
    reduced_state: np.ndarray
    scale: float
    arrays: dict[str, np.ndarray]
    forecasts: dict


def select_rom(metadata: dict) -> RomSelection:
    """Resolve the server's ROM without guessing from state dimensions."""
    if metadata.get("version") != 1:
        raise ValueError(f"Unsupported NETL protocol: {metadata.get('version')!r}")
    if metadata.get("ended"):
        raise RuntimeError("The NETL twin session has ended")
    if metadata.get("rom") is not True:
        raise ValueError("The NETL twin has no active ROM")

    kind = metadata["rom_kind"]
    if kind not in ("dmdc", "quasi-static"):
        raise ValueError(f"Unsupported ROM kind: {kind!r}")

    argv = metadata["argv"]
    if not isinstance(argv, list) or not all(isinstance(arg, str) for arg in argv):
        raise ValueError("Expected argv to be a list of strings")

    config = 0  # documented server default, omitted from describe argv
    for i, arg in enumerate(argv):
        if arg == "--core-config":
            if i + 1 >= len(argv):
                raise ValueError("Missing --core-config value")
            config = int(argv[i + 1])
        elif arg.startswith("--core-config="):
            config = int(arg.split("=", 1)[1])
    if not 0 <= config <= 9:
        raise ValueError(f"Unsupported NETL core configuration: {config}")
    return RomSelection(kind, config)


def load_rom(config_path: Path, metadata: dict) -> LoadedRom:
    """Read only the selected model's NPZ, preserving its stored float dtype."""
    selection = select_rom(metadata)
    config_path = Path(config_path).resolve()
    with config_path.open(encoding="utf-8") as file:
        catalog = json.load(file)

    try:
        config = catalog[selection.kind][str(selection.config)]
    except KeyError as exc:
        raise ValueError(
            f"No local ROM for {selection.kind}, configuration {selection.config} in {config_path}"
        ) from exc

    rom = config["rom"]
    if config.get("protocol_version") != 1 or rom.get("kind") != selection.kind:
        raise ValueError("Local ROM configuration does not match NETL metadata")
    rank = int(rom["rank"])
    if rank <= 0:
        raise ValueError("ROM rank must be positive")

    basis_path = config_path.parent / rom["basis_path"]
    matrices = {}
    with np.load(basis_path, allow_pickle=False) as file:
        for key, shape_key in (
            ("U_map", "full_state_shape"),
            ("computational_U_map", "computational_full_state_shape"),
        ):
            matrix = file[key]
            shape = tuple(int(n) for n in rom[shape_key])
            if not shape or any(n <= 0 for n in shape):
                raise ValueError(f"Invalid {shape_key}: {shape}")
            expected = (int(np.prod(shape)), rank)
            if matrix.shape != expected or matrix.dtype.kind != "f":
                raise ValueError(
                    f"{key}: expected floating-point matrix {expected}, "
                    f"got {matrix.shape} ({matrix.dtype})"
                )
            matrix = np.ascontiguousarray(matrix)
            matrix.flags.writeable = False
            matrices[key] = matrix

    # Match the reference twin's flux views rather than the open-loop power.
    # The exported bases already contain the model-specific normalization.
    ekf = metadata["ekf"]
    if not isinstance(ekf, bool):
        raise ValueError("Expected boolean EKF metadata")
    scale_name = "ekf_power" if ekf else "field_power"
    return LoadedRom(selection, config, matrices, rank, scale_name, basis_path)


def basis_verified(reduced, loaded: LoadedRom) -> bool:
    """Compare the twin's model with the one the local basis was exported from.

    False when the catalog predates fingerprints. Raises on a mismatch.
    """
    expected = loaded.config["rom"].get("fingerprint")
    if expected is None:
        return False
    expected = np.asarray(expected, dtype=float)
    actual = reduced[FINGERPRINT_KEYS[loaded.selection.kind]]
    if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=1e-6, atol=0):
        raise ValueError(
            f"{loaded.basis_path.name} was exported from a different ROM than the twin "
            "is running. Export the basis again."
        )
    return True


def load_pin_model(reduced, core: dict) -> PinModel:
    """Match the twin's fuel elements and planes to the VeraCore core."""
    labels = [str(label) for label in reduced[f"pinlabels::{PIN_MAP}"]]
    position = {label: i for i, label in enumerate(labels)}
    missing = [name for name in core["pin_names"] if name not in position]
    if missing:
        raise ValueError(f"Core pins missing from the twin's fuel elements: {missing}")

    mesh = np.asarray(core["axial_mesh"], dtype=float)
    midpoints = (mesh[:-1] + mesh[1:]) / 2
    distance = np.abs(reduced[f"pinz::{PIN_MAP}"][:, None] - midpoints)
    layers = distance.argmin(axis=1)
    # The thermocouple plane lies between mesh midpoints and has no layer.
    field_planes = np.flatnonzero(distance.min(axis=1) <= PLANE_TOLERANCE_CM)
    layers = layers[field_planes]
    if len(np.unique(layers)) != len(layers):
        raise ValueError("Two temperature planes fall in the same axial layer")

    return PinModel(
        rows=reduced[f"pinrows::{PIN_MAP}"],
        order=np.array([position[name] for name in core["pin_names"]]),
        n_fuelled=int(np.count_nonzero(reduced[f"pinvol::{PIN_MAP}"] > 0)),
        field_planes=field_planes,
        layers=layers,
        n_layers=len(midpoints),
    )


class NetlTrigaAdapter:
    """One session: metadata handshake, local basis selection and PUB decoding."""

    def __init__(self, config_path, timeout_ms: int = 5000):
        self.config_path = Path(config_path)
        self.timeout_ms = timeout_ms
        self.metadata: dict | None = None
        self.rom: LoadedRom | None = None
        self.pins: PinModel | None = None
        self.flux_locations: list[str] = []
        self.verified = False
        self._warned_radial = False
        self._last_seq: int | None = None
        self._arrays: dict[str, np.ndarray] = {}

    def connect(self, host, request_port) -> LoadedRom:
        metadata = self._request(host, request_port, {"cmd": "describe"})

        if not isinstance(metadata, dict):
            raise ValueError("Invalid describe response")
        rom = load_rom(self.config_path, metadata)
        model = self._request(host, request_port, {"cmd": "rom"})
        with np.load(io.BytesIO(model), allow_pickle=False) as reduced:
            self.verified = basis_verified(reduced, rom)
            self.pins = load_pin_model(reduced, rom.config["core"])
            self.flux_locations = [
                key.removeprefix(THERMAL_POINT)
                for key in reduced.files
                if key.startswith(THERMAL_POINT)
            ]
        self.metadata = metadata
        self.rom = rom
        self._last_seq = None
        self._arrays.clear()
        return rom

    @contextmanager
    def session(self, host, port, request_host, request_port, stopping):
        """Own the subscription socket in the receiver thread."""
        with zmq.Context() as context:
            loaded = self.connect(request_host, request_port)
            with context.socket(zmq.SUB) as socket:
                socket.setsockopt(zmq.LINGER, 0)
                socket.setsockopt(zmq.SUBSCRIBE, b"")
                socket.setsockopt(zmq.RCVTIMEO, 200)
                socket.connect(f"tcp://{host}:{port}")
                yield loaded, self._states(socket, stopping)

    def _states(self, socket, stopping):
        while not stopping.is_set():
            try:
                frames = socket.recv_multipart()
            except zmq.Again:
                continue
            state = self.decode(frames)
            if state is None:
                return
            yield state

    def decode(self, frames: list[bytes]) -> StreamState | None:
        """Decode one NETL publication. None is the explicit end-of-stream."""
        if self.rom is None:
            raise RuntimeError("Adapter has not completed its metadata handshake")
        if len(frames) != 2 or frames[0] != b"":
            raise ValueError("Expected NETL's empty-topic, two-frame publication")
        envelope = msgpack.unpackb(frames[1], raw=False, object_hook=msgpack_numpy.decode)
        if envelope.get("v") != 1:
            raise ValueError(f"Unsupported publication version: {envelope.get('v')!r}")
        seq = int(envelope["seq"])
        if self._last_seq is not None and seq <= self._last_seq:
            raise RuntimeError("NETL sequence restarted or repeated; reconnect to identify the ROM")
        self._last_seq = seq
        message = envelope["data"]
        if message.get("__end__"):
            return None

        reduced = np.asarray(message["dmd_state"], dtype=np.float64)
        if reduced.shape != (self.rom.rank,) or not np.isfinite(reduced).all():
            raise ValueError(
                f"Invalid reduced state: expected {self.rom.rank} finite coefficients, got {reduced.shape}"
            )
        scale = float(message[self.rom.scale_name])
        if not np.isfinite(scale):
            raise ValueError(f"Nonfinite ROM scale: {self.rom.scale_name}")

        scalars = {
            key: value.item() if isinstance(value, (np.ndarray, np.generic)) else value
            for key, value in message.items()
            if isinstance(value, (int, float, bool, np.number))
            or (isinstance(value, np.ndarray) and value.ndim == 0 and value.dtype.kind in "biuf")
        }
        scalars["TR"] = scalars["rod_TR"]
        scalars["RR"] = scalars["rod_RR"]
        scalars["S1"] = scalars["rod_S1"]
        scalars["S2"] = scalars["rod_S2"]
        if "sample_activity_ci" in scalars:
            scalars["activity"] = scalars["sample_activity_ci"]
        if "sample_goal_h" in scalars:
            scalars["time_to_goal"] = scalars["sample_goal_h"] * 3600.0
        # NETL time is the simulation/recording timestamp in Unix seconds.
        # Wall-clock publication timestamps are not correct during replay.
        scalars["time_us"] = round(float(message["time"]) * 1e6)

        # NETL sends larger arrays only when changed, so keep the last of each.
        if "pin_temp_field" in message:
            field = np.asarray(message["pin_temp_field"], dtype=float)
            self._arrays["Fuel Temp Profile"] = self.pins.profile(field)
            expected = self.rom.config["core"]["radial_modes"]
            if field.shape[2] != expected and not self._warned_radial:
                self._warned_radial = True
                print(
                    f"[Warning] Fuel Temp Profile is hidden: the twin sends {field.shape[2]} "
                    f"radial points but the catalog's radial_modes is {expected}"
                )
        if "pin_temps" in message:
            temps = np.asarray(message["pin_temps"], dtype=float)
            self._arrays["Fuel Temp TC"] = temps[self.pins.order]
        arrays = self._arrays | self.pins.powers(reduced, scale)

        # Keyed by the series each continues; (points, 2): seconds ahead, value.
        ahead = message.get(FORECAST_TIME_KEY)
        forecasts = (
            {}
            if ahead is None
            else {
                series: np.column_stack((ahead, message[key]))
                for series, key in FORECASTS.items()
                if key in message
            }
        )
        return StreamState(scalars, reduced, scale, arrays, forecasts)

    @property
    def display_label(self) -> str:
        selection = self.rom.selection

        kind = {
            "dmdc": "DMDc",
            "quasi-static": "QS",
        }.get(selection.kind, selection.kind)

        label = f"{kind} · Config {selection.config}"
        return label if self.verified else f"{label} · basis unverified"

    def _request(
        self,
        host: str,
        port: int,
        message: dict,
        timeout_ms: int | None = None,
    ):
        timeout = self.timeout_ms if timeout_ms is None else timeout_ms

        with zmq.Context.instance().socket(zmq.REQ) as socket:
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.SNDTIMEO, timeout)
            socket.setsockopt(zmq.RCVTIMEO, timeout)
            socket.connect(f"tcp://{host}:{port}")

            try:
                socket.send(msgpack.packb(message, use_bin_type=True))
                reply = msgpack.unpackb(socket.recv(), raw=False)
            except zmq.Again as exc:
                raise TimeoutError(f"Request timed out at {host}:{port}") from exc

        if isinstance(reply, dict) and reply.get("error"):
            raise RuntimeError(reply["error"])

        return reply

    @staticmethod
    def _build_action_message(action: str, values: dict) -> dict:
        """Translate the existing VeraCore sample form into NETL's model API."""
        if action == "plan_poll":
            return {
                "cmd": "plan_poll",
                "run": values.get("run"),
                "since": int(values.get("since", 0)),
            }
        if action == "plan_start":
            return {"cmd": "plan_start", "argv": list(values["argv"])}
        if action == "plan_stop":
            return {"cmd": "plan_stop"}
        if action == "remove_sample":
            return {"cmd": "act", "action": "clear_sample", "values": {}}
        if action != "insert_sample":
            raise ValueError(f"Unsupported action: {action}")

        # Accept the existing view's {name, data} wrapper or the form directly.
        data = values.get("data", values)
        if not isinstance(data, dict):
            raise ValueError("Expected sample form data")
        target = data["target_nuclide"]
        mass = float(data["initial_target_mass"])
        goal = data.get("desired_product_activity")
        if not isinstance(target, str) or not target.strip():
            raise ValueError("Missing target nuclide")
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError("Invalid sample mass")
        if goal is not None:
            goal = float(goal)
            if not np.isfinite(goal) or goal < 0:
                raise ValueError("Invalid activity goal")
        return {
            "cmd": "act",
            "action": "load_sample",
            "values": {
                "target": target,
                "mass": mass,
                "goal": 0.0 if goal is None else goal / 3.7e10,
            },
        }

    def send_request(
        self,
        host: str,
        port: int,
        action: str,
        values: dict | None = None,
        timeout_ms: int = 3000,
    ) -> dict:
        if action not in self.supported_actions:
            raise ValueError(f"Unsupported action: {action}")

        message = self._build_action_message(action, values or {})

        reply = self._request(
            host,
            port,
            message,
            timeout_ms=timeout_ms,
        )

        if action == "plan_poll":
            if (
                not isinstance(reply, dict)
                or not {"run", "running", "events", "last"} <= reply.keys()
            ):
                raise RuntimeError("Invalid planner polling response")
            return reply
        if action == "plan_start":
            if not isinstance(reply, dict) or "run" not in reply:
                raise RuntimeError("Invalid planner start response")
            return reply
        if action == "plan_stop":  # ok is False when no plan was running
            return reply

        if not isinstance(reply, dict) or reply.get("ok") is not True:
            raise RuntimeError("Invalid or unsuccessful response from NETL twin")

        return reply

    @property
    def supported_actions(self) -> frozenset[str]:
        return frozenset(
            {
                "insert_sample",
                "remove_sample",
                "plan_start",
                "plan_poll",
                "plan_stop",
            }
        )
