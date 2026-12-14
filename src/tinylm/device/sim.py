"""Simulator adapter: same safety protocol, no hardware to protect."""

from __future__ import annotations

from pathlib import Path

from ..sim import SimDevice, build_device
from .base import BackupResult, DeviceAdapter, DeviceInfo, RestoreResult, UploadResult


class SimAdapter(DeviceAdapter):
    family = "sim"
    simulated = True

    def __init__(
        self,
        board_id: str = "sim",
        dry_run: bool = False,
        port: str | None = None,
        headers_dir: str | Path | None = None,
        binary: str | Path | None = None,
    ) -> None:
        super().__init__(board_id="sim", dry_run=dry_run, port=port)
        self.headers_dir = Path(headers_dir) if headers_dir else None
        self.binary = Path(binary) if binary else None
        self._device: SimDevice | None = None

    def detect(self) -> list[DeviceInfo]:
        return [self.identify()]

    def identify(self, port: str | None = None) -> DeviceInfo:
        return DeviceInfo(
            board_id="sim",
            port=None,
            name="Virtual device (host build of firmware/common)",
            family="sim",
            fqbn="sim:host:tinylm",
            notes=["SIMULATED: timings are host timings and never paper numbers"],
        )

    def serial_params(self) -> dict:
        return {"baud": 115200, "reset": "none", "timeout_s": 3.0}

    def device(self) -> SimDevice:
        if self._device is None:
            if self.headers_dir is None:
                raise ValueError("SimAdapter needs the generated headers to build the device")
            binary = self.binary or build_device(self.headers_dir)
            self._device = SimDevice(binary).open()
        return self._device

    def close(self) -> None:
        if self._device is not None:
            self._device.close()
            self._device = None

    def backup(self, dest: Path) -> BackupResult:
        return BackupResult(
            path=None,
            sha256=None,
            coverage="none",
            verified=True,
            note="simulator has no firmware to preserve",
        )

    def upload(self, artifact: Path) -> UploadResult:
        if artifact and not Path(artifact).exists() and not self.dry_run:
            return UploadResult(
                False, ["sim-upload", str(artifact)], str(artifact), note="missing artifact"
            )
        self.device()  # makes sure it builds and answers
        return UploadResult(
            ok=True,
            command=["sim-upload", str(artifact)],
            artifact=str(artifact),
            dry_run=self.dry_run,
            note="virtual device, nothing was written",
        )

    def restore(self, backup: BackupResult) -> RestoreResult:
        return RestoreResult(ok=True, verified=True, note="nothing to restore on the simulator")
