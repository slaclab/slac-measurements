from datetime import datetime
from typing import Any, cast

import h5py
import numpy as np
import slac_tools.pydantic_h5
from pydantic import BaseModel, ConfigDict

from slac_measurements.beam_profile import BeamProfileCollectionResult


class MeasurementMetadata(BaseModel):
    wire_name: str
    buffer_number: int | None = None
    area: str
    beampath: str | None = None
    detectors: list[str] | None = None
    default_detector: str | None = None
    rms_detector: str | None = None
    scan_ranges: dict[str, tuple[int, int]]
    timestamp: datetime | None = None
    active_profiles: list[str]
    install_angle: float
    charge_toroids: list[str] | None = None
    jitter_bpms: list[str] | None = None
    notes: str | None = None


class WireMeasurementCollectionResult(BeamProfileCollectionResult):
    """
    Stores the results of a wire beam profile collection.

    Attributes:
        model_config: Allows use of non-standard types
                      like NDArrayAnnotatedType.
        metadata (MeasurementMetadata): Metadata information related to
                                        the measurement.

    Inherited Attributes:
        raw_data (dict): Dictionary of device data as np.ndarrays.
                         Keys are device names.

    Accessors (read-only views over ``raw_data`` and ``metadata``):
        wire_name, wire_positions, device_names, get_device_data,
        effective_detector, detector_names, detector_data,
        bpm_data, jitter_bpms, jitter_bpm_data, charge_toroid, charge_toroid_data.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    raw_data: dict[str, Any]
    metadata: MeasurementMetadata

    # -- Devices -------------------------------------------------------------

    @property
    def device_names(self) -> list[str]:
        """Names of all devices with collected data.

        Order is not guaranteed: it follows ``raw_data`` insertion order in
        memory, but is not preserved through HDF5 save/load.
        """
        return list(self.raw_data.keys())

    def get_device_data(self, device_name: str) -> np.ndarray | dict[str, np.ndarray]:
        """Return collected data for *device_name*.

        Raises
        ------
        KeyError
            If the device has no data; the message lists available devices.
        """
        try:
            return self.raw_data[device_name]
        except KeyError:
            raise KeyError(
                f"No data for device '{device_name}'. "
                f"Available devices: {self.device_names}"
            ) from None

    # -- Wire ----------------------------------------------------------------

    @property
    def wire_name(self) -> str:
        return self.metadata.wire_name

    @property
    def wire_positions(self) -> np.ndarray:
        """Wire position readback array (stage coordinates)."""
        return cast(np.ndarray, self.get_device_data(self.metadata.wire_name))

    # -- Detectors -----------------------------------------------------------

    @property
    def effective_detector(self) -> str | None:
        """Detector selected for RMS analysis.

        ``metadata.rms_detector`` if set, otherwise ``default_detector``.
        ``WireMeasurementAnalysis.analyze()`` writes the detector it used
        into ``metadata.rms_detector``, so after analysis this names the
        detector last analyzed. Note that ``analyze()`` itself resolves from
        its ``rms_detector`` argument (else ``default_detector``) and does
        not read a previously stored ``metadata.rms_detector``.
        """
        if self.metadata.rms_detector is not None:
            return self.metadata.rms_detector
        return self.metadata.default_detector

    @property
    def detector_names(self) -> list[str]:
        """Detectors configured for this measurement (may lack data)."""
        return list(self.metadata.detectors or [])

    @property
    def detector_data(self) -> dict[str, np.ndarray]:
        """Data for configured detectors that are present in ``raw_data``,
        in ``metadata.detectors`` order."""
        return {d: self.raw_data[d] for d in self.detector_names if d in self.raw_data}

    # -- BPMs / charge -------------------------------------------------------

    @property
    def bpm_data(self) -> dict[str, dict[str, np.ndarray]]:
        """BPM entries (MAD name starts with ``BPM``), sorted by name.

        Classification is by name, matching the collector's buffer
        dispatch, so non-BPM devices that happen to return dicts are
        excluded. Each value holds ``x`` and ``y`` buffers, plus ``tmit``
        if the BPM was also collected as a charge toroid.
        """
        return {
            k: v
            for k, v in sorted(self.raw_data.items())
            if k.startswith("BPM") and isinstance(v, dict)
        }

    @property
    def jitter_bpms(self) -> list[str]:
        """Names of the jitter BPMs that have data, sorted.

        Same set as :attr:`jitter_bpm_data` (including the legacy
        fallback to all BPMs). Unlike ``metadata.jitter_bpms``, which is
        the configured list, configured BPMs without data are excluded.
        """
        return list(self.jitter_bpm_data)

    @property
    def jitter_bpm_data(self) -> dict[str, dict[str, np.ndarray]]:
        """BPM entries configured for jitter correction, sorted by name.

        Files saved before ``jitter_bpms`` was recorded have
        ``metadata.jitter_bpms is None``; for those, all BPMs are returned
        (the pre-existing jitter-correction behavior). Collections always
        record a list, so ``[]`` means no jitter BPMs were configured.
        """
        if self.metadata.jitter_bpms is None:
            return self.bpm_data
        configured = set(self.metadata.jitter_bpms)
        return {k: v for k, v in self.bpm_data.items() if k in configured}

    @property
    def charge_toroid(self) -> str | None:
        """First entry of ``metadata.charge_toroids`` that has data,
        or ``None`` if none were configured or collected."""
        for name in self.metadata.charge_toroids or []:
            if name in self.raw_data:
                return name
        return None

    @property
    def charge_toroid_data(self) -> np.ndarray | None:
        """Per-pulse charge (TMIT) from :attr:`charge_toroid`, or ``None``.

        Handles both toroid formats: IM-type devices store a 1D array;
        BPM-type devices store a dict whose ``tmit`` entry is used.

        Raises
        ------
        ValueError
            If the toroid is a BPM whose entry has no ``tmit`` buffer.
        """
        name = self.charge_toroid
        if name is None:
            return None
        data = self.raw_data[name]
        if isinstance(data, dict):
            if "tmit" not in data:
                raise ValueError(
                    f"BPM-type charge toroid '{name}' has no 'tmit' buffer. "
                    f"Available keys: {list(data.keys())}"
                )
            return np.asarray(data["tmit"])
        return np.asarray(data)

    def __repr__(self) -> str:
        """Return a string representation of the WireMeasurementCollectionResult."""
        meta = self.metadata
        num_devices = len(self.raw_data)
        return (
            f"WireMeasurementCollectionResult("
            f"wire_name='{meta.wire_name}', "
            f"area='{meta.area}', "
            f"beampath='{meta.beampath}', "
            f"devices={num_devices}, "
            f"timestamp={meta.timestamp.isoformat() if meta.timestamp is not None else None})"
        )

    def save_to_h5(self, filepath: str) -> None:
        """
        Save wire beam profile collection results to an HDF5 file.

        The file structure is organized as follows:
        - /metadata: Measurement metadata (wire_name, area, beampath, etc.)
        - /raw_data/{device_name}: Raw detector data

        Parameters
        ----------
        filepath : str
            Path where the HDF5 file will be saved.
        """
        with h5py.File(filepath, "w") as f:
            slac_tools.pydantic_h5.save_model(
                self, f, manual=dict(scan_ranges=_write_scan_ranges)
            )


def load_from_h5(filepath: str) -> WireMeasurementCollectionResult:
    """
    Load wire beam profile measurement results from an HDF5 file.

    Parameters
    ----------
    filepath : str
        Path to the HDF5 file to load.

    Returns
    -------
    WireMeasurementCollectionResult
        The loaded measurement results.

    Raises
    ------
    FileNotFoundError
        If the specified file does not exist.
    ValueError
        If the file is missing required groups or data.
    """
    with h5py.File(filepath, "r") as f:
        return slac_tools.pydantic_h5.load_model(
            WireMeasurementCollectionResult,
            f,
            manual=dict(scan_ranges=_read_scan_ranges),
        )


def _read_scan_ranges(group: h5py.Group) -> dict[str, tuple[int, int]]:
    """Backward compatibility for existing hdf5 files:
    Inverse of `_write_scan_ranges`."""
    sub = group["scan_ranges"]
    axes = {k.rsplit("_", 1)[0] for k in sub.attrs.keys()}
    return {
        axis: (int(sub.attrs[f"{axis}_start"]), int(sub.attrs[f"{axis}_end"]))
        for axis in axes
    }


def _write_scan_ranges(value: dict[str, tuple[int, int]], group: h5py.Group) -> None:
    """Backward compatibility for existing hdf5 files:
    Flatten scan_ranges into a scan_ranges/ group of paired *_start/*_end attrs."""
    sub = group.create_group("scan_ranges")
    for axis_name, (start, end) in value.items():
        sub.attrs[f"{axis_name}_start"] = start
        sub.attrs[f"{axis_name}_end"] = end
