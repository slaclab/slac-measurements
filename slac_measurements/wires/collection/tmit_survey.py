"""Record TMIT from every BPM on the beampath during a wire scan.

A regular scan reads only the BPMs it needs: jitter BPMs, charge monitors,
and the configured TMIT Loss set, which it reduces to a single loss array.
The collections here run the regular buffer read, then read TMIT from every
BPM on the beampath with ``BPM.tmit_buffer`` while the timing buffer is
still reserved. The data is for choosing TMIT Loss BPM sets offline.

HDF5 layout written by ``TMITSurveyResult.save_to_h5``::

    /collection/metadata          same metadata as the regular scan file
    /collection/raw_data/<name>   wire position and detector data of the scan
    /bpms/<BPM>/tmit              TMIT per pulse, NaN where the buffer was short
    /bpms/<BPM> attrs             order, area, control_name, z, error
    /configured_upstream          TMIT Loss set configured at scan time
    /configured_downstream
    attrs                         scan_mode, wire_z

``order`` is beamline order: areas in beampath order, then BPMs by z within
each area. Sort by ``order``, not ``z``. ``z`` is SumL, and SumL is not
continuous across areas on every beampath. On SC_HXR, for example, BSYH
onward is measured from the CU injector.
"""

from __future__ import annotations

import logging
import time
from typing import ClassVar

import h5py
import numpy as np
import slac_tools.pydantic_h5
from pydantic import BaseModel, ConfigDict, Field
from slac_measurements.utils import NDArrayAnnotatedType
from slac_measurements.wires.collection.base import BaseWireMeasurementCollection
from slac_measurements.wires.collection.otf import OTFWireMeasurementCollection
from slac_measurements.wires.collection.results import (
    WireMeasurementCollectionResult,
    _read_scan_ranges,
    _write_scan_ranges,
)
from slac_measurements.wires.collection.step import StepWireMeasurementCollection

logger = logging.getLogger("wire_scan_logger")


class SurveyBPM(BaseModel):
    """TMIT read from one BPM during the scan.

    Attributes:
        order: Position in beamline order (0 = most upstream).
        area: Machine area of the BPM.
        control_name: BPM control system name (e.g. "BPMS:LTUH:680").
        z: SumL position in meters, if known.
        tmit: TMIT per pulse, NaN-padded to the buffer length. None if the
            read failed or returned no data.
        error: Why ``tmit`` is None, or None if the read succeeded.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    order: int
    area: str
    control_name: str
    z: float | None = None
    tmit: NDArrayAnnotatedType | None = None
    error: str | None = None


class TMITSurveyResult(BaseModel):
    """A regular wire scan's collection data plus TMIT from every BPM.

    Attributes:
        collection: The regular scan's collection result: wire position,
            detector data and metadata.
        scan_mode: "otf" or "step".
        wire_z: SumL position of the scanned wire in meters.
        configured_upstream: Upstream TMIT Loss BPMs configured for the wire
            at scan time, or None if the wire has no TMIT Loss set.
        configured_downstream: Downstream TMIT Loss BPMs, as above.
        bpms: Per-BPM TMIT data keyed by BPM name.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    collection: WireMeasurementCollectionResult
    scan_mode: str
    wire_z: float | None = None
    configured_upstream: list[str] | None = None
    configured_downstream: list[str] | None = None
    bpms: dict[str, SurveyBPM]

    def save_to_h5(self, filepath) -> None:
        """Write the survey to an HDF5 file (layout in the module docstring)."""
        with h5py.File(filepath, "w") as f:
            slac_tools.pydantic_h5.save_model(
                self, f, manual=dict(scan_ranges=_write_scan_ranges)
            )


def load_tmit_survey(filepath) -> TMITSurveyResult:
    """Load a survey written by ``TMITSurveyResult.save_to_h5``."""
    with h5py.File(filepath, "r") as f:
        return slac_tools.pydantic_h5.load_model(
            TMITSurveyResult, f, manual=dict(scan_ranges=_read_scan_ranges)
        )


def beampath_bpms(beampath: str) -> dict:
    """Return every BPM on ``beampath``, keyed by name, in beamline order.

    Areas keep their beampath order. Within an area, BPMs are sorted by z,
    with unknown z last. A BPM found in more than one area is kept at its
    first position.
    """
    from slac_devices.reader import create_beampath

    path = create_beampath(beampath, device_types={"bpms"})
    if path is None:
        raise LookupError(f"Could not build beampath {beampath!r}.")

    def z_key(item):
        z = item[1].z_location
        return (z is None, z or 0.0)

    bpms: dict = {}
    for area in path.areas.values():
        if not area.bpm_collection:
            continue
        for name, bpm in sorted(area.bpm_collection.bpms.items(), key=z_key):
            bpms.setdefault(name, bpm)

    if not bpms:
        raise LookupError(f"No BPMs found on beampath {beampath!r}.")
    return bpms


def read_bpm_tmit(
    buffer,
    bpms: dict,
    *,
    retries: int = 0,
    retry_delay: float = 1.0,
    log: logging.Logger | None = None,
) -> dict[str, SurveyBPM]:
    """Read each BPM's TMIT from ``buffer`` with ``BPM.tmit_buffer``.

    A failed BPM does not stop the others. Its error is recorded on its
    ``SurveyBPM`` and ``tmit`` is left as None. A BPM whose data comes back
    empty or all NaN is recorded the same way, with error "no data".

    Args:
        buffer: The scan's timing buffer, still reserved.
        bpms: BPM devices keyed by name, in beamline order.
        retries: Re-fetch attempts per BPM if its data is short.
        retry_delay: Seconds between re-fetch attempts.
        log: Logger for progress messages. Defaults to the wire scan logger.
    """
    log = log or logger
    start = time.monotonic()
    log.info("TMIT survey: reading %d BPMs.", len(bpms))

    result: dict[str, SurveyBPM] = {}
    for order, (name, bpm) in enumerate(bpms.items()):
        tmit, error = None, None
        try:
            data = bpm.tmit_buffer(
                buffer, pad=True, retries=retries, retry_delay=retry_delay
            )
            arr = None if data is None else np.asarray(data, dtype=float)
        except Exception as e:  # keep reading the remaining BPMs
            error = f"{type(e).__name__}: {e}"
        else:
            if arr is None or arr.size == 0 or np.all(np.isnan(arr)):
                error = "no data"
            else:
                tmit = arr
        result[name] = SurveyBPM(
            order=order,
            area=bpm.area,
            control_name=bpm.controls_information.control_name,
            z=bpm.z_location,
            tmit=tmit,
            error=error,
        )

    n_ok = sum(1 for b in result.values() if b.error is None)
    log.info(
        "TMIT survey: %d of %d BPMs returned data in %.1f s.",
        n_ok,
        len(result),
        time.monotonic() - start,
    )
    return result


class _TMITSurveyCollection(BaseWireMeasurementCollection):
    """Wire collection that also reads TMIT from every BPM in ``survey_bpms``.

    The extra read runs at the end of ``_get_data_from_buffer``. By then the
    regular devices have been read, so the buffer's stale-sample trim is
    calibrated and the BPM data lines up pulse-for-pulse with the wire
    position. ``measure`` has not yet released the buffer.
    """

    _SCAN_MODE: ClassVar[str]

    survey_bpms: dict = Field(default_factory=dict)
    survey_retries: int = 0
    survey_retry_delay: float = 1.0
    _survey_bpm_data: dict | None = None

    @property
    def survey_bpm_data(self) -> dict[str, SurveyBPM]:
        """Per-BPM TMIT data from the last ``measure`` call."""
        return self._survey_bpm_data or {}

    def _get_data_from_buffer(self) -> dict:
        data = super()._get_data_from_buffer()
        self._survey_bpm_data = read_bpm_tmit(
            self.buffer,
            self.survey_bpms,
            retries=self.survey_retries,
            retry_delay=self.survey_retry_delay,
            log=self.logger,
        )
        return data

    def survey_result(
        self, collection_result: WireMeasurementCollectionResult
    ) -> TMITSurveyResult:
        """Combine ``measure``'s result with the per-BPM TMIT data."""
        tmitloss = self.beam_profile_device.metadata.tmitloss
        return TMITSurveyResult(
            collection=collection_result,
            scan_mode=self._SCAN_MODE,
            wire_z=self.beam_profile_device.z_location,
            configured_upstream=list(tmitloss.upstream) if tmitloss else None,
            configured_downstream=list(tmitloss.downstream) if tmitloss else None,
            bpms=self.survey_bpm_data,
        )


class TMITSurveyOTFCollection(_TMITSurveyCollection, OTFWireMeasurementCollection):
    """On-the-fly wire collection that also reads TMIT from every BPM."""

    _SCAN_MODE: ClassVar[str] = "otf"


class TMITSurveyStepCollection(_TMITSurveyCollection, StepWireMeasurementCollection):
    """Step wire collection that also reads TMIT from every BPM."""

    _SCAN_MODE: ClassVar[str] = "step"


def create_tmit_survey_collection(
    *,
    scan_mode: str,
    beam_profile_device,
    beampath: str,
    bpms: dict,
    retries: int = 0,
    retry_delay: float = 1.0,
) -> _TMITSurveyCollection:
    """Instantiate the survey collection for ``scan_mode`` ("otf" or "step")."""
    classes = {"otf": TMITSurveyOTFCollection, "step": TMITSurveyStepCollection}
    if scan_mode not in classes:
        raise ValueError(f"Unknown scan_mode '{scan_mode}'. Expected 'step' or 'otf'.")
    return classes[scan_mode](
        beam_profile_device=beam_profile_device,
        beampath=beampath,
        survey_bpms=bpms,
        survey_retries=retries,
        survey_retry_delay=retry_delay,
    )
