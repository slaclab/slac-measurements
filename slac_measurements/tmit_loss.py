import warnings
from typing import Optional

import numpy as np
import slac_db
from pydantic import model_validator
from slac_devices.reader import create_many_devices
from slac_devices.wire import Wire
from slac_measurements.measurement import Measurement
from slac_timing import Buffer


class TMITLoss(Measurement):
    """Measures percentage beam intensity loss across a wire scanner.

    Only the wire's configured TMIT Loss BPMs are created and read. A
    configured BPM is skipped if it is not on ``beampath`` (sets can list
    BPMs for several beampaths through the area) or is not in slac_db.
    """

    name: str = "TMIT Loss"
    buffer: Buffer
    beampath: str
    beam_profile_device: Wire

    bpms: Optional[dict] = None
    idx_upstream: Optional[list] = None
    idx_downstream: Optional[list] = None

    @model_validator(mode="after")
    def _setup_bpms(self) -> "TMITLoss":
        """Create the configured BPMs on the beampath and resolve their indices."""
        tmitloss = self.beam_profile_device.metadata.tmitloss
        if tmitloss is None:
            raise LookupError(
                f"{self.beam_profile_device.name} has no TMIT Loss BPM set."
            )

        on_beampath = set(slac_db.get_beampath_areas(self.beampath))
        created = create_many_devices([*tmitloss.upstream, *tmitloss.downstream])
        self.bpms = {
            name: bpm for name, bpm in created.items() if bpm.area in on_beampath
        }
        if not self.bpms:
            raise LookupError(
                f"No TMIT Loss BPMs of {self.beam_profile_device.name} "
                f"found on beampath {self.beampath}."
            )

        bpm_names = list(self.bpms)
        self.idx_upstream = [
            bpm_names.index(name) for name in tmitloss.upstream if name in self.bpms
        ]
        self.idx_downstream = [
            bpm_names.index(name) for name in tmitloss.downstream if name in self.bpms
        ]
        return self

    def measure(self, trim_offset: int = 0):
        """Acquire TMIT data and return percentage loss as a numpy array."""
        if trim_offset > 0:
            warnings.warn(
                "trim_offset is a temporary workaround for firmware that "
                "over-reports buffer length and will be removed once the "
                "firmware is fixed.",
                FutureWarning,
                stacklevel=2,
            )
        data = self._get_bpm_data(trim_offset=trim_offset)
        return self._calc_tmit_loss(data, self.idx_upstream, self.idx_downstream)

    def _get_bpm_data(self, trim_offset: int = 0) -> np.ndarray:
        """Collect TMIT buffer data from the BPMs. Returns shape (n_bpms, n_samples).

        A BPM whose read fails is a row of NaN.
        """
        n_samples = self.buffer.n_measurements

        buf_kwargs = {"pad": True}
        if trim_offset > 0:
            buf_kwargs["trim_offset"] = trim_offset

        rows = []
        for bpm in self.bpms.values():
            try:
                data = bpm.tmit_buffer(self.buffer, **buf_kwargs)
            except (TypeError, BufferError):
                data = None
            rows.append(
                np.full(n_samples, np.nan)
                if data is None
                else np.asarray(data, dtype=float)
            )
        return np.array(rows)

    @staticmethod
    def _calc_tmit_loss(
        data: np.ndarray, idx_upstream: list, idx_downstream: list
    ) -> np.ndarray:
        """Normalize TMIT data and compute percentage loss between upstream/downstream BPMs."""
        row_medians = np.nanmedian(data, axis=1, keepdims=True)
        ironed = data / row_medians

        mean_iron_upstream = np.nanmean(ironed[idx_upstream], axis=0)
        normed = ironed / mean_iron_upstream

        mean_upstream = np.nanmean(normed[idx_upstream], axis=0)
        mean_downstream = np.nanmean(normed[idx_downstream], axis=0)

        return (mean_upstream - mean_downstream) * 100
