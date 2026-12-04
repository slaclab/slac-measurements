import sys
from unittest import TestCase
from unittest.mock import MagicMock, patch
import numpy as np

if "edef" not in sys.modules:
    sys.modules["edef"] = MagicMock()

from slac_devices.wire import Wire
from slac_measurements.tmit_loss import TMITLoss
from slac_timing import Buffer


class _TestBuffer(Buffer):
    """Minimal concrete Buffer for unit tests (no EPICS dependencies)."""

    @property
    def pv_prefix(self) -> str:
        return "TEST:SYS0:1"

    def _create_pvs(self):
        return MagicMock()

    def _reserve(self) -> int:
        return 1

    def release(self) -> None:
        pass

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def is_complete(self) -> bool:
        return True

    @property
    def num_acquired(self) -> int:
        return self.n_measurements


def _make_mock_bpm(name, area="AREA1", data=None, raises=None):
    """Create a mock BPM with a name, area, and TMIT buffer read."""
    bpm = MagicMock()
    bpm.name = name
    bpm.area = area
    bpm.tmit_buffer.return_value = data
    bpm.tmit_buffer.side_effect = raises
    return bpm


def _make_wire(bpms_before, bpms_after, name="WS_TEST"):
    """Create a Wire instance with metadata listing upstream/downstream BPM names."""
    tmitloss = MagicMock()
    tmitloss.upstream = bpms_before
    tmitloss.downstream = bpms_after
    metadata = MagicMock()
    metadata.tmitloss = tmitloss
    wire = Wire.model_construct(name=name, metadata=metadata)
    return wire


def _make_tmit_loss(wire, bpms, beampath_areas=("AREA1",), n_measurements=2):
    """Build TMITLoss with create_many_devices returning ``bpms`` (name -> mock)."""

    def create(names):
        return {n: bpms[n] for n in dict.fromkeys(names) if n in bpms}

    with (
        patch(
            "slac_measurements.tmit_loss.create_many_devices", side_effect=create
        ) as cmd,
        patch(
            "slac_measurements.tmit_loss.slac_db.get_beampath_areas",
            return_value=list(beampath_areas),
        ),
    ):
        instance = TMITLoss(
            buffer=_TestBuffer(name="TEST", user="test", n_measurements=n_measurements),
            beampath="TEST",
            beam_profile_device=wire,
        )
    return instance, cmd


class TestCalcTmitLoss(TestCase):
    """Test the TMIT loss calculation math in isolation."""

    def test_no_loss_when_all_bpms_identical(self):
        data = np.array(
            [
                [2.0, 4.0, 6.0],
                [2.0, 4.0, 6.0],
                [2.0, 4.0, 6.0],
                [2.0, 4.0, 6.0],
            ]
        )

        result = TMITLoss._calc_tmit_loss(data, [0, 1], [2, 3])

        np.testing.assert_allclose(result, [0.0, 0.0, 0.0], atol=1e-10)

    def test_known_loss_values(self):
        data = np.array(
            [
                [2.0, 4.0],
                [2.0, 4.0],
                [1.0, 4.0],
                [1.0, 4.0],
            ]
        )

        result = TMITLoss._calc_tmit_loss(data, [0, 1], [2, 3])

        # Hand-computed:
        # row_medians = [3, 3, 2.5, 2.5]
        # ironed = [[2/3, 4/3], [2/3, 4/3], [0.4, 1.6], [0.4, 1.6]]
        # mean_iron_before = [2/3, 4/3]
        # normed = [[1, 1], [1, 1], [0.6, 1.2], [0.6, 1.2]]
        # mean_before = [1, 1], mean_after = [0.6, 1.2]
        # loss = [40, -20]
        np.testing.assert_allclose(result, [40.0, -20.0], atol=1e-10)

    def test_uniform_fractional_loss_gives_zero(self):
        """A constant fractional loss across all shots normalizes away."""
        data = np.array(
            [
                [100.0, 200.0, 150.0],
                [100.0, 200.0, 150.0],
                [50.0, 100.0, 75.0],
                [50.0, 100.0, 75.0],
            ]
        )

        result = TMITLoss._calc_tmit_loss(data, [0, 1], [2, 3])

        np.testing.assert_allclose(result, [0.0, 0.0, 0.0], atol=1e-10)


class TestRunSetup(TestCase):
    """Test that model validation creates the configured BPMs and indices."""

    def test_creates_only_configured_bpms(self):
        bpms = {n: _make_mock_bpm(n) for n in ["BPM_A", "BPM_B", "BPM_C", "BPM_D"]}
        wire = _make_wire(bpms_before=["BPM_A", "BPM_B"], bpms_after=["BPM_C", "BPM_D"])

        instance, cmd = _make_tmit_loss(wire, bpms)

        cmd.assert_called_once_with(["BPM_A", "BPM_B", "BPM_C", "BPM_D"])
        self.assertEqual(list(instance.bpms), ["BPM_A", "BPM_B", "BPM_C", "BPM_D"])

    def test_indices_resolve_correctly(self):
        bpms = {n: _make_mock_bpm(n) for n in ["BPM_A", "BPM_B", "BPM_C", "BPM_D"]}
        wire = _make_wire(bpms_before=["BPM_A", "BPM_B"], bpms_after=["BPM_C", "BPM_D"])

        instance, _ = _make_tmit_loss(wire, bpms)

        self.assertEqual(instance.idx_upstream, [0, 1])
        self.assertEqual(instance.idx_downstream, [2, 3])

    def test_missing_bpms_skipped(self):
        bpms = {n: _make_mock_bpm(n) for n in ["BPM_A", "BPM_B"]}
        wire = _make_wire(
            bpms_before=["BPM_A", "BPM_MISSING"],
            bpms_after=["BPM_B", "BPM_GONE"],
        )

        instance, _ = _make_tmit_loss(wire, bpms)

        self.assertEqual(list(instance.bpms), ["BPM_A", "BPM_B"])
        self.assertEqual(instance.idx_upstream, [0])
        self.assertEqual(instance.idx_downstream, [1])

    def test_bpms_off_beampath_skipped(self):
        bpms = {
            "BPM_A": _make_mock_bpm("BPM_A", area="AREA1"),
            "BPM_SPREADER": _make_mock_bpm("BPM_SPREADER", area="SPD"),
            "BPM_B": _make_mock_bpm("BPM_B", area="AREA2"),
        }
        wire = _make_wire(bpms_before=["BPM_A", "BPM_SPREADER"], bpms_after=["BPM_B"])

        instance, _ = _make_tmit_loss(wire, bpms, beampath_areas=("AREA1", "AREA2"))

        self.assertEqual(list(instance.bpms), ["BPM_A", "BPM_B"])
        self.assertEqual(instance.idx_upstream, [0])
        self.assertEqual(instance.idx_downstream, [1])

    def test_no_bpms_on_beampath_raises(self):
        bpms = {"BPM_A": _make_mock_bpm("BPM_A", area="SPD")}
        wire = _make_wire(bpms_before=["BPM_A"], bpms_after=[])

        with self.assertRaises(LookupError):
            _make_tmit_loss(wire, bpms)

    def test_no_tmitloss_set_raises(self):
        wire = _make_wire(bpms_before=[], bpms_after=[])
        wire.metadata.tmitloss = None

        with self.assertRaises(LookupError):
            _make_tmit_loss(wire, {})


class TestMeasure(TestCase):
    """Test the full measure pipeline with mocked BPM reads."""

    def _bpms(self, data):
        return {n: _make_mock_bpm(n, data=np.array(d)) for n, d in data.items()}

    def test_measure_returns_numpy_array(self):
        bpms = self._bpms(
            {
                "BPM_A": [2.0, 4.0],
                "BPM_B": [2.0, 4.0],
                "BPM_C": [2.0, 4.0],
                "BPM_D": [2.0, 4.0],
            }
        )
        wire = _make_wire(bpms_before=["BPM_A", "BPM_B"], bpms_after=["BPM_C", "BPM_D"])
        instance, _ = _make_tmit_loss(wire, bpms)

        result = instance.measure()

        self.assertIsInstance(result, np.ndarray)
        np.testing.assert_allclose(result, [0.0, 0.0], atol=1e-10)
        bpms["BPM_A"].tmit_buffer.assert_called_once_with(instance.buffer, pad=True)

    def test_measure_with_loss(self):
        bpms = self._bpms(
            {
                "BPM_A": [2.0, 4.0],
                "BPM_B": [2.0, 4.0],
                "BPM_C": [1.0, 4.0],
                "BPM_D": [1.0, 4.0],
            }
        )
        wire = _make_wire(bpms_before=["BPM_A", "BPM_B"], bpms_after=["BPM_C", "BPM_D"])
        instance, _ = _make_tmit_loss(wire, bpms)

        result = instance.measure()

        np.testing.assert_allclose(result, [40.0, -20.0], atol=1e-10)

    def test_failed_read_is_nan_row(self):
        bpms = self._bpms(
            {"BPM_A": [2.0, 4.0], "BPM_B": [2.0, 4.0], "BPM_C": [1.0, 4.0]}
        )
        bpms["BPM_D"] = _make_mock_bpm("BPM_D", raises=BufferError("short"))
        bpms["BPM_E"] = _make_mock_bpm("BPM_E", data=None)
        wire = _make_wire(
            bpms_before=["BPM_A", "BPM_B"], bpms_after=["BPM_C", "BPM_D", "BPM_E"]
        )
        instance, _ = _make_tmit_loss(wire, bpms)

        data = instance._get_bpm_data()

        self.assertEqual(data.shape, (5, 2))
        self.assertTrue(np.all(np.isnan(data[3:])))
        np.testing.assert_allclose(instance.measure(), [40.0, -20.0], atol=1e-10)

    def test_trim_offset_passed_to_reads(self):
        bpms = self._bpms({"BPM_A": [2.0, 4.0], "BPM_B": [1.0, 4.0]})
        wire = _make_wire(bpms_before=["BPM_A"], bpms_after=["BPM_B"])
        instance, _ = _make_tmit_loss(wire, bpms)

        with self.assertWarns(FutureWarning):
            instance.measure(trim_offset=3)

        bpms["BPM_A"].tmit_buffer.assert_called_once_with(
            instance.buffer, pad=True, trim_offset=3
        )
