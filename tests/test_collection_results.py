"""Tests for the WireMeasurementCollectionResult accessor API."""

import os
import tempfile
from unittest import TestCase

import numpy as np

from slac_measurements.wires.collection.results import (
    MeasurementMetadata,
    WireMeasurementCollectionResult,
    load_from_h5,
)

WIRE = "WSDL31"
PMT1 = "PMT1"
PMT2 = "PMT2"
BPM_A = "BPMA"
BPM_B = "BPMB"
TORO = "IMDL1"


def _bpm(n=4, tmit=False):
    d = {"x": np.arange(n, dtype=float), "y": np.arange(n, dtype=float) + 10}
    if tmit:
        d["tmit"] = np.full(n, 1e9)
    return d


def _raw_data():
    return {
        WIRE: np.array([0.0, 1.0, 2.0, 3.0]),
        PMT1: np.array([1.0, 5.0, 5.0, 1.0]),
        PMT2: np.array([2.0, 6.0, 6.0, 2.0]),
        BPM_B: _bpm(),
        BPM_A: _bpm(tmit=True),
        TORO: np.full(4, 2e9),
    }


def _make(raw_data=None, **meta_overrides):
    meta = dict(
        wire_name=WIRE,
        area="DIAG0",
        beampath="SC_DIAG0",
        detectors=[PMT1, PMT2],
        default_detector=PMT1,
        scan_ranges={"x": (0, 1000)},
        active_profiles=["x"],
        install_angle=45.0,
        charge_toroids=[TORO],
    )
    meta.update(meta_overrides)
    return WireMeasurementCollectionResult(
        raw_data=_raw_data() if raw_data is None else raw_data,
        metadata=MeasurementMetadata(**meta),
    )


class DeviceAccessTest(TestCase):
    def test_device_names_match_raw_data_keys(self):
        result = _make()
        self.assertCountEqual(result.device_names, _raw_data().keys())

    def test_get_device_data_returns_same_object(self):
        result = _make()
        self.assertIs(result.get_device_data(PMT1), result.raw_data[PMT1])
        self.assertIs(result.get_device_data(BPM_A), result.raw_data[BPM_A])

    def test_get_device_data_missing_lists_available(self):
        result = _make()
        with self.assertRaises(KeyError) as ctx:
            result.get_device_data("NOPE")
        msg = str(ctx.exception)
        self.assertIn("NOPE", msg)
        self.assertIn(PMT1, msg)


class WireAccessTest(TestCase):
    def test_wire_name(self):
        self.assertEqual(_make().wire_name, WIRE)

    def test_wire_positions(self):
        result = _make()
        np.testing.assert_array_equal(result.wire_positions, [0.0, 1.0, 2.0, 3.0])

    def test_wire_positions_missing_raises_keyerror(self):
        raw = _raw_data()
        del raw[WIRE]
        with self.assertRaises(KeyError) as ctx:
            _ = _make(raw_data=raw).wire_positions
        self.assertIn(WIRE, str(ctx.exception))


class EffectiveDetectorTest(TestCase):
    def test_defaults_to_default_detector(self):
        self.assertEqual(_make().effective_detector, PMT1)

    def test_rms_detector_overrides_default(self):
        self.assertEqual(_make(rms_detector=PMT2).effective_detector, PMT2)

    def test_none_when_neither_set(self):
        self.assertIsNone(_make(default_detector=None).effective_detector)

    def test_empty_rms_detector_is_not_treated_as_unset(self):
        # Matches WireMeasurementAnalysis: only None falls back to default.
        self.assertEqual(_make(rms_detector="").effective_detector, "")


class DetectorDataTest(TestCase):
    def test_detector_names_from_metadata(self):
        self.assertEqual(_make().detector_names, [PMT1, PMT2])

    def test_detector_names_empty_when_unset(self):
        self.assertEqual(_make(detectors=None).detector_names, [])

    def test_detector_names_is_a_copy(self):
        result = _make()
        result.detector_names.append("X")
        self.assertEqual(result.metadata.detectors, [PMT1, PMT2])

    def test_detector_data_in_metadata_order(self):
        result = _make(detectors=[PMT2, PMT1])
        self.assertEqual(list(result.detector_data), [PMT2, PMT1])
        self.assertIs(result.detector_data[PMT1], result.raw_data[PMT1])

    def test_detector_data_skips_detectors_without_data(self):
        raw = _raw_data()
        del raw[PMT2]
        self.assertEqual(list(_make(raw_data=raw).detector_data), [PMT1])

    def test_detector_data_excludes_non_detectors(self):
        self.assertNotIn(WIRE, _make().detector_data)
        self.assertNotIn(TORO, _make().detector_data)


class BpmDataTest(TestCase):
    def test_returns_only_xy_dicts_sorted(self):
        result = _make()
        self.assertEqual(list(result.bpm_data), [BPM_A, BPM_B])

    def test_includes_bpm_used_as_charge_toroid(self):
        self.assertIn("tmit", _make().bpm_data[BPM_A])

    def test_excludes_non_bpm_dict_with_xy(self):
        # Guard against future devices that return x/y-shaped dicts.
        raw = _raw_data()
        raw["OTRS1"] = _bpm()
        self.assertNotIn("OTRS1", _make(raw_data=raw).bpm_data)

    def test_excludes_bpm_named_non_dict(self):
        raw = _raw_data()
        raw["BPMC"] = np.zeros(4)
        self.assertNotIn("BPMC", _make(raw_data=raw).bpm_data)

    def test_empty_when_no_bpms(self):
        raw = {WIRE: np.zeros(4), PMT1: np.zeros(4)}
        self.assertEqual(_make(raw_data=raw).bpm_data, {})


class JitterBpmDataTest(TestCase):
    def test_returns_only_configured_jitter_bpms(self):
        result = _make(jitter_bpms=[BPM_B])
        self.assertEqual(list(result.jitter_bpm_data), [BPM_B])

    def test_excludes_charge_toroid_only_bpm(self):
        result = _make(jitter_bpms=[BPM_B], charge_toroids=[BPM_A])
        self.assertNotIn(BPM_A, result.jitter_bpm_data)
        self.assertIn(BPM_A, result.bpm_data)

    def test_sorted_regardless_of_config_order(self):
        result = _make(jitter_bpms=[BPM_B, BPM_A])
        self.assertEqual(list(result.jitter_bpm_data), [BPM_A, BPM_B])

    def test_skips_configured_bpm_without_data(self):
        result = _make(jitter_bpms=[BPM_B, "BPMMISSING"])
        self.assertEqual(list(result.jitter_bpm_data), [BPM_B])

    def test_empty_list_means_no_jitter_bpms(self):
        self.assertEqual(_make(jitter_bpms=[]).jitter_bpm_data, {})

    def test_jitter_bpms_names_only_bpms_with_data(self):
        result = _make(jitter_bpms=[BPM_B, "BPMMISSING", BPM_A])
        self.assertEqual(result.jitter_bpms, [BPM_A, BPM_B])
        self.assertEqual(result.metadata.jitter_bpms, [BPM_B, "BPMMISSING", BPM_A])

    def test_jitter_bpms_matches_jitter_bpm_data_keys(self):
        for cfg in ([BPM_B], [], None):
            result = _make(jitter_bpms=cfg)
            self.assertEqual(result.jitter_bpms, list(result.jitter_bpm_data))

    def test_legacy_none_falls_back_to_all_bpms(self):
        result = _make(jitter_bpms=None)
        self.assertEqual(list(result.jitter_bpm_data), [BPM_A, BPM_B])


class ChargeToroidTest(TestCase):
    def test_returns_configured_toroid_with_data(self):
        self.assertEqual(_make().charge_toroid, TORO)

    def test_returns_first_toroid_that_has_data(self):
        result = _make(charge_toroids=["MISSING", BPM_A, TORO])
        self.assertEqual(result.charge_toroid, BPM_A)

    def test_none_when_not_configured(self):
        self.assertIsNone(_make(charge_toroids=None).charge_toroid)

    def test_none_when_no_configured_toroid_has_data(self):
        self.assertIsNone(_make(charge_toroids=["MISSING"]).charge_toroid)


class ChargeToroidDataTest(TestCase):
    def test_im_toroid_returns_array(self):
        np.testing.assert_array_equal(_make().charge_toroid_data, np.full(4, 2e9))

    def test_bpm_toroid_returns_tmit(self):
        result = _make(charge_toroids=[BPM_A])
        np.testing.assert_array_equal(result.charge_toroid_data, np.full(4, 1e9))

    def test_follows_charge_toroid_resolution(self):
        result = _make(charge_toroids=["MISSING", BPM_A, TORO])
        np.testing.assert_array_equal(result.charge_toroid_data, np.full(4, 1e9))

    def test_none_when_no_toroid(self):
        self.assertIsNone(_make(charge_toroids=None).charge_toroid_data)
        self.assertIsNone(_make(charge_toroids=["MISSING"]).charge_toroid_data)

    def test_bpm_toroid_without_tmit_raises(self):
        with self.assertRaises(ValueError) as ctx:
            _ = _make(charge_toroids=[BPM_B]).charge_toroid_data
        self.assertIn("tmit", str(ctx.exception))


class H5RoundTripTest(TestCase):
    """Accessors must behave identically after save/load, and must not
    leak into the serialized schema."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmpdir.name, "result.h5")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_accessors_survive_round_trip(self):
        original = _make(rms_detector=PMT2, jitter_bpms=[BPM_B])
        original.save_to_h5(self.path)
        loaded = load_from_h5(self.path)

        self.assertEqual(loaded.wire_name, original.wire_name)
        np.testing.assert_array_equal(loaded.wire_positions, original.wire_positions)
        self.assertEqual(loaded.effective_detector, PMT2)
        self.assertEqual(loaded.detector_names, original.detector_names)
        self.assertEqual(list(loaded.detector_data), list(original.detector_data))
        self.assertEqual(list(loaded.bpm_data), list(original.bpm_data))
        self.assertEqual(loaded.metadata.jitter_bpms, [BPM_B])
        self.assertEqual(list(loaded.jitter_bpm_data), [BPM_B])
        self.assertEqual(loaded.jitter_bpms, [BPM_B])
        self.assertEqual(loaded.charge_toroid, original.charge_toroid)
        np.testing.assert_array_equal(
            loaded.charge_toroid_data, original.charge_toroid_data
        )
        # Order is not preserved through HDF5; compare membership only.
        self.assertCountEqual(loaded.device_names, original.device_names)

    def _round_trip(self, result):
        result.save_to_h5(self.path)
        return load_from_h5(self.path)

    def test_empty_jitter_bpms_survives_round_trip(self):
        # [] must not reload as None, or jitter_bpm_data would fall back
        # to all BPMs.
        loaded = self._round_trip(_make(jitter_bpms=[]))
        self.assertEqual(loaded.metadata.jitter_bpms, [])
        self.assertEqual(loaded.jitter_bpm_data, {})

    def test_none_jitter_bpms_survives_round_trip(self):
        loaded = self._round_trip(_make(jitter_bpms=None))
        self.assertIsNone(loaded.metadata.jitter_bpms)
        self.assertEqual(list(loaded.jitter_bpm_data), [BPM_A, BPM_B])

    def test_accessors_not_serialized(self):
        dumped = _make().model_dump()
        for name in (
            "wire_name",
            "wire_positions",
            "effective_detector",
            "detector_names",
            "detector_data",
            "bpm_data",
            "jitter_bpm_data",
            "charge_toroid",
            "charge_toroid_data",
            "device_names",
        ):
            self.assertNotIn(name, dumped)


class CollectorRecordsJitterBpmsTest(TestCase):
    """_create_metadata must persist the wire's jitter_bpms."""

    def _collection(self, jitter_bpms):
        from unittest.mock import MagicMock

        from slac_measurements.wires.collection.step import (
            StepWireMeasurementCollection,
        )

        wire = MagicMock()
        wire.name = WIRE
        wire.area = "DIAG0"
        wire.x_range, wire.y_range, wire.u_range = (0, 1), (0, 1), (0, 1)
        wire.active_profiles.return_value = ["x"]
        wire.install_angle = 45.0
        wire.metadata.charge_toroids = [TORO]
        wire.metadata.jitter_bpms = jitter_bpms
        buffer = MagicMock()
        buffer.number = 7
        return StepWireMeasurementCollection.model_construct(
            beam_profile_device=wire,
            beampath="SC_DIAG0",
            detectors=[PMT1],
            logger=MagicMock(),
            buffer=buffer,
            _resolved_default=PMT1,
        )

    def test_records_configured_jitter_bpms(self):
        meta = self._collection([BPM_A, BPM_B])._create_metadata()
        self.assertEqual(meta.jitter_bpms, [BPM_A, BPM_B])

    def test_unconfigured_jitter_bpms_recorded_as_empty_list(self):
        meta = self._collection(None)._create_metadata()
        self.assertEqual(meta.jitter_bpms, [])
