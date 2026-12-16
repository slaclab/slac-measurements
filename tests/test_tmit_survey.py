import tempfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from slac_measurements.wires.collection.base import BaseWireMeasurementCollection
from slac_measurements.wires.collection.otf import OTFWireMeasurementCollection
from slac_measurements.wires.collection.results import (
    MeasurementMetadata,
    WireMeasurementCollectionResult,
)
from slac_measurements.wires.collection.tmit_survey import (
    SurveyBPM,
    TMITSurveyOTFCollection,
    TMITSurveyResult,
    TMITSurveyStepCollection,
    beampath_bpms,
    create_tmit_survey_collection,
    load_tmit_survey,
    read_bpm_tmit,
)


def _bpm(control_name="BPMS:LTUH:680", area="LTUH", z=1407.5, data=None, raises=None):
    tmit_buffer = MagicMock(return_value=data, side_effect=raises)
    return SimpleNamespace(
        area=area,
        z_location=z,
        controls_information=SimpleNamespace(control_name=control_name),
        tmit_buffer=tmit_buffer,
    )


def _metadata(timestamp=None):
    return MeasurementMetadata(
        wire_name="WS31",
        buffer_number=7,
        area="LTUH",
        beampath="SC_HXR",
        detectors=["LBLM32A"],
        default_detector="LBLM32A",
        scan_ranges={"x": (100, 200), "y": (300, 400)},
        timestamp=timestamp,
        active_profiles=["x", "y"],
        install_angle=45.0,
    )


def _collection_result(timestamp=datetime(2026, 12, 1, 10, 15, 0)):
    return WireMeasurementCollectionResult(
        raw_data={"WS31": np.arange(5.0), "LBLM32A": np.ones(5)},
        metadata=_metadata(timestamp),
    )


def _survey_result():
    return TMITSurveyResult(
        collection=_collection_result(),
        scan_mode="otf",
        wire_z=1409.7,
        configured_upstream=["BPMEM4"],
        configured_downstream=["BPMDD"],
        bpms={
            "BPMEM4": SurveyBPM(
                order=0,
                area="LTUH",
                control_name="BPMS:LTUH:680",
                z=1407.5,
                tmit=np.array([1.0, 2.0, np.nan]),
            ),
            "BPMDD": SurveyBPM(
                order=1,
                area="DMPH",
                control_name="BPMS:DMPH:693",
                error="no data",
            ),
        },
    )


# --- read_bpm_tmit ---------------------------------------------------------


def test_read_bpm_tmit_records_data_errors_and_order():
    buffer = MagicMock()
    bpms = {
        "BPMA": _bpm("BPMS:A:1", data=np.array([1.0, 2.0, 3.0])),
        "BPMB": _bpm("BPMS:B:1", raises=TypeError("bad read")),
        "BPMC": _bpm("BPMS:C:1", data=np.full(3, np.nan)),
        "BPMD": _bpm("BPMS:D:1", data=None),
    }

    out = read_bpm_tmit(buffer, bpms, retries=2, retry_delay=0.5)

    assert list(out) == ["BPMA", "BPMB", "BPMC", "BPMD"]
    assert [b.order for b in out.values()] == [0, 1, 2, 3]
    np.testing.assert_array_equal(out["BPMA"].tmit, [1.0, 2.0, 3.0])
    assert out["BPMA"].error is None
    assert out["BPMA"].control_name == "BPMS:A:1"
    assert out["BPMB"].tmit is None
    assert out["BPMB"].error == "TypeError: bad read"
    assert out["BPMC"].tmit is None and out["BPMC"].error == "no data"
    assert out["BPMD"].tmit is None and out["BPMD"].error == "no data"
    bpms["BPMA"].tmit_buffer.assert_called_once_with(
        buffer, pad=True, retries=2, retry_delay=0.5
    )


# --- collection ------------------------------------------------------------


def test_survey_read_runs_after_regular_read_and_before_release():
    calls = []
    buffer = MagicMock()
    buffer.release.side_effect = lambda: calls.append("release")
    bpm = _bpm()
    bpm.tmit_buffer.side_effect = lambda *a, **k: calls.append("tmit") or np.ones(2)

    col = TMITSurveyOTFCollection.model_construct(
        survey_bpms={"BPMEM4": bpm},
        survey_retries=0,
        survey_retry_delay=1.0,
        logger=MagicMock(),
    )
    Base = BaseWireMeasurementCollection
    with (
        patch.object(Base, "_reserve_buffer", return_value=buffer),
        patch.object(Base, "_create_device_dictionary", return_value={}),
        patch.object(Base, "_create_metadata", return_value=_metadata()),
        patch.object(OTFWireMeasurementCollection, "_run_collection_scan"),
        patch.object(
            Base,
            "_get_data_from_buffer",
            side_effect=lambda: calls.append("regular") or {"WS31": np.arange(2.0)},
        ),
    ):
        result = col.measure()

    assert calls == ["regular", "tmit", "release"]
    assert set(result.raw_data) == {"WS31"}
    np.testing.assert_array_equal(col.survey_bpm_data["BPMEM4"].tmit, [1.0, 1.0])


@pytest.mark.parametrize(
    "cls, mode", [(TMITSurveyOTFCollection, "otf"), (TMITSurveyStepCollection, "step")]
)
def test_survey_result_records_mode_wire_and_configured_set(cls, mode):
    wire = SimpleNamespace(
        z_location=1409.7,
        metadata=SimpleNamespace(
            tmitloss=SimpleNamespace(upstream=["BPMEM4"], downstream=["BPMDD"])
        ),
    )
    col = cls.model_construct(beam_profile_device=wire)
    col._survey_bpm_data = {
        "BPMEM4": SurveyBPM(order=0, area="LTUH", control_name="BPMS:LTUH:680")
    }

    survey = col.survey_result(_collection_result())

    assert survey.scan_mode == mode
    assert survey.wire_z == 1409.7
    assert survey.configured_upstream == ["BPMEM4"]
    assert survey.configured_downstream == ["BPMDD"]
    assert list(survey.bpms) == ["BPMEM4"]


def test_survey_result_without_configured_set():
    wire = SimpleNamespace(z_location=None, metadata=SimpleNamespace(tmitloss=None))
    col = TMITSurveyOTFCollection.model_construct(beam_profile_device=wire)

    survey = col.survey_result(_collection_result())

    assert survey.configured_upstream is None
    assert survey.configured_downstream is None
    assert survey.bpms == {}


def test_create_tmit_survey_collection_rejects_unknown_mode():
    with pytest.raises(ValueError, match="Unknown scan_mode"):
        create_tmit_survey_collection(
            scan_mode="fast", beam_profile_device=None, beampath="SC_HXR", bpms={}
        )


# --- HDF5 ------------------------------------------------------------------


def test_h5_round_trip():
    original = _survey_result()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "survey.h5"
        original.save_to_h5(path)
        loaded = load_tmit_survey(path)

    assert loaded.scan_mode == "otf"
    assert loaded.wire_z == 1409.7
    assert loaded.configured_upstream == ["BPMEM4"]
    assert loaded.configured_downstream == ["BPMDD"]
    assert set(loaded.bpms) == {"BPMEM4", "BPMDD"}
    em4, dd = loaded.bpms["BPMEM4"], loaded.bpms["BPMDD"]
    np.testing.assert_array_equal(em4.tmit, [1.0, 2.0, np.nan])
    assert (em4.order, em4.area, em4.z, em4.error) == (0, "LTUH", 1407.5, None)
    assert (dd.order, dd.tmit, dd.z, dd.error) == (1, None, None, "no data")
    meta = loaded.collection.metadata
    assert meta.wire_name == "WS31"
    assert meta.scan_ranges == {"x": (100, 200), "y": (300, 400)}
    assert meta.timestamp == datetime(2026, 12, 1, 10, 15, 0)
    np.testing.assert_array_equal(loaded.collection.raw_data["WS31"], np.arange(5.0))


# --- beampath_bpms ---------------------------------------------------------


def test_beampath_bpms_orders_by_area_then_z():
    first_b1 = _bpm(z=1.0)
    areas = {
        "A1": SimpleNamespace(
            bpm_collection=SimpleNamespace(
                bpms={"B2": _bpm(z=5.0), "BX": _bpm(z=None), "B1": first_b1}
            )
        ),
        "A2": SimpleNamespace(bpm_collection=None),
        # Lower z than A1 (different SumL reference) but downstream of A1.
        "A3": SimpleNamespace(
            bpm_collection=SimpleNamespace(bpms={"B3": _bpm(z=0.5), "B1": _bpm(z=99.0)})
        ),
    }
    with patch(
        "slac_devices.reader.create_beampath",
        return_value=SimpleNamespace(areas=areas),
    ) as create:
        bpms = beampath_bpms("SC_HXR")

    create.assert_called_once_with("SC_HXR", device_types={"bpms"})
    assert list(bpms) == ["B1", "B2", "BX", "B3"]
    assert bpms["B1"] is first_b1


def test_beampath_bpms_raises_when_empty():
    areas = {"A1": SimpleNamespace(bpm_collection=None)}
    with patch(
        "slac_devices.reader.create_beampath",
        return_value=SimpleNamespace(areas=areas),
    ):
        with pytest.raises(LookupError, match="No BPMs"):
            beampath_bpms("SC_HXR")
