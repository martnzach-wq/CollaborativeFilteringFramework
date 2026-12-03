"""Measure-specific transfer bands (D69): recomputed from the ABM light cross test, they equal the stored constant.
Needs the KNOWING SD model (KNOWING_SD_MODEL); skipped without it."""

import os
from pathlib import Path

import pytest

SD = Path(
    os.environ.get("KNOWING_SD_MODEL", Path(__file__).resolve().parents[2] / "knowing-integrated-sd-model")
)
pytestmark = pytest.mark.skipif(not (SD / "abm_base_year").exists(), reason="SD model not found")


def test_measure_bands_reproduce_the_constant():
    from regsim.causal import sd_knowing as K

    model = K.load(str(SD))
    files = {"TALLINN": "tallinn", "NAPLES": "naples", "SOUTH_WESTPHALIA": "swf"}
    effects = {
        c: K.abm_light_targets(SD / "abm_base_year" / f"abm_light_{f}.csv")[1].xs(2040, level=1)
        for c, f in files.items()
    }
    bands = K.transfer_band_by_measure(model, effects)
    assert set(bands) == set(K.TRANSFER_BAND_BY_MEASURE)
    for ms, (lo, hi) in bands.items():
        assert lo == pytest.approx(K.TRANSFER_BAND_BY_MEASURE[ms][0], abs=0.006)
        assert hi == pytest.approx(K.TRANSFER_BAND_BY_MEASURE[ms][1], abs=0.006)
    assert bands["parking management"][1] < K.TRANSFER_BAND[1] < bands["car occupancy incentives"][1]
