import json
from pathlib import Path

import pytest

from arborscan_science.species_reference import latvian_stem_example, lookup_reference
from arborscan_v4.species_profiles import get_mechanical_profile


def test_catalog_is_research_only_and_traceable():
    data = json.loads((Path(__file__).resolve().parents[1] / "arborscan_science" /
                       "by_species_v1.json").read_text(encoding="utf-8"))
    rows = data["species"]
    assert len(rows) == len({r["scientific_name"] for r in rows}) == 10
    assert len(data["volume_model"]["groups"]) == 7
    assert sum(bool(r["anchorage_example"]) for r in rows) == 2
    assert sum(bool(r["hwind_example"]) for r in rows) == 3
    for row in rows:
        name = row["scientific_name"]
        item = lookup_reference(name)
        assert not item["automatic_use"] and not item["field_validated"]
        assert not get_mechanical_profile(name)["available"]
        assert all(v is None for v in row["belarus"].values())
        for part in ("basic_wood", "fresh_wood", "static_bending", "hwind_example",
                     "anchorage_example"):
            if row[part]:
                assert data["sources"][row[part]["source"]]["url"].startswith("https://")
        assert row["static_bending"]["at_12_pct_mpa"] > row["static_bending"]["at_least_30_pct_mpa"]


def test_identity_and_distinct_bases():
    row = lookup_reference("  PINUS   sylvestris ")["reference"]
    assert row["basic_wood"]["trunk_kg_m3"] == 440
    assert row["fresh_wood"]["kg_m3"] == 863
    assert row["hwind_example"]["green_stem_kg_m3"] == 850
    assert row["anchorage_example"]["creg_nm_per_kg"] == 130
    row["fresh_wood"]["kg_m3"] = 0
    assert lookup_reference("Pinus sylvestris")["reference"]["fresh_wood"]["kg_m3"] == 863
    assert lookup_reference("Betula pendula")["reference"]["hwind_example"]["taxon"] == "Betula sp."
    assert lookup_reference("Picea abies")["reference"]["anchorage_example"]["creg_nm_per_kg"] == 110


@pytest.mark.parametrize("name", [None, "сосна", "Betula", "Betula pubescens",
                                  "Alnus incana", "Populus × canadensis"])
def test_no_related_species_fallback(name):
    assert lookup_reference(name) is None
    with pytest.raises(ValueError, match="unsupported_species"):
        latvian_stem_example(name, dbh_cm=20, stem_length_m=18)


@pytest.mark.parametrize("name,volume", [
    ("Pinus sylvestris", 0.26902888748), ("Picea abies", 0.28129032606),
    ("Betula pendula", 0.26111582730), ("Quercus robur", 0.28161499920),
    ("Populus tremula", 0.27776665370), ("Tilia cordata", 0.26111582730),
    ("Acer platanoides", 0.27939956553), ("Populus nigra", 0.27776665370),
    ("Fraxinus excelsior", 0.27939956553), ("Alnus glutinosa", 0.27531656983),
])
def test_silava_examples(name, volume):
    result = latvian_stem_example(name, dbh_cm=20, stem_length_m=18)
    assert result["volume_over_bark_m3"] == pytest.approx(volume, abs=1e-10)
    assert result["form_factor"] == pytest.approx(volume / 0.565486677646)
    assert not result["automatic_use"] and not result["field_validated"]


@pytest.mark.parametrize("d,h", [(0, 20), (True, 20), (20, 1.3), (-1, 25), (20, None),
                                  (float("nan"), 20), (20, float("inf")), (1e300, 30)])
def test_bad_dimensions(d, h):
    with pytest.raises(ValueError):
        latvian_stem_example("Pinus sylvestris", dbh_cm=d, stem_length_m=h)
