"""Reproduce the AS-11 literature comparisons from the repository root.

Run with python -m research.as11_check_by_forestry. No network or field predictions.
"""
import json
from math import pi
from pathlib import Path

from arborscan_science.species_reference import latvian_stem_example, lookup_reference


def compare():
    path = Path(__file__).parent / "evidence" / "as11_by_forestry_and_pulling.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["automatic_use"] is False and data["field_validated_in_belarus"] is False
    by = data["belarus"]
    historical = by["historical_check"]
    assert historical["repealed_by"] == "BY07"
    result = {"status": "research_only", "automatic_use": False}
    examples = []
    for row in historical["rows"]:
        name = row["species"]
        d, h = row["dbh_cm"], row["height_m"]
        latvia = latvian_stem_example(name, dbh_cm=d, stem_length_m=h)
        volume = latvia["volume_over_bark_m3"]
        old_volume = row["m3_per_100"] / 100
        assert not latvia["automatic_use"] and 0 < old_volume < 0.1
        examples.append(dict(species=name, dbh_cm=d, height_m=h,
                             archive_m3=round(old_volume, 5), latvia_m3=round(volume, 5),
                             difference_pct=round(100 * (volume / old_volume - 1), 2)))
    assert len({(e["species"], e["dbh_cm"], e["height_m"]) for e in examples}) == 12
    result["historical_volume_examples"] = examples

    # Empirical fits from figure 1. Diameter in metres, moment in kNm.
    # This fixed comparison does not offer a tree-specific estimate.
    fits = data["polish_power_fits"]["rows"]
    assert all(r["dbh_cm"][0] <= 20 <= r["dbh_cm"][1] for r in fits)
    moments = {r["species"]: round(r["a"] * 0.20 ** r["exponent"], 2) for r in fits}
    assert moments == {"Pinus sylvestris": 33.07, "Quercus robur": 79.70,
                       "Alnus glutinosa": 35.66}
    result["polish_fit_at_20_cm_knm"] = moments

    sites = data["birch"]["sites"]
    assert len({r["site"] for r in sites}) == 12
    assert sum(r["n"] for r in sites) == 71 and sum(r["breaks"] for r in sites) == 9
    clean = [r for r in sites if r["breaks"] == 0]
    assert sum(r["n"] for r in clean) == 40
    result["birch_sites_without_breakage"] = [r["site"] for r in clean]
    result["birch_site_mean_range_knm"] = [
        f(r["mean_bbm_sf_knm"] for r in clean) for f in (min, max)
    ]
    assert len(data["maple"]["trees"]) == 2 and data["lime"]["destructive"] is False
    assert data["poplar"]["peak_knm"] is None and data["aspen"]["peak_knm"] is None
    result["alder_volume_review_ids"] = [
        row["id"] for row in by["alder"]["trees"]
        if row["volume_m3"] > pi / 4 * (row["dbh_cm"] / 100) ** 2 * row["height_m"]
    ]
    taxa = {r["species"] for r in fits}
    taxa.update(data[key]["species"] for key in
                ("birch", "maple", "lime", "aspen", "poplar", "ash", "spruce"))
    assert len(taxa) == 10
    for name in taxa:
        entry = lookup_reference(name)
        assert not entry["automatic_use"] and entry["reference"]["belarus"]["creg_nm_per_kg"] is None
    return result


if __name__ == "__main__":
    print(json.dumps(compare(), ensure_ascii=False, indent=2))
