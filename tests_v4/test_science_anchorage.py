"""AS-11: synthetic data only. No fitted coefficients for Belarus."""
import json
import math
from pathlib import Path

import pytest

from arborscan_science.anchorage import estimate_anchorage
from arborscan_science.section import CRITICAL_METHOD_ID, section_capacity
from tests_v4.test_science_section_capacity import scenario


@pytest.fixture
def example():
    data = json.loads((Path(__file__).parents[1] / 'research/examples/anchorage_demo.json').read_bytes())
    return data['tree'], data['profiles'][0]


def test_mass_and_threshold_round_trip(example):
    tree, profile = example
    r = estimate_anchorage(tree, [profile])
    assert r['depth_class'] == 'deep'
    assert r['stem_volume_m3'] == pytest.approx(math.pi * .1**2 * 15 * .5)
    assert r['green_stem_mass_kg'] == pytest.approx(60 * math.pi)
    root = r['root_resistance']
    assert root['value'] == pytest.approx(6000 * math.pi)
    assert root['origin'] == 'scenario_assumption' and r['evidence_sha256'] in root['source']
    assert r['field_validated'] is False
    values = scenario()
    values.update(root_resistance=root, critical_wind=dict(method_id=CRITICAL_METHOD_ID, include_report_wind=False),
                  section_height=dict(value=1.3, unit='m', origin='scenario_assumption', source='synthetic'),
                  wind_drag_coefficient=dict(value=.4, unit='1', origin='scenario_assumption', source='synthetic'))
    wind = dict(crown_width_m=4, crown_height_m=6, crown_base_height_m=9)
    result = section_capacity(values, wind_source=wind)
    speed = result['critical_wind']['uprooting_m_s']
    assert speed**2 * .6 * .4 * (6 * math.pi) * 12 == pytest.approx(6000 * math.pi)
    assert result['field_validated'] is False


@pytest.mark.parametrize('delta', [
    {'dbh_m': None}, {'dbh_m': True}, {'height_m': float('nan')}, {'species_confirmed': False},
    {'dbh_field_verified': False}, {'rootable_depth_cm': 79.9}, {'region': 'BY'},
    {'site': 'street'}, {'site': 'forest_edge'}, {'soil':'B'}, {'root_condition':'unknown'},
    {'root_condition':'decay'}, {'ground_state':'frozen'}, {'direction_class':'other'},
    {'species':'Other'}, {'site_verified': False}, {'dbh_m': .31}, {'height_m': 21},
])
def test_no_extrapolation_or_fallback(example, delta):
    tree, p = example
    assert estimate_anchorage(dict(tree, **delta), [p])['root_resistance'] is None


@pytest.mark.parametrize('delta', [
    {'max_mass_kg': 0}, {'max_mass_kg': 188}, {'min_mass_kg': 189}, {'source': ''},
    {'basis': 'dry_mass'}, {'form_factor': -1}, {'fresh_density_kg_m3': 0},
    {'creg_nm_kg': float('inf')}, {'creg_nm_kg': None},
])
def test_profile_quality(example, delta):
    tree, p = example
    assert estimate_anchorage(tree, [dict(p, **delta)])['root_resistance'] is None


def test_selection_and_missing_data(example):
    tree, p = example
    assert estimate_anchorage(tree)['status'] == 'no_matching_calibration'
    assert estimate_anchorage(tree, [p, p])['status'] == 'ambiguous_calibration'
    assert estimate_anchorage(tree, [dict(p, soil='C'), p]) == estimate_anchorage(tree, [p])
    missing = estimate_anchorage({'soil_layers':[{'moisture':0.24}]})
    assert {'dbh_m','species_confirmed','rootable_depth_cm'} <= set(missing['fields'])
    assert missing['root_resistance'] is None
    t = dict(tree, rootable_depth_cm=79.99)
    assert estimate_anchorage(t, [dict(p, depth='shallow')])['depth_class'] == 'shallow'
