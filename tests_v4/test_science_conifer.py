import math

import pytest

from arborscan_science.section import ScienceInputError, section_capacity
from tests_v4.test_science_section_capacity import scenario


def calculate(species='Pinus sylvestris', model='fi_d2h', *, mor=50e6, height=20,
              dbh=20, updates=None, **options):
    root = dict(method_id='conifer_anchorage_v1', model=model, species=species,
                dbh_cm=dbh, source='Synthetic study comparison', conditions_confirmed=True)
    root.update(updates or {})
    inputs = scenario(mor=mor)
    inputs.update(section_height=dict(value=1.3, unit='m', origin='measured', source='DEMO'),
                  wind_drag_coefficient=dict(value=.4, unit='1', origin='external_prior', source='DEMO'),
                  critical_wind=dict(method_id='static_crown_thresholds_v1', include_report_wind=True),
                  root_model=root)
    inputs.update(options)
    source = dict(crown_width_m=6, crown_height_m=10, crown_base_height_m=5,
                  tree_height_m=height, speeds_m_s={'ordinary': 10, 'gust': 15},
                  weather={'source': 'DEMO'})
    return section_capacity(inputs, wind_source=source)


@pytest.mark.parametrize('species,model,expected', [
    ('Pinus sylvestris', 'fi_d2h', 28800), ('Picea abies', 'fi_d2h', 26400),
    ('Pinus sylvestris', 'fi_mass', 28600), ('Picea abies', 'fi_mass', 24200),
    ('Pinus sylvestris', 'pl_dbh', 33066.04416783),
])
def test_control_cases(species, model, expected):
    update = dict(fresh_stem_mass_kg=220) if model == 'fi_mass' else {}
    result = calculate(species, model, updates=update)
    t = result['critical_wind']
    assert result['root_capacity_nm'] == pytest.approx(expected)
    assert result['root_estimate']['field_validated'] is False
    assert result['critical_wind_m_s'] is None
    scale = .6 * .4 * 15 * math.pi
    assert scale * 10 * t['uprooting_m_s']**2 == pytest.approx(expected)
    assert scale * 8.7 * t['stem_break_m_s']**2 == pytest.approx(math.pi * .2**3 * 50e6 / 32)
    assert t['lower_threshold'] == 'uprooting'
    assert result['wind_load']['gust']['moment_nm'] == pytest.approx(scale * 225 * 8.7)


def test_compare_speeds_instead_of_moments_and_resolve_near_tie():
    # 26 kNm at the section is below 28.8 kNm at ground, but has a shorter arm.
    def strength(moment):
        return moment * 32 / (math.pi * .2**3)

    assert calculate(mor=strength(26000))['critical_wind']['lower_threshold'] == 'uprooting'
    assert calculate(mor=strength(20000))['critical_wind']['lower_threshold'] == 'stem_break'
    assert calculate(mor=strength(28800 * .87))['critical_wind']['lower_threshold'] == 'within_0.01'


@pytest.mark.parametrize('kwargs', [
    dict(species='Picea abies', model='pl_dbh'), dict(species='Pinus nigra'),
    dict(species='Picea abies', dbh=15), dict(dbh=23.01), dict(dbh=True),
    dict(model='pl_dbh', height=30.1), dict(model='pl_dbh', height=14.9),
    dict(model='fi_mass'), dict(model='fi_mass', updates=dict(fresh_stem_mass_kg=-1)),
    dict(model='fi_mass', updates=dict(fresh_stem_mass_kg=float('inf'))),
    dict(updates=dict(source='')), dict(updates=dict(conditions_confirmed=1)),
    dict(updates=dict(fresh_stem_mass_kg=220)), dict(updates=dict(method_id='unknown')),
    dict(root_resistance={}), dict(height=None), dict(height=1.3),
])
def test_invalid_or_ambiguous_request(kwargs):
    with pytest.raises(ScienceInputError):
        calculate(**kwargs)


def test_model_requires_thresholds():
    data = scenario()
    data['root_model'] = {}
    with pytest.raises(ScienceInputError, match='пороги'):
        section_capacity(data)
