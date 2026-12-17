"""AS-11 research only. No automatic transfer of coefficients across sites.

Run: python -m arborscan_science.anchorage < research/examples/anchorage_demo.json
Profiles must be independently supplied. No production lookup or default table.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys


CONIFER_METHOD_ID = 'conifer_anchorage_v1'
# Lundström et al. (2007), Table 4, Finnish series, footnote 3.
# DBH range (cm), slope (N m / m³), slope (N m / kg fresh stem).
_FINNISH = {'Pinus sylvestris': (14, 23, 36000, 130),
            'Picea abies': (16, 23, 33000, 110)}


def conifer_example(request, tree_height_m):
    """Reproduce a selected foreign study, never a local calibration.

    Height is resolved from the immutable reference by the server. DBH is
    separate from the diameter of the section being checked for breakage.
    """
    if not isinstance(request, dict):
        raise ValueError('Укажите параметры экспериментального расчёта.')
    keys = {'method_id', 'model', 'species', 'dbh_cm', 'source', 'conditions_confirmed'}
    model = request.get('model')
    if model == 'fi_mass':
        keys.add('fresh_stem_mass_kg')
    species = request.get('species')
    if (set(request) != keys or request.get('method_id') != CONIFER_METHOD_ID
            or model not in ('fi_d2h', 'fi_mass', 'pl_dbh')
            or not isinstance(species, str) or species not in _FINNISH
            or (model == 'pl_dbh' and species != 'Pinus sylvestris')):
        raise ValueError('Проверьте вид дерева, метод и состав входных данных.')
    if request['conditions_confirmed'] is not True or not _text(request['source']):
        raise ValueError('Укажите источник обмеров и подтвердите условия модели.')
    dbh = request['dbh_cm']
    if not _positive(tree_height_m) or tree_height_m <= 1.3 or not _positive(dbh):
        raise ValueError('Нужны высота дерева более 1,3 м и диаметр в коре на высоте 1,3 м.')
    low, high, b, creg = _FINNISH[species]
    if model == 'pl_dbh':
        low, high = 12, 43
        if not 15 <= tree_height_m <= 30:
            raise ValueError('Польская выборка ограничена высотой 15–30 м.')
    if not low <= dbh <= high:
        raise ValueError(f'Диаметр на 1,3 м должен быть в диапазоне {low}–{high} см.')
    doi = '10.1093/treephys/27.9.1217'
    d = dbh / 100
    if model == 'fi_d2h':
        moment = b * d**2 * tree_height_m
    elif model == 'fi_mass':
        mass = request['fresh_stem_mass_kg']
        if not _positive(mass):
            raise ValueError('Укажите свежую массу ствола с корой без ветвей, кг.')
        moment = creg * mass
    else:
        # Kałuża (2012), Fig. 1. Power fit in kNm, D in metres.
        doi = '10.2478/v10111-012-0013-5'
        moment = 1000 * 1072.2 * d**2.1616
    if not _positive(moment):
        raise ValueError('Момент вывала вне численного диапазона.')
    return dict(method_id=CONIFER_METHOD_ID, model=model, species=species,
                source_doi=doi, tree_height_m=tree_height_m, moment_nm=moment,
                field_validated=False)


def _positive(x):
    return type(x) in (int, float) and 0 < x <= sys.float_info.max


def _text(x):
    return isinstance(x, str) and 0 < len(x.strip()) <= 160 and x.strip().lower() not in {
        'unknown', 'none', 'n/a', 'неизвестно', '?'
    }


def _missing(reason, *fields):
    return dict(status=reason, fields=list(fields), root_resistance=None, field_validated=False)


def estimate_anchorage(tree, profiles=()):
    """Select one compatible through-origin green-stem-mass regression.

    Input DBH is measured over bark. Form factor and fresh density must refer
    to the same whole stem over bark, excluding branches, foliage and roots.
    Never infer rootable depth from weather layers or root health from a photo.
    """
    if not isinstance(tree, dict):
        return _missing('invalid_tree')
    keys = ('region', 'species', 'site', 'soil', 'ground_state', 'direction_class')
    missing = [k for k in (*keys, 'survey_source') if not _text(tree.get(k))]
    missing += [k for k in ('dbh_m', 'height_m', 'rootable_depth_cm') if not _positive(tree.get(k))]
    missing += [k for k in ('species_confirmed', 'dbh_field_verified', 'site_verified')
                if tree.get(k) is not True]
    if missing:
        return _missing('needs_field_data', *missing)
    if tree['site'] != 'forest_interior' or tree.get('root_condition') != 'assessed_intact':
        return _missing('outside_forest_model', 'site', 'root_condition')
    if tree['soil'] not in ('A', 'B', 'C', 'D') or tree['ground_state'] not in (
            'unfrozen', 'frozen', 'waterlogged'):
        return _missing('unsupported_site_class', 'soil', 'ground_state')
    depth = 'shallow' if tree['rootable_depth_cm'] < 80 else 'deep'
    matches = [p for p in profiles if isinstance(p, dict) and p.get('depth') == depth
               and all(tree[k] == p.get(k) for k in keys)]
    if not matches:
        return _missing('no_matching_calibration')
    if len(matches) != 1:
        return _missing('ambiguous_calibration')
    profile = matches[0]
    if not all(_text(profile.get(k)) for k in ('id', 'source')) or len(profile['id']) > 64:
        return _missing('missing_profile_source')
    if profile.get('basis') != 'whole_green_stem_over_bark':
        return _missing('incompatible_mass_basis')
    for key in ('form_factor', 'fresh_density_kg_m3', 'creg_nm_kg'):
        if not _positive(profile.get(key)):
            return _missing('invalid_coefficient', key)

    def within(key, value):
        low, high = profile.get('min_' + key), profile.get('max_' + key)
        return _positive(low) and _positive(high) and low <= value <= high

    d, h = tree['dbh_m'], tree['height_m']
    if h <= 1.3 or not within('dbh_m', d) or not within('height_m', h):
        return _missing('outside_tree_range')
    volume = math.pi / 4 * d * d * h * profile['form_factor']
    mass = volume * profile['fresh_density_kg_m3']
    if not _positive(volume) or not _positive(mass) or not within('mass_kg', mass):
        return _missing('unsupported_stem_mass')
    moment = mass * profile['creg_nm_kg']
    if not _positive(moment):
        return _missing('invalid_moment')
    evidence = {'tree': tree, 'profile': profile}
    raw = json.dumps(evidence, allow_nan=False, sort_keys=True, separators=(',', ':'))
    digest = hashlib.sha256(raw.encode()).hexdigest()
    return dict(
        status='research_scenario', field_validated=False, method='green_stem_anchorage_v1',
        evidence_sha256=digest, profile_id=profile['id'], depth_class=depth,
        stem_volume_m3=volume, green_stem_mass_kg=mass, creg_nm_kg=profile['creg_nm_kg'],
        root_resistance=dict(value=moment, unit='N m', origin='scenario_assumption',
                             source=f"Исследовательский расчёт по массе ствола. {profile['id']}. "
                                    f"{profile['source']}. SHA256 {digest}"))


if __name__ == '__main__':
    data = json.load(sys.stdin)
    print(json.dumps(estimate_anchorage(data['tree'], data.get('profiles', [])),
                     ensure_ascii=False, indent=2, allow_nan=False))
