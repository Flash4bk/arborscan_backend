"""AS-11 research only. No automatic transfer of coefficients across sites.

Run: python -m arborscan_science.anchorage < research/examples/anchorage_demo.json
Profiles must be independently supplied. No production lookup or default table.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys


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
