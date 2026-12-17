"""Audit only coverage, never export or install parameter tables.

Usage: python research/as11_anchorage_check.py path/to/ForestGALES_2.5
"""
import argparse
import hashlib
import json
from pathlib import Path


def coverage(folder, code):
    path = folder / 'SpeciesParamFiles' / (code + 'Parameters.txt')
    raw = path.read_bytes()
    lines = raw.decode('latin1').splitlines()
    if (len(lines) != 76 or lines[1].strip() != code or
            'Maximum stem weight' not in lines[59]):
        raise ValueError(f'Unexpected file structure: {code}')
    supported = []
    for group_index, group in enumerate('ABCD'):
        start = 60 + group_index * 4
        if 'Soil-' + group not in lines[start]:
            raise ValueError(f'Unexpected soil group in {code}')
        for depth_index, depth in enumerate(('shallow', 'deep'), 1):
            # Third column is a user profile, not a third measured depth.
            if float(lines[start + depth_index]) > 0:
                supported.append(group + '_' + depth)
    return dict(sha256=hashlib.sha256(raw).hexdigest(),
                cells_with_positive_maximum=supported, cells_examined=8)


def compare():
    # Lundström et al. (2007), Tables 1 and 4. Illustrative trees only.
    # Mass coefficients in kN m/kg; geometric coefficients in kN m/m³.
    return [
        dict(study=study, species=species, dbh_m=d, height_m=h, assumed_stem_mass_kg=m,
             by_mass_nm=round(1000 * mass_slope * m, 3),
             by_dimensions_nm=round(1000 * size_slope * d**2 * h, 3))
        for study, species, d, h, m, mass_slope, size_slope in (
            ('FI_table4', 'Pinus sylvestris', .20, 20, 220, .13, 36),
            ('FI_table4', 'Picea abies', .20, 20, 220, .11, 33),
            ('CH_table1', 'Picea abies', .40, 30, 1200, .162, 41.9),
        )
    ]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    folder = parser.parse_args().folder
    print(json.dumps({
        'scope': 'Coverage metadata only. Published regressions on synthetic inputs. No Belarus calibration.',
        'forestgales_2_5': {code: coverage(folder, code) for code in ('SP','NS','BE','BN')},
        'source': 'https://doi.org/10.1093/treephys/27.9.1217',
        'independent_examples': compare()
    }, indent=2))
