"""Independent SI checks for the first supported scientific scenario.

No tree, field accuracy, beta, root capacity or wind probability is inferred.
"""
import copy
import math
import unittest

from arborscan_science.section import ScienceInputError, section_capacity


def scenario(diameter=0.2, mor=50_000_000.0):
    return {
        'schema_version': 1,
        'diameter': {'value': diameter, 'unit': 'm',
                     'origin': 'scenario_assumption', 'source': 'DEMO known circular section'},
        'effective_mor': {'value': mor, 'unit': 'Pa',
                          'origin': 'scenario_assumption', 'source': 'DEMO supplied effective bending strength'},
        'section_model': 'healthy_solid_circular',
        'strength_definition': 'Effective MOR supplied; modifiers are already included once.',
    }


class CircularSectionCapacityTests(unittest.TestCase):
    def test_calm_thresholds_and_stem_height_sensitivity(self):
        def p(value, unit):
            return dict(value=value, unit=unit, origin='scenario_assumption', source='synthetic')
        values = scenario(mor=40e6)
        values.update(section_height=p(1.3, 'm'), wind_drag_coefficient=p(.4, '1'),
                      critical_wind=dict(method_id='static_crown_thresholds_v1', include_report_wind=True),
                      root_resistance=p(20000, 'N m'))
        source = dict(crown_width_m=750 / 112.5, crown_height_m=436 / 112.5,
                      crown_base_height_m=5.28 - 218 / 112.5, speeds_m_s=dict(ordinary=0, gust=None), weather={})
        result = section_capacity(values, wind_source=source)
        first = result['critical_wind']
        self.assertEqual(result['wind_load']['ordinary']['moment_nm'], 0)
        self.assertAlmostEqual(first['stem_break_m_s']**2 * 486.52185579489606 / 5.01**2, 10000 * math.pi)
        self.assertAlmostEqual(first['uprooting_m_s']**2 * .24 * 20.29236143652074 * 5.28, 20000)
        second = section_capacity(dict(values, section_height=p(0,'m')), wind_source=source)['critical_wind']
        self.assertLess(second['stem_break_m_s'], first['stem_break_m_s'])
        self.assertEqual(second['uprooting_m_s'], first['uprooting_m_s'])
        for bad in [None, p(-1,'N m'), p(0,'N m'), p(10,'N'), p(float('inf'),'N m'),
                    dict(p(5,'N m'),source=' '), dict(p(5,'N m'),origin='soil_moisture')]:
            with self.subTest(bad=bad), self.assertRaises(ScienceInputError):
                section_capacity(dict(values, root_resistance=bad), wind_source=source)
        for config in [None, {}, dict(values['critical_wind'], include_report_wind=1),
                       dict(values['critical_wind'], method_id='unknown')]:
            with self.subTest(config=config), self.assertRaises(ScienceInputError):
                section_capacity(dict(values, critical_wind=config), wind_source=source)
        with self.assertRaises(ScienceInputError):
            section_capacity(dict(scenario(), root_resistance=p(10,'N m')))

    def test_known_circle_independent_section_modulus(self):
        result = section_capacity(scenario())
        # Closed-form diameter expression, independent of the I/radius implementation.
        expected = math.pi * 50_000_000 * .2**3 / 32
        self.assertAlmostEqual(result['capacity_nm'], expected, places=8)
        self.assertEqual(result['unit'], 'N m')
        self.assertEqual(result['method_id'], 'healthy_circular_section_mor_v1')
        self.assertEqual(result['validation_status'], 'scenario_software_only')
        self.assertIsNone(result['uncertainty_interval'])

    def test_explicit_moment_comparison_and_legacy_shape(self):
        value = scenario(mor=40_000_000)
        self.assertNotIn('load_comparison', section_capacity(value))
        value.update(
            section_height={'value': 0, 'unit': 'm', 'origin': 'scenario_assumption',
                            'source': 'Basal section'},
            applied_moment={'value': 10_000, 'unit': 'N m', 'origin': 'scenario_assumption',
                            'source': 'Explicit reference scenario'},
        )
        result = section_capacity(value)['load_comparison']
        self.assertEqual(result['section_height_m'], 0)
        self.assertEqual(result['applied_moment_nm'], 10_000)
        self.assertAlmostEqual(result['capacity_to_load_ratio'], math.pi)
        value['applied_moment']['value'] = 0
        with self.assertRaises(ScienceInputError):
            section_capacity(value)
        value.pop('applied_moment')
        with self.assertRaises(ScienceInputError):
            section_capacity(value)

    def test_diameter_cubed_and_strength_linear(self):
        a = section_capacity(scenario())['capacity_nm']
        self.assertAlmostEqual(section_capacity(scenario(.4))['capacity_nm'], 8*a)
        self.assertAlmostEqual(section_capacity(scenario(mor=25_000_000))['capacity_nm'], .5*a)

    def test_input_is_not_mutated_and_content_hash_is_stable(self):
        value = scenario(); before = copy.deepcopy(value)
        first = section_capacity(value)
        second = section_capacity(dict(reversed(list(value.items()))))
        self.assertEqual(value, before)
        self.assertEqual(first['input_sha256'], second['input_sha256'])
        self.assertNotEqual(first['input_sha256'], section_capacity(scenario(.21))['input_sha256'])

    def test_no_derived_beta_general_wind_or_safe_verdict(self):
        result = section_capacity(scenario())
        for key in ['beta_kg_s', 'critical_wind_m_s', 'root_capacity_nm', 'annual_failure_probability']:
            self.assertIsNone(result[key])
        self.assertFalse(result['field_validated'])
        self.assertTrue(result['limitations'])

    def test_invalid_numeric_inputs(self):
        for bad in [0, -1, True, '0.2', None, float('nan'), float('inf')]:
            for field in ['diameter', 'effective_mor']:
                data = scenario(); data[field]['value'] = bad
                with self.subTest(field=field, value=str(bad)):
                    with self.assertRaises(ScienceInputError): section_capacity(data)

    def test_si_units_and_provenance_required(self):
        for field, unit in [('diameter', 'cm'), ('effective_mor', 'MPa')]:
            data = scenario(); data[field]['unit'] = unit
            with self.assertRaises(ScienceInputError): section_capacity(data)
        for field in ['diameter', 'effective_mor']:
            for key in ['source', 'origin']:
                data = scenario(); data[field].pop(key)
                with self.assertRaises(ScienceInputError): section_capacity(data)

    def test_untrusted_structure_never_bypasses_validation(self):
        for origin in [[], {}, 1, True]:
            data = scenario(); data['diameter']['origin'] = origin
            with self.subTest(origin=str(origin)):
                with self.assertRaises(ScienceInputError): section_capacity(data)
        for field in ['beta_kg_s', 'capacity_nm', 'verified']:
            data = scenario(); data[field] = 123
            with self.assertRaises(ScienceInputError): section_capacity(data)

    def test_domain_unknown_or_defective_section_cannot_be_silently_healthy(self):
        for model in ['unknown', 'hollow', 'decayed', 'dbh', None]:
            data = scenario(); data['section_model'] = model
            with self.assertRaises(ScienceInputError): section_capacity(data)
        data = scenario(); data['strength_definition'] = ''
        with self.assertRaises(ScienceInputError): section_capacity(data)

    def test_unknown_uncertainty_is_not_zero_and_bad_uncertainty_is_rejected(self):
        data = scenario(); data['diameter']['uncertainty'] = None
        self.assertIsNone(section_capacity(data)['uncertainty_interval'])
        data['diameter']['uncertainty'] = -1
        with self.assertRaises(ScienceInputError): section_capacity(data)

    def test_overflow_underflow_and_unknown_schema_are_explicit_errors(self):
        for d, mor in [(1e200, 1e200), (1e-200, 1e-200)]:
            with self.assertRaises(ScienceInputError): section_capacity(scenario(d, mor))
        data = scenario(); data['schema_version'] = 999
        with self.assertRaises(ScienceInputError): section_capacity(data)


if __name__ == '__main__':
    unittest.main()
