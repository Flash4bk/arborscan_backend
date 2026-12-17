"""Science transport regressions with an isolated, durable fake index.

These do not claim a production database migration or field validation.
"""
import copy
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

OWNER = '11111111-1111-4111-8111-111111111111'
OTHER = '22222222-2222-4222-8222-222222222222'
ANALYSIS = '33333333-3333-4333-8333-333333333333'
SOURCE = '44444444-4444-4444-8444-444444444444'
RESULT = '55555555-5555-4555-8555-555555555555'
IMAGE = 'a' * 64


def inputs():
    return {
        'schema_version': 1,
        'section_model': 'healthy_solid_circular',
        'strength_definition': 'Synthetic effective strength, no added modifiers.',
        'diameter': {'value': .2, 'unit': 'm', 'origin': 'scenario_assumption', 'source': 'Synthetic test'},
        'effective_mor': {'value': 50e6, 'unit': 'Pa', 'origin': 'scenario_assumption', 'source': 'Synthetic test'},
    }


class DiskStore:
    """A new instance rereads files; no process-memory persistence assumption."""
    def __init__(self, directory):
        self.path = Path(directory) / 'index.json'

    def rows(self):
        return json.loads(self.path.read_text()) if self.path.exists() else {}

    def seed(self):
        payload = {'version': 1, 'kind': 'v4', 'report': {'height_m': 12.0, 'beta_kg_s': None},
                   'captured_at': '2026-11-12T00:00:00Z', 'change_source': 'analysis',
                   'image': {'sha256': IMAGE, 'original_base64': 'synthetic-photo'}}
        self.save(OWNER, ANALYSIS, SOURCE, None, payload)

    def get(self, owner, version):
        data = self.rows().get(owner + '/' + version)
        if data is None:
            raise HTTPException(404, 'Report not found')
        return copy.deepcopy(data)

    def save(self, owner, analysis, version, parent, payload):
        rows = self.rows()
        key = owner + '/' + version
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        record = {'owner_id': owner, 'analysis_id': analysis, 'version_id': version,
                  'parent_id': parent, 'payload_sha256': digest,
                  'image_sha256': payload['image']['sha256']}
        if key in rows:
            if rows[key]['record'] != record:
                raise HTTPException(409, 'Idempotency conflict')
            return {'saved': True, 'persisted': True, 'record': record}
        if parent and any(x['record']['owner_id'] == owner and x['record']['parent_id'] == parent
                          for x in rows.values()):
            raise HTTPException(409, 'Revision conflict')
        rows[key] = {'record': record, 'snapshot': payload, 'persisted': True}
        self.path.write_text(json.dumps(rows))
        return {'saved': True, 'persisted': True, 'record': record}


class ScienceHistoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = DiskStore(self.tmp.name)
        self.store.seed()

    def call(self, owner=OWNER, values=None, version=RESULT):
        from arborscan_v4.science_api import save_section_result
        return save_section_result(owner, SOURCE, version, values or inputs(), self.store)

    def test_server_calculates_immutable_child_and_reopens_after_service_recreation(self):
        original = self.store.get(OWNER, SOURCE)
        saved = self.call()
        self.assertIs(saved['saved'], True)
        reopened = DiskStore(self.tmp.name).get(OWNER, RESULT)
        result = reopened['snapshot']['science_result']
        self.assertEqual(result['source_version_id'], SOURCE)
        self.assertEqual(result['source_payload_sha256'], original['record']['payload_sha256'])
        self.assertEqual(result['image_sha256'], IMAGE)
        self.assertEqual(result['capacity_nm'], 39269.90816987242)
        self.assertEqual(len(result['implementation_sha256']), 64)
        self.assertFalse(result['field_validated'])
        self.assertIsNone(result['beta_kg_s'])
        self.assertEqual(self.store.get(OWNER, SOURCE), original)
        self.assertEqual(reopened['snapshot']['report'], original['snapshot']['report'])

    def test_saved_load_comparison_reopens_with_explicit_inputs(self):
        value = inputs()
        value.update(
            section_height={'value': 1.3, 'unit': 'm', 'origin': 'scenario_assumption',
                            'source': 'Synthetic scenario'},
            applied_moment={'value': 10_000, 'unit': 'N m', 'origin': 'scenario_assumption',
                            'source': 'Synthetic loads'},
        )
        saved = self.call(values=value)
        reopened = DiskStore(self.tmp.name).get(OWNER, RESULT)['snapshot']['science_result']
        self.assertEqual(reopened, saved['science_result'])
        self.assertEqual(reopened['input_snapshot'], value)
        self.assertEqual(reopened['load_comparison']['section_height_m'], 1.3)
        self.assertAlmostEqual(reopened['load_comparison']['capacity_to_load_ratio'],
                               reopened['capacity_nm'] / 10_000)

    def _wind_inputs(self, ordinary, gust, *, crown=True, environment=None, length_m=2):
        from arborscan_v4.report_history import validate_snapshot
        from tests_v4.test_environment import conditions
        from tests_v4.test_reference_geometry import v2
        from tests_v4.test_report_history import IMAGE as PHOTO

        source = v2()
        source['reference'].update(length_m=length_m, crown_height=[
            {'x': .5, 'y': .5}, {'x': .5, 'y': .8},
        ] if crown else [])
        source['environment'] = environment or conditions()
        if environment is None:
            source['environment']['weather']['value'].update(
                wind_speed_m_s=ordinary, wind_gust_m_s=gust, wind_direction_deg=270)
        payload = validate_snapshot(json.dumps(source), PHOTO)
        directory = Path(self.tmp.name) / 'wind'
        directory.mkdir()
        self.store = DiskStore(directory)
        self.store.save(OWNER, ANALYSIS, SOURCE, None, payload)

        values = inputs()
        values.update(
            section_height={'value': 1.3, 'unit': 'm', 'origin': 'scenario_assumption',
                            'source': 'Section above the photo tree base'},
            wind_drag_coefficient={'value': .4, 'unit': '1', 'origin': 'scenario_assumption',
                                   'source': 'Synthetic drag example'},
        )
        return values

    def test_conifer_uses_reference_height_and_reopens_without_weather(self):
        values = self._wind_inputs(None, None, length_m=5)
        values.update(critical_wind=dict(method_id='static_crown_thresholds_v1', include_report_wind=False),
                      root_model=dict(method_id='conifer_anchorage_v1', model='fi_d2h',
                                      species='Picea abies', dbh_cm=19, source='demo',
                                      conditions_confirmed=True))
        original = self.store.get(OWNER, SOURCE)
        saved = self.call(values=values)
        result = saved['science_result']
        self.assertEqual(result['root_estimate']['tree_height_m'], 20)
        self.assertAlmostEqual(result['root_capacity_nm'], 33000 * .19**2 * 20)
        self.assertIsNone(result['wind_load']['weather'])
        self.assertEqual(result['critical_wind']['lower_threshold'], 'uprooting')
        self.assertEqual(self.store.get(OWNER, SOURCE), original)
        self.assertEqual(self.call(values=values)['science_result'], result)
        self.assertEqual(DiskStore(Path(self.tmp.name) / 'wind').get(OWNER, RESULT)
                         ['snapshot']['science_result'], result)
        values['root_model']['species'] = 'Pinus sylvestris'
        with self.assertRaises(HTTPException) as error:
            self.call(values=values)
        self.assertEqual(error.exception.status_code, 409)

    def test_reject_injected_tree_height_and_unsupported_species_before_saving(self):
        values = self._wind_inputs(10, 15)
        values['critical_wind'] = dict(method_id='static_crown_thresholds_v1', include_report_wind=True)
        for extra in [dict(tree_height_m=20), dict(species='Pinus nigra'), dict(model='pl_dbh')]:
            values['root_model'] = {**dict(method_id='conifer_anchorage_v1', model='fi_d2h',
                                           species='Pinus sylvestris', dbh_cm=20, source='demo',
                                           conditions_confirmed=True), **extra}
            with self.assertRaises(HTTPException) as error:
                self.call(values=values)
            self.assertEqual(error.exception.status_code, 422)
            self.assertEqual(len(self.store.rows()), 1)

    def test_thresholds_use_distinct_arms_and_preserve_both_versions(self):
        values = self._wind_inputs(10, 15)
        values.update(critical_wind={'method_id': 'static_crown_thresholds_v1', 'include_report_wind': True},
                      root_resistance={'value': 20000, 'unit': 'N m', 'origin': 'scenario_assumption',
                                       'source': 'Synthetic root restraint'})
        original = self.store.get(OWNER, SOURCE)
        result = self.call(values=values)['science_result']
        limits = result['critical_wind']
        self.assertAlmostEqual(limits['root_lever_arm_m'], 5.5)
        self.assertAlmostEqual(result['root_capacity_nm'], 20000)
        force_at_1 = .6 * .4 * math.pi * 9 / 4
        self.assertAlmostEqual(limits['stem_break_m_s']**2 * force_at_1 * 4.2, math.pi / 32 * .2**3 * 50e6)
        self.assertAlmostEqual(limits['uprooting_m_s']**2 * force_at_1 * 5.5, 20000)
        self.assertIsNone(result['critical_wind_m_s'])
        self.assertIsNone(result['annual_failure_probability'])
        self.assertFalse(result['field_validated'])
        self.assertEqual(self.store.get(OWNER, SOURCE), original)
        self.assertEqual(DiskStore(self.store.path.parent).get(OWNER, RESULT)['snapshot']['science_result'], result)
        self.assertEqual(self.call(values=values)['science_result'], result)
        values['root_resistance']['value'] = 25000
        with self.assertRaises(HTTPException) as conflict:
            self.call(values=values)
        self.assertEqual(conflict.exception.status_code, 409)

    def test_threshold_without_weather_or_root_does_not_invent_either(self):
        values = self._wind_inputs(None, None)
        values['critical_wind'] = {'method_id': 'static_crown_thresholds_v1', 'include_report_wind': False}
        result = self.call(values=values)['science_result']
        self.assertGreater(result['critical_wind']['stem_break_m_s'], 0)
        self.assertIsNone(result['critical_wind']['uprooting_m_s'])
        self.assertEqual(result['critical_wind']['uprooting_status'], 'missing_root_resistance')
        self.assertIsNone(result['wind_load']['weather'])
        self.assertIsNone(result['wind_load']['ordinary'])

    def test_thresholds_still_require_calibrated_reference(self):
        values = self._wind_inputs(10, 15, crown=False)
        values['critical_wind'] = {'method_id': 'static_crown_thresholds_v1', 'include_report_wind': False}
        with self.assertRaises(HTTPException) as error:
            self.call(values=values)
        self.assertEqual(error.exception.detail['code'], 'missing_crown_projection')

    def test_report_wind_uses_photo_geometry_and_frozen_source_and_reopens(self):
        values = self._wind_inputs(10, 15)
        source = self.store.get(OWNER, SOURCE)
        result = self.call(values=values)['science_result']
        wind = result['wind_load']
        self.assertAlmostEqual(wind['projected_crown_area_m2'], math.pi * 9 / 4)
        self.assertAlmostEqual(wind['crown_base_height_m'], 4)
        self.assertAlmostEqual(wind['crown_center_height_m'], 5.5)
        self.assertAlmostEqual(wind['lever_arm_m'], 4.2)
        force = .5 * 1.2 * .4 * (math.pi * 9 / 4) * 10**2
        self.assertAlmostEqual(wind['ordinary']['force_n'], force)
        self.assertAlmostEqual(wind['ordinary']['moment_nm'], force * 4.2)
        self.assertAlmostEqual(wind['gust']['force_n'] / force, 2.25)
        self.assertAlmostEqual(wind['gust']['moment_nm'], force * 4.2 * 2.25)
        self.assertEqual(wind['weather']['wind_direction_deg'], 270)
        self.assertNotIn('wind_speed_m_s', result['input_snapshot'])
        self.assertEqual(self.store.get(OWNER, SOURCE), source)
        reopened = DiskStore(self.store.path.parent).get(OWNER, RESULT)['snapshot']
        self.assertEqual(reopened['science_result'], result)
        self.assertEqual(self.call(values=values)['science_result'], result)

    def test_open_meteo_wind_and_soil_survive_science_revision(self):
        from tests_v4.test_environment import archive_environment
        env = archive_environment()
        values = self._wind_inputs(None, None, environment=env)
        wind = self.call(values=values)['science_result']['wind_load']
        self.assertEqual(wind['weather']['source'], 'Open-Meteo')
        self.assertAlmostEqual(wind['gust']['force_n'] / wind['ordinary']['force_n'], (6.4 / 2.41)**2)
        reopened = DiskStore(self.store.path.parent).get(OWNER, RESULT)['snapshot']
        self.assertEqual(reopened['environment'], env)

    def test_calm_wind_does_not_invent_ratio_or_missing_gust(self):
        result = self.call(values=self._wind_inputs(0, None))['science_result']['wind_load']
        self.assertEqual(result['ordinary'], {'speed_m_s': 0, 'force_n': 0, 'moment_nm': 0,
                                               'capacity_to_load_ratio': None})
        self.assertIsNone(result['gust'])

    def test_gust_only_is_supported_and_section_in_crown_is_rejected(self):
        values = self._wind_inputs(None, 15)
        values['section_height']['value'] = 4.1
        with self.assertRaises(HTTPException) as error:
            self.call(values=values)
        self.assertEqual(error.exception.detail['code'], 'unsupported_section_height')
        self.assertEqual(len(self.store.rows()), 1)
        values['section_height']['value'] = 4
        wind = self.call(values=values)['science_result']['wind_load']
        self.assertIsNone(wind['ordinary'])
        self.assertAlmostEqual(wind['lever_arm_m'], 1.5)

    def test_report_without_marked_live_crown_still_supports_capacity_only(self):
        values = self._wind_inputs(10, 15, crown=False)
        with self.assertRaises(HTTPException) as error:
            self.call(values=values)
        self.assertEqual(error.exception.detail['code'], 'missing_crown_projection')
        self.assertNotIn('wind_load', self.call()['science_result'])

    def test_saved_report_without_wind_cannot_invent_a_load(self):
        with self.assertRaises(HTTPException) as error:
            self.call(values=self._wind_inputs(None, None))
        self.assertEqual(error.exception.detail['code'], 'missing_report_wind')
        self.assertEqual(len(self.store.rows()), 1)

    def test_identical_retry_after_lost_response_is_idempotent(self):
        self.call()
        self.store = DiskStore(self.tmp.name)
        again = self.call()
        self.assertTrue(again['persisted'])
        self.assertEqual(len(self.store.rows()), 2)

    def test_committed_retry_survives_implementation_upgrade_without_recomputation(self):
        from unittest.mock import patch
        first = self.call()
        with patch('arborscan_v4.science_api.section_capacity', side_effect=AssertionError('must replay committed result')):
            again = self.call()
        self.assertEqual(again['science_result'], first['science_result'])
        self.assertEqual(len(self.store.rows()), 2)

    def test_changed_inputs_same_operation_and_concurrent_child_conflict(self):
        self.call()
        changed = inputs()
        changed['diameter']['value'] = .25
        for version in (RESULT, '66666666-6666-4666-8666-666666666666'):
            with self.assertRaises(HTTPException) as error:
                self.call(values=changed, version=version)
            self.assertEqual(error.exception.status_code, 409)

    def test_other_owner_cannot_read_or_append(self):
        with self.assertRaises(HTTPException) as error:
            self.call(owner=OTHER)
        self.assertEqual(error.exception.status_code, 404)
        self.assertEqual(len(self.store.rows()), 1)

    def test_client_cannot_supply_result_beta_or_invented_interval(self):
        for key, value in [('beta_kg_s', 44.4), ('capacity_nm', 123), ('uncertainty_interval', [1, 2])]:
            changed = {**inputs(), key: value}
            with self.assertRaises(HTTPException) as error:
                self.call(values=changed)
            self.assertEqual(error.exception.status_code, 422)
        self.assertEqual(len(self.store.rows()), 1)

    def test_nonconfirmed_save_is_not_success(self):
        self.store.save = lambda *a: {'saved': False, 'persisted': False}
        with self.assertRaises(HTTPException) as error:
            self.call()
        self.assertEqual(error.exception.status_code, 503)

    def test_routes_require_authentication(self):
        from arborscan_v4.science_api import router
        app = FastAPI()
        app.include_router(router)
        client = TestClient(app)
        self.assertEqual(client.get('/v4/science/capabilities').status_code, 401)
        self.assertEqual(client.post('/v4/science/section-capacity', json={}).status_code, 401)

    def test_existing_report_store_rejects_empty_or_mismatched_commit_reply(self):
        from unittest.mock import patch
        from arborscan_v4.report_history import ReportStore
        store = object.__new__(ReportStore)
        payload = self.store.get(OWNER, SOURCE)['snapshot']
        for reply in (None, {}, {'version_id': OTHER},
                      {'version_id': RESULT, 'owner_id': OTHER}):
            with patch.object(store, 'ready'), patch.object(store, 'write_blob', return_value='b'*64), \
                    patch.object(store, 'request', return_value=reply):
                with self.assertRaises(HTTPException) as error:
                    store.save(OWNER, ANALYSIS, RESULT, SOURCE, payload)
                self.assertEqual(error.exception.status_code, 503)

    def test_snapshot_upload_cannot_forge_trusted_scientific_field(self):
        from tests_v4.test_report_history import snapshot, IMAGE as PHOTO
        from arborscan_v4.report_history import validate_snapshot
        forged = {**snapshot(), 'science_result': {'beta_kg_s': 44.4, 'field_validated': True}}
        with self.assertRaises(HTTPException) as error:
            validate_snapshot(json.dumps(forged), PHOTO)
        self.assertEqual(error.exception.status_code, 422)


if __name__ == '__main__':
    unittest.main()
