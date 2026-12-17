"""Bending capacity of one assumed healthy, solid, circular section in SI.

Independent section-modulus implementation: M = effective_MOR * I / radius.
The caller supplies effective strength, including any justified modifiers.
The optional load scenario uses a projected elliptical crown and explicit drag.
Reference: Hale et al. 2015, doi:10.1016/j.envsoft.2015.01.016,
stem-breakage expression; material/section applicability must be established
separately. This is not whole-tree stability or experimental validation.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from .anchorage import conifer_example


METHOD_ID = 'healthy_circular_section_mor_v1'
WIND_METHOD_ID = 'reference_crown_ellipse_drag_v1'
CRITICAL_METHOD_ID = 'static_crown_thresholds_v1'
AIR_DENSITY_KG_M3 = 1.2
_ORIGINS = {'measured', 'derived', 'external_prior', 'scenario_assumption'}


class ScienceInputError(ValueError):
    def __init__(self, code: str, field: str, message: str):
        super().__init__(message)
        self.code, self.field, self.message = code, field, message

    def detail(self) -> dict[str, str]:
        return {'code': self.code, 'field': self.field, 'message': self.message}


def _positive(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScienceInputError('invalid_number', field, 'Нужно конечное положительное число.')
    try:
        number = float(value)
    except (ValueError, OverflowError):
        number = math.inf
    if not math.isfinite(number) or number <= 0:
        raise ScienceInputError('invalid_number', field, 'Нужно конечное положительное число.')
    return number


def _parameter(value: Any, field: str, unit: str, *, allow_zero=False) -> float:
    if not isinstance(value, dict) or value.get('unit') != unit:
        raise ScienceInputError('invalid_unit', field, f'Вычислительное ядро принимает {unit}.')
    if not isinstance(value.get('origin'), str) or value['origin'] not in _ORIGINS:
        raise ScienceInputError('missing_provenance', field, 'Укажите происхождение величины.')
    source = value.get('source')
    if not isinstance(source, str) or not source.strip() or len(source) > 512:
        raise ScienceInputError('missing_provenance', field, 'Укажите источник величины, до 512 символов.')
    # A scalar with no definition is not a standard deviation or confidence interval.
    if value.get('uncertainty') is not None:
        raise ScienceInputError('undefined_uncertainty', field,
                                'Неопределённость требует отдельного определения; неизвестная не равна нулю.')
    number = value.get('value')
    if allow_zero and type(number) in (int, float) and number == 0:
        return 0.0
    return _positive(number, field)


def _moment(diameter: float, strength: float) -> float:
    try:
        radius = diameter / 2
        moment = strength * (math.pi * radius ** 4 / 4) / radius
    except (OverflowError, ZeroDivisionError):
        moment = math.inf
    if not math.isfinite(moment) or moment <= 0:
        raise ScienceInputError('numerical_domain', 'diameter/effective_mor',
                                'Величины вне поддержанного численного диапазона.')
    return moment


def _wind_load(source, section_height, drag_coefficient, capacity):
    width, height, base = (source[key] for key in ('crown_width_m', 'crown_height_m', 'crown_base_height_m'))
    if section_height > base + 1e-8:
        raise ScienceInputError('unsupported_section_height', 'section_height',
                                'Для этого сценария сечение должно быть на уровне низа кроны или ниже.')
    area = math.pi / 4 * width * height
    center = base + height / 2
    lever = center - section_height
    scale = 0.5 * AIR_DENSITY_KG_M3 * drag_coefficient * area
    if not all(math.isfinite(x) and x > 0 for x in (area, center, lever, scale)):
        raise ScienceInputError('numerical_domain', 'wind_drag_coefficient',
                                'Площадь, плечо или коэффициент вне расчётного диапазона.')

    cases = {}
    for key, speed in source['speeds_m_s'].items():
        if speed is None:
            cases[key] = None
            continue
        force = scale * speed * speed
        moment = force * lever
        ratio = capacity / moment if moment else None
        if not math.isfinite(moment) or (speed > 0 and
                (force <= 0 or ratio is None or not math.isfinite(ratio) or ratio <= 0)):
            raise ScienceInputError('numerical_domain', 'wind_drag_coefficient',
                                    'Полученная ветровая нагрузка вне расчётного диапазона.')
        cases[key] = {'speed_m_s': speed, 'force_n': force, 'moment_nm': moment,
                      'capacity_to_load_ratio': ratio}

    return {
        'method_id': WIND_METHOD_ID,
        'crown_width_m': width, 'crown_height_m': height, 'crown_base_height_m': base,
        'projected_crown_area_m2': area, 'crown_center_height_m': center,
        'section_height_m': section_height, 'lever_arm_m': lever,
        'air_density_kg_m3': AIR_DENSITY_KG_M3, 'drag_coefficient': drag_coefficient,
        'weather': source['weather'], **cases,
    }


def _critical_speeds(wind, stem_capacity, root_capacity):
    # Invert the same constant-Cd static load as _wind_load. The root
    # resistance is a moment about ground level, never about the stem section.
    scale = 0.5 * wind['air_density_kg_m3'] * wind['drag_coefficient'] * wind['projected_crown_area_m2']

    def threshold(moment, arm):
        coefficient = scale * arm
        if not math.isfinite(coefficient) or coefficient <= 0:
            raise ScienceInputError('numerical_domain', 'critical_wind', 'Недопустимый момент нагрузки.')
        speed = math.sqrt(moment / coefficient)
        if not math.isfinite(speed) or speed <= 0:
            raise ScienceInputError('numerical_domain', 'critical_wind', 'Скорость вне диапазона расчёта.')
        return speed

    return {
        'method_id': CRITICAL_METHOD_ID,
        'stem_break_m_s': threshold(stem_capacity, wind['lever_arm_m']),
        'uprooting_m_s': (threshold(root_capacity, wind['crown_center_height_m'])
                          if root_capacity is not None else None),
        'uprooting_status': 'scenario' if root_capacity is not None else 'missing_root_resistance',
        'root_lever_arm_m': wind['crown_center_height_m'],
    }


def section_capacity(inputs: Any, *, wind_source=None) -> dict[str, Any]:
    """Return a deterministic scenario without mutating supplied measurements."""
    if not isinstance(inputs, dict) or type(inputs.get('schema_version')) is not int or inputs['schema_version'] != 1:
        raise ScienceInputError('unsupported_schema', 'schema_version', 'Неподдержанная версия научных входов.')
    allowed = {'schema_version', 'diameter', 'effective_mor', 'section_model', 'strength_definition',
               'section_height', 'applied_moment', 'wind_drag_coefficient', 'critical_wind',
               'root_resistance', 'root_model'}
    if set(inputs) - allowed:
        raise ScienceInputError('unknown_field', 'inputs', 'Сценарий содержит неподдержанное поле.')
    if inputs.get('section_model') != 'healthy_solid_circular':
        raise ScienceInputError('unsupported_domain', 'section_model',
                                'Поддержан сценарий здорового сплошного круглого сечения.')
    definition = inputs.get('strength_definition')
    if not isinstance(definition, str) or not definition.strip() or len(definition) > 1024:
        raise ScienceInputError('missing_strength_definition', 'strength_definition',
                                'Объясните effective MOR и уже учтённые поправки.')
    diameter = _parameter(inputs.get('diameter'), 'diameter', 'm')
    strength = _parameter(inputs.get('effective_mor'), 'effective_mor', 'Pa')
    value = _moment(diameter, strength)
    comparison = wind_load = critical = root_capacity = None
    estimate = None
    if 'root_model' in inputs and ('critical_wind' not in inputs or 'root_resistance' in inputs):
        raise ScienceInputError('invalid_root_setup', 'root_model',
                                'Выберите пороги и только один способ задания закрепления.')
    if 'critical_wind' in inputs:
        settings = inputs['critical_wind']
        if (not isinstance(settings, dict) or set(settings) != {'method_id', 'include_report_wind'}
                or settings['method_id'] != CRITICAL_METHOD_ID or type(settings['include_report_wind']) is not bool
                or 'wind_drag_coefficient' not in inputs):
            raise ScienceInputError('invalid_threshold_setup', 'critical_wind',
                                    'Для порогов нужны метод, режим ветра и коэффициент сопротивления.')
        if 'root_resistance' in inputs:
            root_capacity = _parameter(inputs['root_resistance'], 'root_resistance', 'N m')
    elif 'root_resistance' in inputs:
        raise ScienceInputError('missing_threshold_setup', 'root_resistance',
                                'Выберите расчёт порогов ветра.')
    if 'wind_drag_coefficient' in inputs:
        if 'applied_moment' in inputs:
            raise ScienceInputError('ambiguous_load', 'applied_moment',
                                    'Выберите один режим нагрузки для сценария.')
        height = _parameter(inputs.get('section_height'), 'section_height', 'm', allow_zero=True)
        drag = _parameter(inputs['wind_drag_coefficient'], 'wind_drag_coefficient', '1')
        if wind_source is None:
            raise ScienceInputError('missing_wind_source', 'wind_drag_coefficient',
                                    'Нужны разметка кроны с эталоном и ветер в исходной версии отчёта.')
        if 'critical_wind' in inputs and not settings['include_report_wind']:
            wind_source = {**wind_source, 'speeds_m_s': {'ordinary': None, 'gust': None}, 'weather': None}
        elif not any(v is not None for v in wind_source['speeds_m_s'].values()):
            raise ScienceInputError('missing_report_wind', 'weather', 'Не задан ветер из отчёта.')
        wind_load = _wind_load(wind_source, height, drag, value)
        if 'critical_wind' in inputs:
            if 'root_model' in inputs:
                for case in ('ordinary', 'gust'):
                    load = wind_load.get(case)
                    if load and not math.isfinite(load['force_n'] * wind_load['crown_center_height_m']):
                        raise ScienceInputError('numerical_domain', 'root_model',
                                                'Нагрузка у земли вне численного диапазона.')
                try:
                    estimate = conifer_example(inputs['root_model'], wind_source.get('tree_height_m'))
                except ValueError as exc:
                    raise ScienceInputError('invalid_root_model', 'root_model', str(exc)) from exc
                if (estimate['tree_height_m'] + 1e-8 <
                        wind_load['crown_base_height_m'] + wind_load['crown_height_m']):
                    raise ScienceInputError('invalid_root_model', 'root_model',
                                            'Крона не должна выходить за высоту дерева.')
                root_capacity = estimate['moment_nm']
            critical = _critical_speeds(wind_load, value, root_capacity)
            if estimate is not None:
                delta = critical['uprooting_m_s'] - critical['stem_break_m_s']
                critical['lower_threshold'] = ('within_0.01' if abs(delta) < 0.01
                                               else 'stem_break' if delta > 0 else 'uprooting')
    elif 'section_height' in inputs or 'applied_moment' in inputs:
        height = _parameter(inputs.get('section_height'), 'section_height', 'm', allow_zero=True)
        load = _parameter(inputs.get('applied_moment'), 'applied_moment', 'N m')
        ratio = value / load
        if not math.isfinite(ratio) or ratio <= 0:
            raise ScienceInputError('numerical_domain', 'applied_moment',
                                    'Нагрузка вне поддержанного численного диапазона.')
        comparison = {'section_height_m': height, 'applied_moment_nm': load,
                      'capacity_to_load_ratio': ratio}
    try:
        canonical = json.dumps(inputs, sort_keys=True, ensure_ascii=False,
                               separators=(',', ':'), allow_nan=False)
    except (ValueError, TypeError, OverflowError):
        raise ScienceInputError('invalid_input_structure', 'inputs', 'Неподдержанная структура входов.') from None
    if len(canonical.encode('utf-8')) > 8192:
        raise ScienceInputError('input_too_large', 'inputs', 'Слишком большой пакет входных данных.')
    return {
        'schema_version': 1,
        'method_id': METHOD_ID,
        'method_version': '1.0.0',
        'input_sha256': hashlib.sha256(canonical.encode('utf-8')).hexdigest(),
        'input_snapshot': json.loads(canonical),
        'capacity_nm': value,
        **({'load_comparison': comparison} if comparison is not None else {}),
        **({'wind_load': wind_load} if wind_load is not None else {}),
        'unit': 'N m',
        'quantity': 'single_section_bending_capacity',
        'validation_status': 'scenario_software_only',
        'field_validated': False,
        'uncertainty_interval': None,
        'uncertainty_reason': 'Неопределённость входов не задана в поддержанной форме.',
        'beta_kg_s': None,
        'critical_wind_m_s': None,
        'root_capacity_nm': root_capacity,
        **({'root_estimate': estimate} if estimate is not None else {}),
        **({'critical_wind': critical} if critical is not None else {}),
        'annual_failure_probability': None,
        'source_doi': '10.1016/j.envsoft.2015.01.016',
        'limitations': [
            'Условные скорости у кроны при постоянных площади и Cd, без динамики и экранирования.',
            'Порог слома относится к одному здоровому сечению. Скрытые дефекты не учтены.',
            ('Вывал оценён по зарубежной лесной модели. Условия участка и корни не проверены.'
             if estimate is not None else
             'Для вывала нужен отдельный предельный момент закрепления у поверхности земли.'),
            'Это сценарий без полевой проверки. Безопасность дерева по нему установить нельзя.',
        ] if critical is not None else [
            'Результат относится только к одному заданному круглому сечению и effective MOR.',
            'Не оценивает скрытые дефекты, другие сечения, корни, кручение или сжатие.',
            ('Критический ветер, β и вероятность отказа требуют отдельного расчёта.'
             if wind_load is not None else
             'Не определяет нагрузку, критический ветер, beta или вероятность отказа.'),
            'Не подтверждает пригодность введённых свойств конкретному дереву.',
        ],
    }
