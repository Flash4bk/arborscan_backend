// Server results only. Check consistency before showing the saved scenario.
import 'dart:math' as math;
import 'conifer_model.dart';

const criticalWindMethodId = 'static_crown_thresholds_v1';
const sectionMethodId = 'healthy_circular_section_mor_v1';
const sectionWindMethodId = 'reference_crown_ellipse_drag_v1';
bool sectionVersionId(dynamic value) =>
    value is String &&
    RegExp(r'^[a-fA-F0-9]{8}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{12}$')
        .hasMatch(value);
const sectionOrigins = {
  'measured': 'Измерение, указанное пользователем',
  'derived': 'Расчёт из других величин',
  'external_prior': 'Справочные данные',
  'scenario_assumption': 'Сценарное допущение',
};

Map<String, dynamic> sectionInputs(Map<String, dynamic> form) {
  double number(String key, {bool allowZero = false}) {
    final parsed =
        double.tryParse('${form[key] ?? ''}'.trim().replaceAll(',', '.'));
    if (parsed == null ||
        !parsed.isFinite ||
        parsed < 0 ||
        (!allowZero && parsed == 0)) {
      throw FormatException(allowZero
          ? 'Введите конечную неотрицательную высоту сечения.'
          : 'Введите конечное положительное значение.');
    }
    return parsed;
  }

  String source(String key, int max) {
    final value = '${form[key] ?? ''}'.trim();
    if (value.isEmpty || value.length > max) {
      throw FormatException(
          'Укажите источник или определение величины (до $max символов).');
    }
    return value;
  }

  final unit = form['diameter_unit'];
  if (unit != 'm' && unit != 'mm') {
    throw const FormatException('Выберите метры или миллиметры.');
  }
  if (form['assumptions_confirmed'] != true) {
    throw const FormatException('Подтвердите допущения сценария сечения.');
  }
  final d = number('diameter_text') / (unit == 'mm' ? 1000 : 1);
  final mor = number('mor_mpa_text') * 1000000;
  if (!d.isFinite || d <= 0 || !mor.isFinite || mor <= 0) {
    throw const FormatException(
        'Значения вне поддержанного численного диапазона.');
  }
  for (final key in ['diameter_origin', 'mor_origin']) {
    if (!sectionOrigins.containsKey(form[key])) {
      throw const FormatException('Укажите происхождение каждой величины.');
    }
  }
  final reportWind = form['use_report_wind'] == true;
  final critical = form['calculate_critical'] == true;
  final root = critical && form['include_root'] == true;
  final experimental = root && form['use_root_model'] == true;
  if (root &&
      !experimental &&
      !sectionOrigins.containsKey(form['root_origin'])) {
    throw const FormatException(
        'Укажите происхождение момента закрепления корней.');
  }
  final compare = !reportWind &&
      !critical &&
      ['load_text', 'load_source']
          .any((key) => '${form[key] ?? ''}'.trim().isNotEmpty);
  return {
    'schema_version': 1,
    if (critical)
      'critical_wind': {
        'method_id': criticalWindMethodId,
        'include_report_wind': reportWind
      },
    if (experimental) 'root_model': coniferInput(form),
    if (root && !experimental)
      'root_resistance': {
        'value': number('root_moment_text'),
        'unit': 'N m',
        'origin': form['root_origin'],
        'source': source('root_source', 512)
      },
    if (reportWind || critical || compare)
      'section_height': {
        'value': number('section_height_text', allowZero: true),
        'unit': 'm',
        'origin': 'scenario_assumption',
        'source': 'Высота сечения, заданная пользователем',
      },
    if (reportWind || critical)
      'wind_drag_coefficient': {
        'value': number('wind_drag_text'),
        'unit': '1',
        'origin': 'scenario_assumption',
        'source': 'Коэффициент сопротивления кроны, заданный пользователем',
      },
    if (compare)
      'applied_moment': {
        'value': number('load_text'),
        'unit': 'N m',
        'origin': 'scenario_assumption',
        'source': source('load_source', 512),
      },
    'diameter': {
      'value': d,
      'unit': 'm',
      'origin': form['diameter_origin'],
      'source': source('diameter_source', 512),
      'uncertainty': null
    },
    'effective_mor': {
      'value': mor,
      'unit': 'Pa',
      'origin': form['mor_origin'],
      'source': source('mor_source', 512),
      'uncertainty': null
    },
    'section_model': 'healthy_solid_circular',
    'strength_definition': source('strength_definition', 1024),
  };
}

bool sameScienceInputs(dynamic a, dynamic b) {
  if (a is num && b is num) return a.isFinite && b.isFinite && a == b;
  if (a is Map && b is Map) {
    return a.length == b.length &&
        a.keys.every(
            (key) => b.containsKey(key) && sameScienceInputs(a[key], b[key]));
  }
  if (a is List && b is List) {
    return a.length == b.length &&
        List.generate(a.length, (i) => i)
            .every((i) => sameScienceInputs(a[i], b[i]));
  }
  return a == b;
}

class SectionScienceResult {
  final Map<String, dynamic> raw;
  final double capacityNm;
  const SectionScienceResult._(this.raw, this.capacityNm);
  Map<String, dynamic>? get comparison => raw['load_comparison'] is Map
      ? Map<String, dynamic>.from(raw['load_comparison'] as Map)
      : null;

  Map? get thresholds => raw['critical_wind'] as Map?;
  static String _speed(num speed) =>
      speed < 0.01 ? speed.toStringAsPrecision(3) : speed.toStringAsFixed(2);
  String get modelSummary {
    final estimate = raw['root_estimate'] as Map;
    return 'Эксперимент · ${coniferNames[estimate["species"]]} · ${coniferModels[estimate["model"]]}';
  }

  static const modelWarning =
      'Зарубежная модель без проверки для Беларуси. Состояние корней по фото не установлено.';

  String get thresholdComparison {
    final t = thresholds!;
    final delta = (t['uprooting_m_s'] as num) - (t['stem_break_m_s'] as num);
    if (delta.abs() < .01) {
      return 'Разница порогов меньше 0,01 м/с. Порядок не различаем.';
    }
    return 'В этом сценарии ${delta < 0 ? "порог вывала" : "порог слома сечения"} ниже на ${_speed(delta.abs())} м/с.';
  }

  List<String> get thresholdLines {
    final t = thresholds;
    if (t == null) return const [];
    final root = t['uprooting_m_s'];
    final estimate = raw['root_estimate'];
    return [
      'Условные пороги скорости у кроны по статической модели',
      if (estimate is Map) ...[
        modelSummary,
        'Сопротивление вывалу у земли — ${((raw["root_capacity_nm"] as num) / 1000).toStringAsFixed(2)} кН·м.',
        modelWarning,
      ],
      'Слом выбранного сечения — ${_speed(t['stem_break_m_s'])} м/с.',
      if (root == null)
        'Вывал не рассчитан. Нужен предельный момент закрепления корней в грунте.'
      else if (estimate != null)
        'Вывал дерева — ${_speed(root)} м/с.'
      else
        'Вывал при заданном закреплении — ${_speed(root)} м/с.',
      if (root is num) thresholdComparison,
    ];
  }

  List<String> get windSummaries {
    final wind = raw['wind_load'];
    if (wind is! Map || wind['weather'] == null) return const [];
    String summary(String label, Map item) {
      if (raw['root_estimate'] != null) {
        final force = item['force_n'] as num;
        final ground = force * (wind['crown_center_height_m'] as num);
        final stem = item['moment_nm'] as num;
        return '$label, ${item["speed_m_s"]} м/с · сила ${force.toStringAsFixed(2)} Н. '
            'Момент в сечении ${(stem / 1000).toStringAsFixed(2)} кН·м, '
            'у земли ${(ground / 1000).toStringAsFixed(2)} кН·м.';
      }
      final ratio = item['capacity_to_load_ratio'];
      final comparison = ratio is num
          ? ' · сопротивление / нагрузка ${ratio.toStringAsPrecision(4)}'
          : '';
      return '$label, ${item['speed_m_s']} м/с · сила ${(item['force_n'] as num).toStringAsFixed(2)} Н · '
          'момент ${(item['moment_nm'] as num).toStringAsFixed(2)} Н·м$comparison.';
    }

    return [
      for (final (key, label) in [
        ('ordinary', 'Обычный ветер'),
        ('gust', 'Порыв')
      ])
        if (wind[key] case final Map item)
          summary(label, item)
        else
          '$label · скорость в отчёте отсутствует.',
    ];
  }

  static bool _validWind(dynamic value, Map inputs, num capacity) {
    if (value is! Map || value['method_id'] != sectionWindMethodId) {
      return false;
    }
    bool positive(dynamic v) => v is num && v.isFinite && v > 0;
    bool nonnegative(dynamic v) => v is num && v.isFinite && v >= 0;
    bool close(num actual, num expected) =>
        expected.isFinite &&
        (actual - expected).abs() <= 1e-12 * (expected.abs() + 1);
    final height = inputs['section_height'];
    final cd = inputs['wind_drag_coefficient'];
    final weather = value['weather'];
    final noWeather = inputs['critical_wind'] is Map &&
        inputs['critical_wind']['include_report_wind'] == false;
    if (height is! Map ||
        height['unit'] != 'm' ||
        !nonnegative(height['value']) ||
        cd is! Map ||
        cd['unit'] != '1' ||
        !positive(cd['value']) ||
        value['section_height_m'] != height['value'] ||
        value['drag_coefficient'] != cd['value'] ||
        (noWeather
            ? (weather != null ||
                value['ordinary'] != null ||
                value['gust'] != null)
            : (weather is! Map ||
                (weather['source'] != 'OpenWeather' &&
                    !(weather['source'] == 'Open-Meteo' &&
                        weather['kind'] == 'historical')) ||
                !['historical', 'current'].contains(weather['kind']) ||
                weather['data_at'] is! String ||
                DateTime.tryParse(weather['data_at']) == null)) ||
        !nonnegative(value['crown_base_height_m']) ||
        ![
          'crown_width_m',
          'crown_height_m',
          'projected_crown_area_m2',
          'crown_center_height_m',
          'lever_arm_m',
          'air_density_kg_m3'
        ].every((key) => positive(value[key]))) {
      return false;
    }
    final base = value['crown_base_height_m'] as num;
    final center = value['crown_center_height_m'] as num;
    final lever = value['lever_arm_m'] as num;
    final sectionHeight = height['value'] as num;
    if (sectionHeight > base + 1e-8 ||
        !close(center, base + (value['crown_height_m'] as num) / 2) ||
        !close(lever, center - sectionHeight)) {
      return false;
    }
    bool hasCase = false;
    for (final key in ['ordinary', 'gust']) {
      if (!value.containsKey(key)) return false;
      final item = value[key];
      if (item == null) continue;
      if (item is! Map ||
          !['speed_m_s', 'force_n', 'moment_nm']
              .every((name) => nonnegative(item[name]))) {
        return false;
      }
      final force = item['force_n'] as num;
      if (inputs.containsKey('root_model') && !(force * center).isFinite) {
        return false;
      }
      final moment = item['moment_nm'] as num;
      final ratio = item['capacity_to_load_ratio'];
      if (item['speed_m_s'] == 0) {
        if (force != 0 || moment != 0 || ratio != null) return false;
      } else if (force <= 0 ||
          moment <= 0 ||
          !positive(ratio) ||
          !close(moment, force * lever) ||
          !close(ratio as num, capacity / moment)) {
        return false;
      }
      hasCase = true;
    }
    return hasCase || noWeather;
  }

  static SectionScienceResult? parse(dynamic value) {
    if (value is! Map || value.keys.any((key) => key is! String)) return null;
    final map = Map<String, dynamic>.from(value);
    final capacity = map['capacity_nm'];
    final inputs = map['input_snapshot'];
    bool parameter(dynamic input, String unit) =>
        input is Map &&
        input['unit'] == unit &&
        input['value'] is num &&
        (input['value'] as num).isFinite &&
        (input['value'] as num) > 0 &&
        input['source'] is String &&
        (input['source'] as String).trim().isNotEmpty;
    if (map['schema_version'] != 1 ||
        map['method_id'] != sectionMethodId ||
        map['quantity'] != 'single_section_bending_capacity' ||
        map['unit'] != 'N m' ||
        map['validation_status'] != 'scenario_software_only' ||
        map['field_validated'] != false ||
        map['method_version'] != '1.0.0' ||
        map['source_doi'] != '10.1016/j.envsoft.2015.01.016' ||
        capacity is! num ||
        !capacity.isFinite ||
        capacity <= 0 ||
        inputs is! Map ||
        inputs['schema_version'] != 1 ||
        inputs['strength_definition'] is! String ||
        (inputs['strength_definition'] as String).trim().isEmpty ||
        inputs['section_model'] != 'healthy_solid_circular' ||
        !parameter(inputs['diameter'], 'm') ||
        !parameter(inputs['effective_mor'], 'Pa')) {
      return null;
    }
    for (final key in [
      'input_sha256',
      'result_sha256',
      'implementation_sha256',
      'source_payload_sha256',
      'image_sha256'
    ]) {
      if (map[key] is! String ||
          !RegExp(r'^[a-f0-9]{64}$').hasMatch(map[key])) {
        return null;
      }
    }
    for (final key in ['result_id', 'source_version_id']) {
      if (!sectionVersionId(map[key])) return null;
    }
    final settings = inputs['critical_wind'];
    final limits = map['critical_wind'];
    final root = inputs['root_resistance'];
    final wind = map['wind_load'];
    final modeled = inputs.containsKey('root_model');
    if (modeled != map.containsKey('root_estimate') ||
        (modeled && inputs.containsKey('root_resistance'))) {
      return null;
    }
    if (inputs.containsKey('critical_wind') ||
        modeled ||
        map.containsKey('critical_wind') ||
        inputs.containsKey('root_resistance') ||
        map['root_capacity_nm'] != null) {
      if (settings is! Map ||
          settings['method_id'] != criticalWindMethodId ||
          settings['include_report_wind'] is! bool ||
          limits is! Map ||
          limits['method_id'] != criticalWindMethodId ||
          wind is! Map ||
          !_validWind(wind, inputs, capacity) ||
          limits['root_lever_arm_m'] != wind['crown_center_height_m'] ||
          !limits.containsKey('uprooting_m_s') ||
          wind['air_density_kg_m3'] != 1.2) {
        return null;
      }
      final area = math.pi /
          4 *
          (wind['crown_width_m'] as num) *
          (wind['crown_height_m'] as num);
      final scale = 0.5 *
          (wind['air_density_kg_m3'] as num) *
          (wind['drag_coefficient'] as num) *
          area;
      bool matches(num x, num y) =>
          x.isFinite && y.isFinite && y > 0 && (x / y - 1).abs() <= 1e-10;
      bool balanced(dynamic speed, num arm, num resistance) =>
          speed is num &&
          speed.isFinite &&
          speed > 0 &&
          matches(scale * arm * speed * speed, resistance);
      for (final name in ['ordinary', 'gust']) {
        final item = wind[name];
        if (item is Map && item['speed_m_s'] != 0) {
          final speed = item['speed_m_s'] as num;
          if (!matches(item['force_n'], scale * speed * speed)) return null;
        }
      }
      final d = inputs['diameter']['value'] as num;
      if (!matches(wind['projected_crown_area_m2'], area) ||
          !matches(
              capacity,
              math.pi /
                  32 *
                  d *
                  d *
                  d *
                  (inputs['effective_mor']['value'] as num)) ||
          !balanced(limits['stem_break_m_s'], wind['lever_arm_m'], capacity)) {
        return null;
      }
      if (modeled) {
        final moment = map['root_capacity_nm'];
        if (!validConiferEstimate(
                inputs['root_model'], map['root_estimate'], moment) ||
            (map['root_estimate']['tree_height_m'] as num) + 1e-8 <
                (wind['crown_base_height_m'] as num) +
                    (wind['crown_height_m'] as num) ||
            limits['uprooting_status'] != 'scenario' ||
            !balanced(limits['uprooting_m_s'], wind['crown_center_height_m'],
                moment)) {
          return null;
        }
        final delta = (limits['uprooting_m_s'] as num) -
            (limits['stem_break_m_s'] as num);
        if (limits['lower_threshold'] !=
            (delta.abs() < .01
                ? 'within_0.01'
                : delta > 0
                    ? 'stem_break'
                    : 'uprooting')) {
          return null;
        }
      } else if (!inputs.containsKey('root_resistance')) {
        if (limits['uprooting_m_s'] != null ||
            map['root_capacity_nm'] != null ||
            limits['uprooting_status'] != 'missing_root_resistance') {
          return null;
        }
      } else if (!parameter(root, 'N m') ||
          !sectionOrigins.containsKey(root['origin']) ||
          limits['uprooting_status'] != 'scenario' ||
          map['root_capacity_nm'] != root['value'] ||
          !balanced(limits['uprooting_m_s'], wind['crown_center_height_m'],
              root['value'])) {
        return null;
      }
    }
    final comparison = map['load_comparison'];
    if (map['wind_load'] != null ||
        inputs.containsKey('wind_drag_coefficient')) {
      if (comparison != null ||
          inputs.containsKey('applied_moment') ||
          !_validWind(map['wind_load'], inputs, capacity)) {
        return null;
      }
    } else if (comparison != null ||
        inputs.containsKey('section_height') ||
        inputs.containsKey('applied_moment')) {
      if (comparison is! Map ||
          !parameter(inputs['applied_moment'], 'N m') ||
          inputs['section_height'] is! Map) {
        return null;
      }
      final heightInput = inputs['section_height'] as Map;
      final height = heightInput['value'];
      final load = (inputs['applied_moment'] as Map)['value'] as num;
      final ratio = comparison['capacity_to_load_ratio'];
      if (height is! num ||
          !height.isFinite ||
          height < 0 ||
          heightInput['unit'] != 'm' ||
          comparison['section_height_m'] != height ||
          comparison['applied_moment_nm'] != load ||
          ratio is! num ||
          !ratio.isFinite ||
          ratio <= 0 ||
          (ratio / (capacity / load) - 1).abs() > 1e-12) {
        return null;
      }
    }
    return SectionScienceResult._(map, capacity.toDouble());
  }

  List<String> get lines => [
        if (raw['root_estimate'] != null)
          'Предельный момент сечения — ${(capacityNm / 1000).toStringAsFixed(2)} кН·м.'
        else
          'Расчётный предельный момент заданного сечения: ${capacityNm.toStringAsFixed(2)} Н·м.',
        ...windSummaries,
        ...thresholdLines,
        ...detailLines,
      ];

  List<String> get detailLines {
    final inputs = raw['input_snapshot'] as Map;
    final diameter = inputs['diameter'] as Map;
    final strength = inputs['effective_mor'] as Map;
    final load = comparison;
    final wind = raw['wind_load'] as Map?;
    return [
      if (wind != null) ...[
        'Площадь проекции кроны: ${(wind['projected_crown_area_m2'] as num).toStringAsFixed(2)} м². '
            'Эллипс по ширине ${(wind['crown_width_m'] as num).toStringAsFixed(2)} м и высоте ${(wind['crown_height_m'] as num).toStringAsFixed(2)} м.',
        'Высота сечения: ${wind['section_height_m']} м. Центр проекции кроны: ${(wind['crown_center_height_m'] as num).toStringAsFixed(2)} м. '
            'Плечо: ${(wind['lever_arm_m'] as num).toStringAsFixed(2)} м.',
        'Плотность воздуха принята ${wind['air_density_kg_m3']} кг/м³. Коэффициент сопротивления Cd задан: ${wind['drag_coefficient']}.',
        if (wind['weather'] != null) ...[
          'Ветер: ${wind['weather']['source']}, ${wind['weather']['kind'] == 'historical' ? 'архив' : 'текущий снимок'}, '
              '${wind['weather']['data_at']}${wind['weather']['wind_direction_deg'] == null ? '' : ', направление ${wind['weather']['wind_direction_deg']}°'}.',
          if (wind['weather']['request_at'] != null)
            'Время запроса погоды: ${wind['weather']['request_at']}.',
        ],
        if (thresholds != null) ...[
          if (inputs['root_model'] != null)
            'Плечо для вывала от земли — ${(wind["crown_center_height_m"] as num).toStringAsFixed(2)} м.',
          'Порог определяется равенством момента ветра и заданного сопротивления. Площадь и Cd постоянны. Это скорость у кроны, без пересчёта к высоте 10 м.',
          if (inputs['root_model'] case final Map model)
            ...coniferDetails(model, raw['root_estimate'] as Map),
          if (inputs['root_resistance'] case final Map root)
            'Момент закрепления ${root['value']} Н·м. Плечо от земли ${(wind['crown_center_height_m'] as num).toStringAsFixed(2)} м. ${sectionOrigins[root['origin']]}. Источник — ${root['source']}.',
        ],
        'Допущения: фото показывает проекцию поперёк потока, скорость отнесена к открытой кроне. '
            'Сила приложена к центру проекции. Вклад ствола, экранирование и динамический отклик не учтены.',
      ],
      if (load != null) ...[
        'Высота сечения: ${load['section_height_m']} м.',
        'Заданный момент нагрузки: ${load['applied_moment_nm']} Н·м. Источник: ${inputs['applied_moment']['source']}.',
        'Сопротивление / заданная нагрузка: ${(load['capacity_to_load_ratio'] as num).toStringAsPrecision(4)}.',
      ],
      'Сценарий: здоровое сплошное круглое сечение; M = effective MOR × π × d³ / 32.',
      'Устойчивость дерева целиком, β и безопасность не определены.',
      'Диаметр: ${diameter['value']} м. Источник: ${diameter['source']}.',
      'Effective MOR: ${strength['value']} Па. Источник: ${strength['source']}.',
      'Определение прочности и учтённые поправки: ${inputs['strength_definition']}.',
      'Входы указаны пользователем и не проверены полевым экспериментом. Неопределённость не определена.',
      'Метод: ${raw['method_id']}; версия: ${raw['method_version']}.',
      'Исходная серверная версия: ${raw['source_version_id']}.',
      'SHA входов: ${raw['input_sha256']}',
      'SHA результата: ${raw['result_sha256']}',
      'SHA реализации: ${raw['implementation_sha256']}',
      'SHA исходного снимка: ${raw['source_payload_sha256']}',
      'Источник метода: DOI ${raw['source_doi']}.',
    ];
  }
}
