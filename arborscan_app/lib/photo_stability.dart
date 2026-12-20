import 'dart:math' as math;
import 'conifer_model.dart';
import 'reference_measurement.dart';
import 'species_annotation.dart';
import 'survey_environment.dart';

// Уголев, 2006, табл. 4.5. Static bending of wet samples, not measured
// effective strength of a tree. Only exact species can select a root prior.
const wetWood = <String, (String, double)>{
  'Pinus sylvestris': ('Сосна обыкновенная', 49),
  'Picea abies': ('Ель европейская', 43),
  'Betula pendula': ('Берёза повислая', 65),
  'Quercus robur': ('Дуб черешчатый', 66),
  'Populus tremula': ('Осина', 45),
  'Tilia cordata': ('Липа мелколистная', 53),
  'Acer platanoides': ('Клён остролистный', 66),
  'Populus nigra': ('Тополь чёрный', 40),
  'Fraxinus excelsior': ('Ясень обыкновенный', 73),
  'Alnus glutinosa': ('Ольха чёрная', 48),
};

String? woodSpecies(Map report) {
  final manual = userSpeciesName(report);
  final predicted = surveyMap(report['species']);
  final name = manual ??
      predicted['scientific_name'] ??
      report['species_scientific_name'] ??
      surveyMap(report['classification'])['scientific_name'] ??
      speciesDisplayName(report);
  String norm(String text) => text
      .trim()
      .toLowerCase()
      .replaceAll('ё', 'е')
      .replaceAll(RegExp(r'\s+'), ' ');
  if (name is String) {
    for (final entry in wetWood.entries) {
      if (norm(name) == norm(entry.key) || norm(name) == norm(entry.value.$1)) {
        return entry.key;
      }
    }
  }
  return null;
}

ReferenceMeasurement? photoReference(Map snapshot) {
  try {
    final data = surveyMap(snapshot['reference']);
    if (data['version'] == 2 &&
        data['scale_origin'] !=
            'vertical_reference_same_depth_user_confirmed') {
      return null;
    }
    return ReferenceMeasurement.fromJson(data);
  } catch (_) {
    return null;
  }
}

class WindLimit {
  final double capacity, lever, k;
  const WindLimit(this.capacity, this.lever, this.k);
  double get speed => math.sqrt(capacity / (k * lever));
  double load(double v) => k * v * v * lever;
  bool reached(double v) => v >= speed;
}

class PhotoStability {
  final ReferenceMeasurement ref;
  final String? species;
  final double drag;
  final Map<String, dynamic> weather;
  final String? soil;
  final bool manual;
  PhotoStability._(
      this.ref, this.species, this.weather, this.soil, this.manual, this.drag);

  factory PhotoStability.from(ReferenceMeasurement ref, Map snapshot,
      {String? selected, double drag = .35}) {
    final report = surveyMap(snapshot['report']);
    final env = surveyMap(snapshot['environment']);
    final soil = surveyMap(env['soil']);
    final type = surveyMap(soil['value'])['soil_type'];
    if (!drag.isFinite || drag <= 0 || drag > 3) {
      throw const FormatException('Проверьте Cd');
    }
    return PhotoStability._(
        ref,
        selected ?? woodSpecies(report),
        surveyMap(env['weather']),
        ['ok', 'partial'].contains(soil['status']) &&
                type is String &&
                type.trim().isNotEmpty
            ? type.trim()
            : null,
        userSpeciesName(report) != null,
        drag);
  }
  double? get strength => wetWood[species]?.$2;
  // Remove floating point noise at the endpoints of the validated intervals.
  double? get diameter =>
      ref.trunkM == null ? null : double.parse(ref.trunkM!.toStringAsFixed(10));
  double? get level => ref.trunkLevelM == null
      ? null
      : double.parse(ref.trunkLevelM!.toStringAsFixed(10));
  double get _cm => double.parse((diameter! * 100).toStringAsFixed(8));
  double? get area => ref.crownHeightM == null
      ? null
      : math.pi * ref.crownM * ref.crownHeightM! / 4;
  double? get center =>
      ref.crownBaseM == null ? null : ref.crownBaseM! + ref.crownHeightM! / 2;
  double? get k => area == null ? null : 0.6 * drag * area!;
  double? speed(String field) {
    if (!(weather['source'] == 'OpenWeather' ||
            (weather['source'] == 'Open-Meteo' &&
                weather['kind'] == 'historical')) ||
        !['historical', 'current'].contains(weather['kind']) ||
        DateTime.tryParse('${weather["data_at"]}') == null ||
        !['ok', 'partial'].contains(weather['status']) ||
        weather['units'] != 'C_m/s_degrees_hPa_percent') {
      return null;
    }
    final n = surveyMap(weather['value'])[field];
    return n is num && n.isFinite && n >= 0 && n <= 200 ? n.toDouble() : null;
  }

  double? get gust => speed('wind_gust_m_s');
  double? get mean => speed('wind_speed_m_s');
  bool get conifer => coniferNames.containsKey(species);
  bool get dbh => level != null && (level! - 1.30).abs() <= .050000001;
  bool get usableStem =>
      diameter != null &&
      diameter!.isFinite &&
      diameter! > 0 &&
      diameter! < ref.heightM &&
      level != null &&
      level! >= 0;
  double? get breakMoment {
    if (!usableStem || strength == null) return null;
    final m = math.pi * strength! * 1e6 * math.pow(diameter!, 3) / 32;
    return m.isFinite && m > 0 ? m : null;
  }

  String? get rootProblem {
    if (!conifer) {
      return 'Модель корней есть для сосны обыкновенной и ели европейской. Для других пород нужен измеренный момент закрепления.';
    }
    if (!usableStem || !dbh) {
      return 'Для вывала отметьте диаметр в коре на высоте 1,30 м (допуск разметки ±5 см).';
    }
    if (ref.crownBaseM != null && ref.crownBaseM! + 1e-8 < level!) {
      return 'Сечение внутри кроны. Проверьте разметку.';
    }
    final low = species == 'Pinus sylvestris' ? 14 : 16;
    if (_cm < low || _cm > 23) {
      return 'Для этой модели нужен диаметр $low–23 см.';
    }
    if (ref.heightM <= 1.3 || !ref.heightM.isFinite) {
      return 'Проверьте высоту дерева.';
    }
    return null;
  }

  double? get rootMoment => rootProblem == null
      ? coniferMomentNm(
          {'species': species, 'model': 'fi_d2h', 'dbh_cm': _cm}, ref.heightM)
      : null;

  WindLimit? _limit(double? capacity, double height) {
    if (capacity == null ||
        !capacity.isFinite ||
        capacity <= 0 ||
        center == null ||
        height > ref.crownBaseM! + 1e-8 ||
        center! <= height ||
        !k!.isFinite ||
        k! <= 0) {
      return null;
    }
    final limit = WindLimit(capacity, center! - height, k!);
    return limit.speed.isFinite && limit.speed > 0 ? limit : null;
  }

  WindLimit? get stem => _limit(breakMoment, level ?? 0);
  WindLimit? get root => _limit(rootMoment, 0);
  bool get ready => stem != null;
  String get conclusion {
    final a = stem, b = root;
    if (a == null && b == null) {
      return 'Для расчёта нужны дополнительные данные';
    }
    if (a == null || b == null) return 'Доступен только один порог';
    if ((a.speed - b.speed).abs() < .01) return 'Пороги практически совпадают';
    return a.speed < b.speed ? 'Порог слома ниже' : 'Порог вывала ниже';
  }

  // Never assert field conditions or sign the assumptions for the user.
  Map<String, dynamic> get form {
    if (!ready) throw const FormatException('Недостаточно данных сечения.');
    return {
      'diameter_text': diameter.toString(),
      'diameter_unit': 'm',
      'diameter_origin': 'derived',
      'diameter_source':
          'Разметка фото с эталоном, сечение на высоте ${level!.toStringAsFixed(3)} м',
      'mor_mpa_text': strength.toString(),
      'mor_origin': 'external_prior',
      'mor_source':
          'Б. Н. Уголев, 2006, табл. 4.5 · ${wetWood[species]!.$1} · влажность древесины от 30 %',
      'strength_definition':
          'Условный предел изгиба влажного образца для группы пород. Принят как эффективный для сплошного сечения без дефектов, без поправки на сучки.',
      'section_height_text': level.toString(),
      'wind_drag_text': drag.toString(),
      'calculate_critical': true,
      'use_report_wind': gust != null || mean != null,
      'include_root': root != null,
      'use_root_model': root != null,
      if (root != null) ...{
        'root_species': species,
        'root_model': 'fi_d2h',
        'root_dbh_cm': (_cm).toString(),
        'root_measurements':
            'Фото с эталоном, диаметр в коре на ${level!.toStringAsFixed(3)} м. Гипотеза лесного участка по финской модели D²H.',
      }
    };
  }
}
