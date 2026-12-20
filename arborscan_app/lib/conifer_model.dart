import 'dart:math' as math;

const coniferMethodId = 'conifer_anchorage_v1';
const coniferNames = {
  'Pinus sylvestris': 'Сосна обыкновенная',
  'Picea abies': 'Ель европейская',
};
const coniferModels = {
  'fi_d2h': 'Диаметр и высота · Финляндия',
  'fi_mass': 'Свежая масса ствола · Финляндия',
  'pl_dbh': 'Диаметр · Польша',
};

String coniferDomain(String species, String model) {
  if (model == 'pl_dbh') {
    return 'Сосна в долине р. Сама. Диаметр 12–43 см, высота 15–30 м, '
        'песчаный грунт, грунтовые воды около 4 м.';
  }
  final range = species == 'Pinus sylvestris'
      ? '14–23 см, 40–100 лет, 1300–1800 деревьев/га'
      : '16–23 см, 80–100 лет, 1000–1600 деревьев/га';
  return 'Лес на песчаной или пылеватой подзолистой почве. Диаметр $range. '
      'Вклад собственного веса при наклоне исключён.';
}

String coniferFormula(String species, String model) {
  final pine = species == 'Pinus sylvestris';
  return switch (model) {
    'fi_d2h' => 'M = ${pine ? 36 : 33} × D² × H, D и H в метрах.',
    'fi_mass' => 'M = ${pine ? "0,13" : "0,11"} × m, масса m в кг.',
    'pl_dbh' => 'M = 1072,2 × D^2,1616, D в метрах.',
    _ => throw const FormatException('Выберите модель закрепления.'),
  };
}

bool _positive(dynamic n) => n is num && n.isFinite && n > 0;

void validateConifer(Map input, {num? height}) {
  final species = input['species'];
  final model = input['model'];
  final mass = model == 'fi_mass';
  if (!coniferNames.containsKey(species) ||
      !coniferModels.containsKey(model) ||
      (model == 'pl_dbh' && species != 'Pinus sylvestris')) {
    throw const FormatException(
        'Выберите вид дерева и подходящую модель вывала.');
  }
  if (input['method_id'] != coniferMethodId ||
      input.length != (mass ? 7 : 6) ||
      input['conditions_confirmed'] != true) {
    throw const FormatException(
        'Подтвердите вид дерева, обмер и условия модели вывала.');
  }
  final source = input['source'];
  if (source is! String ||
      source.trim().isEmpty ||
      source.length > 160 ||
      const {'unknown', 'none', 'n/a', 'неизвестно', '?'}
          .contains(source.trim().toLowerCase())) {
    throw const FormatException(
        'Укажите источник обмеров и условия участка (до 160 символов).');
  }
  final (low, high) = model == 'pl_dbh'
      ? (12, 43)
      : (species == 'Pinus sylvestris' ? 14 : 16, 23);
  final d = input['dbh_cm'];
  if (!_positive(d) || d < low || d > high) {
    throw FormatException(
        'Диаметр в коре на высоте 1,3 м должен быть $low–$high см.');
  }
  if (mass && !_positive(input['fresh_stem_mass_kg'])) {
    throw const FormatException(
        'Введите свежую массу ствола с корой без ветвей, кг.');
  }
  if (height != null) {
    if (!height.isFinite || height <= 1.3) {
      throw const FormatException(
          'Проверьте высоту дерева по эталону. Требуется более 1,3 м.');
    }
    if (model == 'pl_dbh' && (height < 15 || height > 30)) {
      throw const FormatException(
          'Польская модель требует высоту дерева от 15 до 30 м.');
    }
  }
}

Map<String, dynamic> coniferInput(Map form) {
  double? read(String key) =>
      double.tryParse('${form[key] ?? ""}'.trim().replaceAll(',', '.'));
  final request = <String, dynamic>{
    'method_id': coniferMethodId,
    'model': form['root_model'],
    'species': form['root_species'],
    'conditions_confirmed': form['root_conditions'] == true,
    'source': '${form["root_measurements"] ?? ""}'.trim(),
    'dbh_cm': read('root_dbh_cm'),
    if (form['root_model'] == 'fi_mass')
      'fresh_stem_mass_kg': read('fresh_stem_mass_kg'),
  };
  validateConifer(request);
  return request;
}

// Shared by preview and verification. Call validateConifer before persisting.
double coniferMomentNm(Map input, num height) {
  final pine = input['species'] == 'Pinus sylvestris';
  final d = (input['dbh_cm'] as num) / 100;
  return switch (input['model']) {
    'fi_d2h' => (pine ? 36000 : 33000) * d * d * height,
    'fi_mass' => (pine ? 130 : 110) * (input['fresh_stem_mass_kg'] as num),
    'pl_dbh' => 1072200 * math.pow(d, 2.1616),
    _ => throw const FormatException('Неизвестный метод закрепления.'),
  }
      .toDouble();
}

// Verify the saved server estimate independently before displaying it.
bool validConiferEstimate(dynamic input, dynamic estimate, dynamic moment) {
  if (input is! Map ||
      estimate is! Map ||
      !_positive(moment) ||
      estimate['method_id'] != coniferMethodId ||
      estimate['field_validated'] != false ||
      estimate['moment_nm'] != moment ||
      estimate['species'] != input['species'] ||
      estimate['model'] != input['model'] ||
      !_positive(estimate['tree_height_m'])) {
    return false;
  }
  final height = estimate['tree_height_m'] as num;
  try {
    validateConifer(input, height: height);
  } on FormatException {
    return false;
  }
  final model = input['model'];
  final expected = coniferMomentNm(input, height);
  return estimate['source_doi'] ==
          (model == 'pl_dbh'
              ? '10.2478/v10111-012-0013-5'
              : '10.1093/treephys/27.9.1217') &&
      _positive(expected) &&
      (moment / expected - 1).abs() <= 1e-10;
}

List<String> coniferDetails(Map input, Map estimate) {
  final species = input['species'] as String;
  final model = input['model'] as String;
  return [
    '${coniferModels[model]}. Диаметр в коре на 1,3 м — ${input["dbh_cm"]} см. '
        'Высота по эталону — ${(estimate["tree_height_m"] as num).toStringAsFixed(2)} м.',
    if (model == 'fi_mass')
      'Свежая масса ствола с корой без ветвей — ${input["fresh_stem_mass_kg"]} кг.',
    'Момент вывала в кН·м. ${coniferFormula(species, model)}',
    'Обмеры и участок по данным пользователя — ${input["source"]}.',
    coniferDomain(species, model),
    'Модель закрепления ${estimate["method_id"]}. DOI ${estimate["source_doi"]}.',
  ];
}
