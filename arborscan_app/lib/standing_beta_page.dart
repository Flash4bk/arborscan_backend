import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter/foundation.dart' show compute;
import 'package:flutter/material.dart';
import 'motion_check.dart';

import 'beta_motion.dart';
import 'motion_export.dart';
import 'motion_result.dart';
import 'tracking_error.dart';
import 'standing_tree_model.dart';
import 'tree_motion.dart';

class StandingBetaPage extends StatefulWidget {
  const StandingBetaPage(this.metric, this.observationBundle,
      {super.key, this.setup, this.snapshot, this.archive});
  final Map<String, dynamic>? setup, snapshot;
  final MotionArchive? archive;
  final MetricMotion metric;
  final Map<String, Object?> observationBundle;
  @override
  State<StandingBetaPage> createState() => _StandingBetaPageState();
}

class _StandingBetaPageState extends State<StandingBetaPage> {
  late final metric = widget.metric;
  late final data = widget.observationBundle;
  StemEstimate? stem;
  double? crownMass, elasticPa;
  WindHistory? wind;
  String? windError, message;
  final fields = <String, String>{};
  final ids = <int>{};
  bool? rigid;
  bool confirmed = false, constantConfirmed = false, busy = false;
  int bendingTerms = 2, shownPoint = 0;
  late RangeValues interval =
      RangeValues(metric.times.first, metric.times.last);
  StandingFitResult? result;
  StandingFitInput? used;
  bool automatic = true, saved = false, viewing = false;
  TrackingError? estimate;
  String? estimateIssue, restoreIssue;
  final errorController = TextEditingController();
  String get originalName =>
      widget.snapshot?['analysis_name'] as String? ?? metric.result.name;

  @override
  void dispose() {
    errorController.dispose();
    super.dispose();
  }

  void refreshEstimate() {
    estimate = null;
    estimateIssue = null;
    try {
      if (wind == null) throw const FormatException('Укажите ветер.');
      final selected = ids.toList()..sort();
      final obs = selectStandingObservations(
          metric: metric,
          ids: selected,
          heights: List.filled(selected.length, 0.0),
          wind: wind!,
          start: interval.start,
          end: interval.end);
      if (obs.duration < .5 * (interval.end - interval.start)) {
        throw const FormatException('Уточните интервал непрерывного движения.');
      }
      estimate = estimateTrackingError(obs, metric.scale.metersPerPixel,
          correctedCamera:
              metric.cameraReference == CameraReference.correctedTranslation);
    } on FormatException catch (e) {
      estimateIssue = e.message;
    }
    if (automatic) {
      fields['error'] = estimate?.meters.toStringAsPrecision(7) ?? '';
    }
    errorController.text = fields['error'] ?? '';
  }

  Map<String, Object?> get form => {
        'fields': Map<String, String>.of(fields),
        'ids': ids.toList()..sort(),
        'rigid': rigid,
        'terms': bendingTerms,
        'confirmed': confirmed,
        'constant_confirmed': constantConfirmed,
        'automatic': automatic,
        'range_s': [interval.start, interval.end],
      };

  void restore(Map<String, dynamic> snapshot) {
    final state = snapshot['form'] as Map;
    final range = (state['range_s'] as List).cast<num>();
    final points = List<int>.from(state['ids'] as List);
    final terms = state['terms'] as int;
    if (snapshot['schema'] != 'arborscan-standing-tree-beta-fit-v1' ||
        snapshot['model'] != 'linear_planar_stem_ritz_v1' ||
        range.length != 2 ||
        range.first < 0 ||
        range.last > metric.times.last ||
        range.first >= range.last ||
        ![2, 3].contains(terms) ||
        points.any((i) => i < 0 || i >= 4)) {
      throw const FormatException();
    }
    fields
      ..clear()
      ..addAll(Map<String, String>.from(state['fields'] as Map));
    ids
      ..clear()
      ..addAll(points);
    interval = RangeValues(range.first.toDouble(), range.last.toDouble());
    rigid = state['rigid'] as bool;
    bendingTerms = terms;
    confirmed = state['confirmed'] == true;
    constantConfirmed = state['constant_confirmed'] == true;
    automatic = state['automatic'] == true;
    refreshEstimate();
    final input = makeInput();
    if (jsonEncode(input.parameters.toJson()) !=
            jsonEncode(snapshot['parameters']) ||
        jsonEncode(input.observations.toJson()) !=
            jsonEncode(snapshot['observation']) ||
        jsonEncode(input.wind.toJson()) != jsonEncode(snapshot['wind']) ||
        input.positionErrorM != snapshot['position_error_m'] ||
        input.betaMax != snapshot['beta_search_max_kg_s']) {
      throw const FormatException();
    }
    final fit = StandingFitResult.fromJson(snapshot['fit'] as Map, input);
    result = fit;
    used = input;
    saved = viewing = true;
  }

  Future<void> saveFit() async {
    if (busy || saved || result == null || widget.setup == null) return;
    setState(() {
      busy = true;
      message = null;
    });
    try {
      final now = DateTime.now();
      final label = result!.beta == null
          ? 'β не определён'
          : 'β = ${f(result!.beta, 2)} кг/с';
      final record = MotionResult.fromJson({
        ...metric.result.toJson(),
        'name': '${originalName.replaceFirst(RegExp(r' · β$'), '')} · $label',
        'created': now.toIso8601String(),
        'beta_setup': widget.setup,
        'standing_fit': report(),
      });
      await (widget.archive ?? MotionArchive()).save(record);
      if (mounted) {
        setState(() {
          saved = true;
          message = 'Расчёт сохранён в видеоанализах.';
        });
      }
    } catch (_) {
      if (mounted) {
        setState(() => message =
            'Не удалось сохранить расчёт. Проверьте свободное место и повторите.');
      }
    } finally {
      if (mounted) setState(() => busy = false);
    }
  }

  @override
  void initState() {
    super.initState();
    try {
      final profile = data['stem'] as Map?;
      if (profile != null) {
        stem = StemEstimate(
            (profile['profile'] as List)
                .map((s) => StemStation((s['height_m'] as num).toDouble(),
                    (s['diameter_m'] as num).toDouble()))
                .toList(),
            (profile['density_kg_m3'] as num).toDouble());
      }
      crownMass = (data['crown_mass_kg'] as num?)?.toDouble();
      elasticPa = (data['elastic_modulus_pa'] as num?)?.toDouble();
      wind = _parseWind(data['wind'] as Map?);
    } on FormatException catch (e) {
      windError = e.message;
    } catch (_) {
      windError = 'Проверьте подготовленные параметры и данные ветра.';
    }
    final origin = (data['coordinate_frame']
        as Map?)?['origin_height_above_ground_m'] as num?;
    for (var id = 0; id < 4; id++) {
      if (origin != null) {
        final h =
            origin.toDouble() + (metric.tracks[id].first.position?.dy ?? 0);
        if (h >= 0 && (stem == null || h <= stem!.profile.last.heightM)) {
          fields['h$id'] = h.toStringAsFixed(3);
          if (h > 0) ids.add(id);
        }
      }
    }
    if (ids.length < 2) {
      ids.addAll([1, 2, 3]);
    }
    if (metric.result.contourTip) ids.remove(3);
    if (fields['h2'] != null) fields['crownBottom'] = fields['h2']!;
    if (fields['h3'] != null) fields['crownTop'] = fields['h3']!;

    if (stem != null && crownMass != null) {
      fields['betaMax'] =
          math.max(100.0, 5 * (stem!.massKg + crownMass!)).toStringAsFixed(0);
    }
    refreshEstimate();
    if (widget.snapshot != null) {
      try {
        restore(widget.snapshot!);
      } catch (_) {
        restoreIssue =
            'Сохранённый расчёт повреждён или несовместим. Откройте подготовку данных для нового подбора.';
      }
    }
  }

  WindHistory? _parseWind(Map? raw) {
    if (raw == null) return null;
    if (raw['method'] == 'constant_assumption') {
      return WindHistory.constant((raw['wind_xz_m_s'][0] as num).toDouble());
    }
    if (raw['method'] == 'synchronized_samples') {
      final samples = raw['samples'] as List;
      return WindHistory.samples(
          samples.map((e) => (e['time_s'] as num).toDouble()).toList(),
          samples
              .map((e) => (e['wind_xz_m_s'][0] as num?)?.toDouble())
              .toList());
    }
    throw const FormatException('Неизвестный формат ветра.');
  }

  List<String> get missing => [
        if (stem == null) 'объём, масса и профиль ствола',
        if (crownMass == null) 'масса кроны',
        if (elasticPa == null) 'модуль упругости древесины',
        if (wind == null) 'данные о горизонтальном ветре',
      ];

  void edit(VoidCallback action) {
    setState(() {
      action();
      saved = viewing = false;
      result = null;
      used = null;
      message = null;
    });
  }

  double number(String key, String label, {bool zero = false}) {
    final v = double.tryParse((fields[key] ?? '').trim().replaceAll(',', '.'));
    if (v == null || !v.isFinite || (zero ? v < 0 : v <= 0)) {
      throw FormatException('Проверьте поле «$label».');
    }
    return v;
  }

  String source(String key, String label) {
    final v = (fields[key] ?? '').trim();
    if (v.isEmpty) throw FormatException('Укажите $label.');
    return v;
  }

  StandingFitInput makeInput() {
    if (missing.isNotEmpty) {
      throw const FormatException(
          'Вернитесь к подготовке данных и заполните недостающие поля.');
    }
    if (!confirmed) {
      throw const FormatException('Подтвердите высоты и условия наблюдения.');
    }
    if (wind!.isConstant && !constantConfirmed) {
      throw const FormatException(
          'Подтвердите, что постоянный ветер соответствует условиям опыта.');
    }
    if (rigid == null) {
      throw const FormatException('Выберите тип закрепления корней.');
    }
    source('rootSource', 'источник или обоснование закрепления');
    source(
        'dampingSource', 'источник независимой оценки внутреннего затухания');
    final p = StandingTreeParameters(
        stem: stem!,
        elasticPa: elasticPa!,
        crownMassKg: crownMass!,
        crownBottomM: number('crownBottom', 'Нижняя граница кроны', zero: true),
        crownTopM: number('crownTop', 'Верхняя граница кроны'),
        structuralDampingRate:
            number('alpha', 'Коэффициент внутреннего затухания', zero: true),
        rootStiffnessNmRad: rigid! ? null : number('rootK', 'Жёсткость корней'),
        bendingTerms: bendingTerms);
    final selected = ids.toList()..sort();
    final heights = selected
        .map((id) => number('h$id', 'Высота точки ${id + 1}', zero: true))
        .toList();
    final obs = selectStandingObservations(
        metric: metric,
        ids: selected,
        heights: heights,
        wind: wind!,
        start: interval.start,
        end: interval.end);
    if (obs.duration < .5 * (interval.end - interval.start)) {
      throw const FormatException(
          'Непрерывный участок занимает меньше половины выбранного интервала.');
    }
    if (automatic && estimate == null) {
      throw FormatException(estimateIssue ?? 'Нет оценки погрешности.');
    }
    return StandingFitInput(
        parameters: p,
        observations: obs,
        wind: wind!,
        betaMax: number('betaMax', 'Верхняя граница β'),
        positionErrorM: number('error', 'Погрешность смещения'));
  }

  Future<void> runFit() async {
    if (busy) return;
    try {
      final input = makeInput();
      saved = viewing = false;
      setState(() {
        busy = true;
        message = null;
        result = null;
        used = null;
      });
      final fitted = await compute(fitStandingBeta, input);
      if (!mounted) return;
      setState(() {
        used = input;
        result = fitted;
        shownPoint = 0;
      });
    } on FormatException catch (e) {
      if (mounted) setState(() => message = e.message);
    } catch (_) {
      if (mounted) {
        setState(() => message =
            'Расчёт не выполнен. Проверьте устойчивость параметров, траектории и данные ветра.');
      }
    } finally {
      if (mounted) setState(() => busy = false);
    }
  }

  Map<String, Object?> report() {
    final fit = result!, input = used!;
    return {
      'schema': 'arborscan-standing-tree-beta-fit-v1',
      'analysis_name': originalName,
      'form': form,
      'tracking_error': estimate?.toJson(),
      'error_source': automatic ? 'automatic' : 'manual',
      'observation_created': widget.snapshot?['observation_created'] ??
          metric.result.created.toIso8601String(),
      'model': 'linear_planar_stem_ritz_v1',
      'parameters': input.parameters.toJson(),
      'sources': {
        'stem_geometry': data['geometry_source'],
        'density': data['density_source'],
        'mass_elastic_and_conditions': (data['inputs'] as Map?)?['fields']
            ?['extraSource'],
        'base': fields['rootSource'],
        'internal_damping': fields['dampingSource'],
        'wind': (data['wind'] as Map?)?['source'],
        'reference': (data['inputs'] as Map?)?['fields']?['referenceSource'],
      },
      'calibration': data['calibration'],
      'coordinate_frame': data['coordinate_frame'],
      'wind': input.wind.toJson(),
      'position_error_m': input.positionErrorM,
      'beta_search_max_kg_s': input.betaMax,
      'observation': input.observations.toJson(),
      'fit': fit.toJson(),
      'limitations':
          'Small planar deflections; fixed translation of base; crown load and mass uniform by height; assumed structural damping; conditional result, no field validation.',
    };
  }

  String csv() {
    final fit = result!, o = used!.observations;
    final b = StringBuffer(
        'time_s,point,height_m,measured_x_m,calculated_x_m,residual_m,partition\n');
    for (var i = 0; i < o.times.length; i++) {
      for (var j = 0; j < o.heights.length; j++) {
        final a = o.values[i][j], p = fit.predictions[i][j];
        b.writeln([
          o.times[i],
          o.points[j],
          o.heights[j],
          a,
          p,
          p - a,
          i < fit.trainFrames ? 'train' : 'validation'
        ].join(','));
      }
    }
    return b.toString();
  }

  Future<void> export(String extension) async {
    if (result == null || used == null || busy) return;
    final text = extension == 'json'
        ? const JsonEncoder.withIndent('  ').convert(report())
        : csv();
    setState(() => busy = true);
    try {
      final status = await saveMotionFile(extension, utf8.encode(text));
      if (mounted) {
        setState(() => message =
            status == 'saved' ? 'Файл сохранён.' : 'Сохранение отменено.');
      }
    } catch (_) {
      if (mounted) setState(() => message = 'Не удалось сохранить результат.');
    } finally {
      if (mounted) setState(() => busy = false);
    }
  }

  Widget field(String key, String label, {bool text = false}) => Padding(
      padding: const EdgeInsets.only(bottom: 8),
      child: TextFormField(
        key: ValueKey('standing-$key'),
        controller: key == 'error' ? errorController : null,
        initialValue: key == 'error' ? null : fields[key] ?? '',
        enabled: !busy,
        keyboardType: text
            ? TextInputType.text
            : const TextInputType.numberWithOptions(decimal: true),
        decoration: InputDecoration(labelText: label),
        onChanged: (v) => edit(() {
          if (key == 'error') automatic = false;
          fields[key] = v;
        }),
      ));
  Widget title(String text) => Padding(
      padding: const EdgeInsets.only(top: 16, bottom: 8),
      child: Text(text, style: Theme.of(context).textTheme.titleMedium));
  String f(double? n, [int decimals = 3]) =>
      n == null ? '—' : n.toStringAsFixed(decimals);

  Widget results() {
    final fit = result!, input = used!, o = input.observations;
    final theme = Theme.of(context);
    return Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
      title('Результат подбора'),
      if (saved) const Text('Сохранено в видеоанализах'),
      Text(
          fit.beta == null
              ? 'β не удалось надёжно определить'
              : 'β = ${f(fit.beta, 2)} кг/с',
          style: theme.textTheme.titleLarge),
      Text(
          '${automatic ? "Автооценка" : "Вручную"} · погрешность смещения ${f(input.positionErrorM * 1000, 2)} мм'),
      if (widget.setup != null && !saved)
        FilledButton.icon(
            onPressed: busy ? null : saveFit,
            icon: const Icon(Icons.save_outlined),
            label: const Text('Сохранить расчёт в историю')),
      if (fit.beta == null)
        Text('Лучший численный вариант ${f(fit.candidate, 2)} кг/с'),
      const Text(
          'Коэффициент относится к линейной модели аэродинамического сопротивления кроны при введённых параметрах.'),
      Text(
          'Диапазон чувствительности ${f(fit.lower, 2)} – ${f(fit.upper, 2)} кг/с'),
      Text(
          'Интервал ${f(o.times.first, 2)} – ${f(o.times.last, 2)} с · ${o.times.length} кадров'),
      Text('Расхождение на участке подбора ${f(fit.trainRmse, 5)} м'),
      Text(
          'Расхождение на последних ${o.times.length - fit.trainFrames} кадрах ${f(fit.validationRmse, 5)} м'),
      Text(
          'При уменьшении шага ${f(fit.integrationRmse, 5)} м · при уточнении формы ${f(fit.basisRmse, 5)} м'),
      if (fit.problems.isNotEmpty) ...[
        const SizedBox(height: 8),
        for (final warning in fit.problems)
          Padding(
              padding: const EdgeInsets.only(bottom: 4),
              child: Text(warning,
                  style: TextStyle(color: theme.colorScheme.error))),
      ],
      title('Сопоставление траекторий'),
      DropdownButtonFormField<int>(
          initialValue: shownPoint,
          isExpanded: true,
          decoration: const InputDecoration(labelText: 'Точка'),
          items: [
            for (var i = 0; i < o.points.length; i++)
              DropdownMenuItem(
                  value: i,
                  child:
                      Text('${o.points[i]} · ${motionLabels[o.points[i] - 1]}'))
          ],
          onChanged: busy ? null : (v) => setState(() => shownPoint = v ?? 0)),
      Text('Синий — видео, зелёный — модель, пунктир — начало проверки',
          style: theme.textTheme.bodySmall),
      SizedBox(
          height: 200,
          child: CustomPaint(
              painter: _FitPlot(
                  o.times,
                  o.values.map((r) => r[shownPoint]).toList(),
                  fit.predictions.map((r) => r[shownPoint]).toList(),
                  fit.trainFrames,
                  theme.colorScheme.onSurface))),
      title('Ошибка при разных β'),
      const Text(
          'Кривая показывает среднеквадратичное расхождение на участке подбора.'),
      SizedBox(
          height: 155,
          child: CustomPaint(
              painter: _ProfilePlot(
                  fit.profile, fit.candidate, theme.colorScheme.onSurface))),
      const SizedBox(height: 10),
      if (wind!.isConstant)
        const Text('Ветер принят постоянным по указанному источнику.'),
      OutlinedButton.icon(
          onPressed: busy ? null : () => export('json'),
          icon: const Icon(Icons.data_object),
          label: const Text('Сохранить параметры и результат JSON')),
      OutlinedButton.icon(
          onPressed: busy ? null : () => export('csv'),
          icon: const Icon(Icons.table_chart_outlined),
          label: const Text('Сохранить сравнение траекторий CSV')),
    ]);
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final maxT = metric.times.last;
    if (restoreIssue != null) {
      return Scaffold(
          appBar: AppBar(title: const Text('Сохранённый расчёт')),
          body: SafeArea(
              child: Padding(
                  padding: const EdgeInsets.all(20),
                  child: Text(restoreIssue!))));
    }
    if (viewing && result != null) {
      return Scaffold(
          appBar: AppBar(title: const Text('Расчёт из истории')),
          body: SafeArea(
              child: ListView(
                  key: const ValueKey('saved-fit'),
                  padding: const EdgeInsets.all(16),
                  children: [
                Text(originalName, style: theme.textTheme.titleMedium),
                OutlinedButton.icon(
                    onPressed:
                        busy ? null : () => setState(() => viewing = false),
                    icon: const Icon(Icons.tune),
                    label: const Text('Параметры модели')),
                results(),
                if (message != null) Text(message!)
              ])));
    }
    return Scaffold(
        appBar: AppBar(title: const Text('Модель дерева и β')),
        body: SafeArea(
            child: ListView(padding: const EdgeInsets.all(16), children: [
          Text('Изгиб стоящего дерева', style: theme.textTheme.titleLarge),
          const Text(
              'Подбор β по горизонтальному движению ствола и кроны под действием известного ветра.'),
          if (missing.isNotEmpty) ...[
            Text('Для расчёта заполните в предыдущем экране:',
                style: theme.textTheme.titleMedium),
            for (final m in missing) Text('• $m'),
            if (windError != null) Text(windError!),
            OutlinedButton(
                onPressed: () => Navigator.pop(context),
                child: const Text('К подготовке данных')),
          ] else ...[
            Text(
                'Высота ${f(stem!.profile.last.heightM, 2)} м · масса ствола ${f(stem!.massKg, 1)} кг'),
            Text(
                'Масса кроны ${f(crownMass, 1)} кг · E = ${f(elasticPa! / 1e9, 2)} ГПа'),
            Text(wind!.isConstant
                ? 'Ветер X — ${f(wind!.speeds.first)} м/с, постоянный'
                : 'Синхронный ряд ветра X, ${wind!.times.length} записей'),
            if (wind!.isConstant)
              MotionCheck(
                  value: constantConfirmed,
                  onChanged: busy
                      ? null
                      : (v) => edit(() => constantConfirmed = v ?? false),
                  title: const Text(
                      'Подтверждаю постоянный ветер в течение опыта')),
            title('Масса и сопротивление кроны распределены по высоте'),
            field('crownBottom', 'Нижняя граница живой кроны, м'),
            field('crownTop', 'Верхняя граница живой кроны, м'),
            title('Опора и внутренние потери'),
            DropdownButtonFormField<bool>(
                initialValue: rigid,
                decoration:
                    const InputDecoration(labelText: 'Закрепление основания'),
                items: const [
                  DropdownMenuItem(
                      value: true, child: Text('Жёсткое закрепление')),
                  DropdownMenuItem(
                      value: false, child: Text('Упругая вращательная опора'))
                ],
                onChanged: busy ? null : (v) => edit(() => rigid = v)),
            if (rigid == false)
              field('rootK', 'Вращательная жёсткость, Н·м/рад'),
            field('rootSource', 'Источник или обоснование закрепления',
                text: true),
            field('alpha', 'Внутреннее затухание α, 1/с'),
            field('dampingSource', 'Источник независимой оценки α', text: true),
            const Text(
                'α = cᵢ/m задаёт внутренние потери. Общее затухание движения также включает сопротивление воздуха. Введите независимую оценку внутренних потерь или обоснованное сценарное значение.'),
            DropdownButtonFormField<int>(
                initialValue: bendingTerms,
                decoration:
                    const InputDecoration(labelText: 'Число функций изгиба'),
                items: const [
                  DropdownMenuItem(
                      value: 2, child: Text('2 — основная модель')),
                  DropdownMenuItem(
                      value: 3, child: Text('3 — уточнённая модель'))
                ],
                onChanged:
                    busy ? null : (v) => edit(() => bendingTerms = v ?? 2)),
            title('Точки на стволе'),
            const Text(
                'Выберите минимум две различные высоты выше земли. Для точек кроны нужны ориентиры, движущиеся вместе с основной осью ствола.'),
            if (metric.result.contourTip)
              const Text(
                  'Точка 4 исключена из подбора β. Верх силуэта может переходить с листа на лист.'),
            for (var id = 0; id < (metric.result.contourTip ? 3 : 4); id++) ...[
              MotionCheck(
                  value: ids.contains(id),
                  onChanged: busy
                      ? null
                      : (v) => edit(() {
                            if (v == true) {
                              ids.add(id);
                            } else {
                              ids.remove(id);
                            }
                            refreshEstimate();
                          }),
                  title: Text('${id + 1} · ${motionLabels[id]}')),
              if (ids.contains(id))
                field('h$id', 'Высота точки ${id + 1} над землёй, м'),
            ],
            MotionCheck(
                value: confirmed,
                onChanged:
                    busy ? null : (v) => edit(() => confirmed = v ?? false),
                title: const Text(
                    'Высоты проверены, ствол близок к вертикали, изгиб и ветер X лежат в плоскости видео.')),
            title('Интервал и точность'),
            Text('${f(interval.start, 2)} – ${f(interval.end, 2)} с'),
            RangeSlider(
                values: interval,
                max: maxT,
                onChanged: busy
                    ? null
                    : (v) => edit(() {
                          interval = v;
                          estimate = null;
                          estimateIssue = null;
                          if (automatic) {
                            fields['error'] = '';
                            errorController.clear();
                          }
                        }),
                onChangeEnd: busy
                    ? null
                    : (v) => edit(() {
                          interval = v;
                          refreshEstimate();
                        })),
            if (estimate != null) ...[
              Text(
                  'Автооценка ${f(estimate!.meters * 1000, 2)} мм · ${f(estimate!.pixels, 2)} пикс.',
                  style: theme.textTheme.titleMedium),
              Text(
                  'По горизонтальному движению за первые ${estimate!.trainFrames} кадров участка. Учтены масштаб и разрешение.'),
              ExpansionTile(
                  tilePadding: EdgeInsets.zero,
                  title: const Text('Разброс по точкам'),
                  children: [
                    for (var j = 0; j < estimate!.points.length; j++)
                      Text(
                          'Точка ${estimate!.points[j]} · ${f(estimate!.jitter[j] * 1000, 2)} мм'),
                    Text(
                        'Для смещения учтены самая шумная точка, начальный кадр и запас ${f(estimate!.grid * 1000, 2)} мм на разрешение.'),
                    const Text(
                        'Быстрые движения могут завышать оценку. Плавный уход метки, ошибки масштаба и поворот камеры могут остаться незамеченными.'),
                  ]),
            ] else if (estimateIssue != null)
              Text(estimateIssue!),
            field('error', 'Ожидаемая погрешность смещения, м'),
            if (!automatic)
              TextButton(
                  onPressed: busy
                      ? null
                      : () => edit(() {
                            automatic = true;
                            refreshEstimate();
                          }),
                  child: const Text('Вернуть автоматическую оценку')),
            Text(automatic
                ? 'Оценка приблизительная. Проверьте, что точки не сместились на другие ветви. Для ручной калибровки измените поле.'
                : 'Используется введённое вручную значение.'),
            const SizedBox(height: 12),
            field('betaMax', 'Верхняя граница поиска β, кг/с'),
            const Text(
                'Оптимизация использует первые 70 % непрерывной записи, последние 30 % служат проверкой. Начальные смещения и скорости оцениваются вместе с подбором.'),
            const SizedBox(height: 10),
            FilledButton.icon(
                onPressed: busy ? null : runFit,
                icon: const Icon(Icons.analytics_outlined),
                label: const Text('Автоматически подобрать β')),
            if (busy) ...[
              const SizedBox(height: 8),
              const LinearProgressIndicator(),
              const Text('Моделирование траекторий…')
            ],
            if (result != null) results(),
          ],
          if (message != null)
            Padding(
                padding: const EdgeInsets.symmetric(vertical: 10),
                child: Text(message!)),
        ])));
  }
}

class _FitPlot extends CustomPainter {
  _FitPlot(
      this.times, this.measured, this.calculated, this.trainFrames, this.ink);
  final List<double> times, measured, calculated;
  final int trainFrames;
  final Color ink;
  @override
  void paint(Canvas canvas, Size size) {
    if (size.width < 90 || size.height < 60) return;
    final maxAbs = [...measured, ...calculated]
        .fold<double>(1e-8, (m, v) => math.max(m, v.abs()));
    final left = 55.0,
        top = 14.0,
        w = size.width - left - 8,
        h = size.height - 38;
    double x(int i) =>
        left + w * (times[i] - times.first) / (times.last - times.first);
    double y(double v) => top + h * .5 * (1 - v / maxAbs);
    _axisText(canvas, ink, maxAbs.toStringAsPrecision(3), Offset(left - 5, top),
        right: true);
    _axisText(canvas, ink, (-maxAbs).toStringAsPrecision(3),
        Offset(left - 5, top + h),
        right: true);
    _axisText(canvas, ink, '${times.last.toStringAsFixed(1)} с',
        Offset(left + w, top + h + 14),
        right: true);
    canvas.drawLine(Offset(left, y(0)), Offset(left + w, y(0)),
        Paint()..color = ink.withAlpha(70));
    final split = x(trainFrames);
    for (var p = top; p < top + h; p += 8) {
      canvas.drawLine(Offset(split, p), Offset(split, math.min(p + 4, top + h)),
          Paint()..color = ink.withAlpha(160));
    }
    for (final (values, color) in [
      (measured, const Color(0xff4384d3)),
      (calculated, const Color(0xff00926d))
    ]) {
      final path = Path()..moveTo(x(0), y(values.first));
      for (var i = 1; i < values.length; i++) {
        path.lineTo(x(i), y(values[i]));
      }
      canvas.drawPath(
          path,
          Paint()
            ..color = color
            ..style = PaintingStyle.stroke
            ..strokeWidth = 1.6);
    }
  }

  @override
  bool shouldRepaint(_FitPlot old) => true;
}

class _ProfilePlot extends CustomPainter {
  _ProfilePlot(this.profile, this.candidate, this.ink);
  final List<Map<String, Object>> profile;
  final double candidate;
  final Color ink;
  @override
  void paint(Canvas canvas, Size size) {
    if (profile.length < 2 || size.width < 90 || size.height < 60) return;
    final xs = profile.map((p) => p['beta_kg_s'] as double).toList();
    final ys = profile.map((p) => p['train_rmse_m'] as double).toList();
    final maxX = xs.last, maxY = ys.fold<double>(1e-8, math.max);
    final left = 54.0,
        w = size.width - left - 8,
        top = 12.0,
        h = size.height - 35;
    double x(double v) => left + w * v / maxX;
    double y(double v) => top + h * (1 - v / maxY);
    _axisText(canvas, ink, maxY.toStringAsPrecision(3), Offset(left - 5, top),
        right: true);
    _axisText(canvas, ink, '${maxX.toStringAsFixed(0)} кг/с',
        Offset(left + w, top + h + 13),
        right: true);
    final path = Path()..moveTo(x(xs.first), y(ys.first));
    for (var i = 1; i < xs.length; i++) {
      path.lineTo(x(xs[i]), y(ys[i]));
    }
    canvas.drawPath(
        path,
        Paint()
          ..color = const Color(0xff4384d3)
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.6);
    canvas.drawLine(
        Offset(x(candidate), top),
        Offset(x(candidate), top + h),
        Paint()
          ..color = const Color(0xff00926d)
          ..strokeWidth = 1.3);
  }

  @override
  bool shouldRepaint(_ProfilePlot old) => true;
}

void _axisText(Canvas canvas, Color ink, String text, Offset position,
    {bool right = false}) {
  final p = TextPainter(
      text: TextSpan(text: text, style: TextStyle(color: ink, fontSize: 10)),
      textDirection: TextDirection.ltr)
    ..layout();
  p.paint(canvas,
      Offset(position.dx - (right ? p.width : 0), position.dy - p.height / 2));
  p.dispose();
}
