import 'dart:convert';
import 'dart:math' as math;
import 'package:flutter/foundation.dart' show compute;
import 'package:flutter/material.dart';
import 'motion_consensus.dart';
import 'motion_result.dart';
import 'motion_export.dart';
import 'motion_sensor.dart';
import 'oscillation.dart';
import 'tree_motion.dart';

class MotionScience extends StatefulWidget {
  const MotionScience(this.result,
      {super.key, required this.vertical, required this.stable});
  final MotionResult result;
  final bool vertical, stable;
  @override
  State<MotionScience> createState() => _MotionScienceState();
}

class _MotionScienceState extends State<MotionScience> {
  late final r = widget.result;
  late final times = motionTimes(r);
  late bool vertical = widget.vertical;
  late int mode = widget.stable ? 1 : 0;
  late RangeValues interval = RangeValues(0, times.last);
  int point = 3;
  bool free = false, busy = false;
  double? mass;
  SensorSeries? sensor;
  int sensorAxis = 0;
  String? status;
  Oscillation? estimate, reference;
  SwayEstimate? sway;
  Oscillation? swaySensor;
  bool pending = true;
  int revision = 0;
  late final relativeTracks = [
    for (var id = 1; id < 4; id++)
      for (final y in [false, true]) motionSignal(r, id, y, 2),
  ];
  late List<double?> values;
  @override
  void initState() {
    super.initState();
    calculate();
    refreshSway();
  }

  Future<void> refreshSway() async {
    final request = ++revision;
    try {
      final result = await compute(estimateSway, (
        times: times,
        channels: relativeTracks,
        start: interval.start,
        end: interval.end
      ));
      if (!mounted || request != revision) return;
      setState(() {
        sway = result;
        pending = false;
        compareSway();
      });
    } catch (_) {
      if (!mounted || request != revision) return;
      setState(() {
        pending = false;
        status = 'Не удалось сравнить движение точек.';
      });
    }
  }

  void compareSway() {
    final a = sway, s = sensor;
    swaySensor = null;
    if (a == null || s == null) return;
    final ref = analyzeOscillation(s.times, s.channels[sensorAxis],
        start: a.start, end: a.end);
    if (ref != null && ref.start - a.start <= .20 && a.end - ref.end <= .20) {
      swaySensor = ref;
    }
  }

  void selectInterval(RangeValues range) {
    setState(() {
      revision++;
      interval = range;
      sway = null;
      swaySensor = null;
      pending = true;
      estimate = null;
      reference = null;
    });
  }

  bool get contourSelected => point == 3 && r.contourTip;

  void calculate() {
    if (contourSelected) free = false;
    values = motionSignal(r, point, vertical, mode);
    estimate = analyzeOscillation(times, values,
        start: interval.start, end: interval.end, freeDecay: free);
    final s = sensor;
    reference = s == null || estimate == null
        ? null
        : analyzeOscillation(s.times, s.channels[sensorAxis],
            start: estimate!.start, end: estimate!.end);
    // Compare matched windows only, allowing one sensor sample at each edge.
    if (reference != null &&
        (reference!.start - estimate!.start > .20 ||
            estimate!.end - reference!.end > .20)) {
      reference = null;
    }
  }

  void change(VoidCallback action) => setState(() {
        action();
        calculate();
      });
  String show(double? v, [int digits = 3]) =>
      v == null ? '—' : v.toStringAsFixed(digits);
  double? get error =>
      estimate?.frequency == null || reference?.frequency == null
          ? null
          : (estimate!.frequency! - reference!.frequency!).abs();
  double? get relativeError =>
      error == null ? null : 100 * error! / reference!.frequency!;
  String get basis =>
      ['В кадре', 'С поправкой камеры', 'Относительно точки 1'][mode];
  List<(String, String)> get commonLines {
    final a = sway;
    if (a == null) {
      return [('Общая частота', 'Недостаточно согласованных данных')];
    }
    final ref = swaySensor?.frequency;
    return [
      ('Общая частота по X и Y, Гц', show(a.hz)),
      ('Общий период, с', show(1 / a.hz)),
      ('Участок, с', '${show(a.start, 2)} – ${show(a.end, 2)}'),
      ('Совпадение относительно точки 1', '${a.points} из 3 точек'),
      ('Весь участок, Гц', show(a.full)),
      (
        'Способ оценки',
        a.blended
            ? 'Весь участок и две половины'
            : 'Только весь участок, предварительно'
      ),
      ('Первая и вторая половины, Гц', '${show(a.halfA)} / ${show(a.halfB)}'),
      ('Проверка', a.quality),
      if (a.competitor != null) ('Второй пик, Гц', show(a.competitor)),
      if (a.subpixel)
        ('Ограничение', 'Полуразмах меньше пикселя по каждой оси'),
      if (sensor != null) ...[
        ('Датчик на общем участке, Гц', show(ref)),
        if (ref != null)
          (
            'Расхождение общей частоты',
            '${show((ref - a.hz).abs())} Гц · ${show(100 * (ref - a.hz).abs() / ref, 1)} %'
          ),
      ],
    ];
  }

  List<(String, String)> get summary => [
        ...commonLines,
        if (r.contourTip) ('Точка 4', 'Верх силуэта, возможна смена листа'),
        (
          'Расчёт отдельной точки',
          'Амплитуда, спектр и затухание ниже относятся к выбранной оси'
        ),
        (
          'Точка',
          '${point + 1} · ${motionLabels[point]} · ${vertical ? 'Y' : 'X'}'
        ),
        ('Координаты', basis),
        (
          'Интервал, с',
          estimate == null
              ? 'Недостаточно данных'
              : '${show(estimate!.start, 2)} – ${show(estimate!.end, 2)}'
        ),
        ('Амплитуда (полуразмах), px', show(estimate?.rangeAmplitude)),
        ('Амплитуда гармоники, px', show(estimate?.amplitude)),
        ('Доминирующая частота, Гц', show(estimate?.frequency)),
        ('Период, с', show(estimate?.period)),
        ('Разрешение спектра, Гц', show(estimate?.resolution)),
        (
          'Свободное затухание',
          free ? 'Интервал указан пользователем' : 'Не задано'
        ),
        ('Затухание λ, 1/с', show(estimate?.decay)),
        ('Собственная частота модели, Гц', show(estimate?.naturalFrequency)),
        ('Эффективная масса, кг', show(mass, 2)),
        ('β модальный, кг/с', show(estimate?.beta(mass))),
        if (sensor != null) ...[
          ('Канал датчика', sensor!.names[sensorAxis]),
          ('Частота датчика, Гц', show(reference?.frequency)),
          ('Абсолютная разница, Гц', show(error)),
          ('Относительная разница, %', show(relativeError, 1)),
        ],
      ];
  Future<void> readSensor() async {
    setState(() => busy = true);
    try {
      final text = await motionFiles.invokeMethod<String>('read_sensor');
      if (text == null || !mounted) return;
      final s = SensorSeries.parse(text);
      change(() {
        sensor = s;
        sensorAxis = s.bestAxis(
            sway?.start ?? estimate?.start ?? interval.start,
            sway?.end ?? estimate?.end ?? interval.end);
        compareSway();
        status =
            'Датчик подключён. Проверьте соответствие дерева и времени начала.';
      });
    } on FormatException catch (e) {
      if (mounted) setState(() => status = e.message);
    } catch (_) {
      if (mounted) setState(() => status = 'Не удалось прочитать CSV датчика.');
    } finally {
      if (mounted) setState(() => busy = false);
    }
  }

  Future<void> export(bool pdf) async {
    final lines = summary;
    final a = estimate;
    final currentMode = mode;
    final signal = List<double?>.from(values);
    setState(() => busy = true);
    try {
      final bytes = pdf
          ? await motionPdf(
              r, currentMode, lines, a?.frequencies ?? [], a?.powers ?? [])
          : utf8.encode(motionCsv(r, signal, lines));
      if (!mounted) return;
      final answer = await saveMotionFile(pdf ? 'pdf' : 'csv', bytes);
      if (mounted) {
        setState(() => status =
            answer == 'saved' ? 'Файл сохранён' : 'Сохранение отменено');
      }
    } catch (_) {
      if (mounted) setState(() => status = 'Не удалось сохранить файл.');
    } finally {
      if (mounted) setState(() => busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final a = estimate;
    final theme = Theme.of(context);
    return Scaffold(
        appBar: AppBar(title: const Text('Параметры колебаний')),
        body: SafeArea(
            child: ListView(padding: const EdgeInsets.all(16), children: [
          Text('Общая частота по нескольким точкам',
              style: theme.textTheme.titleLarge),
          Text(
              'Интервал ${show(interval.start, 2)} – ${show(interval.end, 2)} с'),
          RangeSlider(
              values: interval,
              max: times.last,
              labels:
                  RangeLabels(show(interval.start, 2), show(interval.end, 2)),
              onChanged: busy ? null : selectInterval,
              onChangeEnd: busy
                  ? null
                  : (range) {
                      selectInterval(range);
                      change(() {});
                      refreshSway();
                    }),
          if (pending)
            const LinearProgressIndicator()
          else ...[
            for (final (label, value) in commonLines)
              Text('$label — $value',
                  style: label.startsWith('Общая частота')
                      ? theme.textTheme.titleMedium
                      : null),
            if (sway == null)
              const Text(
                  'Проверьте, что нижняя точка остаётся на стволе, а остальные видны на одном непрерывном участке. Попробуйте выбрать более длинный интервал.')
            else
              Text(sway!.blended
                  ? 'В оценку вошли весь участок и обе половины с весами ½, ¼ и ¼.'
                  : 'Показан предварительный результат всего участка. Проверьте разметку и повторите съёмку.'),
          ],
          const Text(
              'Учитываются обе оси точек 2–4 относительно точки 1. Датчик используется только для сравнения. Сдвиг камеры вычитается вместе с движением нижней точки. Поворот камеры может исказить результат.'),
          const Divider(height: 24),
          Text('Отдельная точка', style: theme.textTheme.titleLarge),
          const Text(
              'Выбор точки, оси и поправки влияет только на график и расчёты ниже.'),
          DropdownButtonFormField<int>(
              initialValue: point,
              isExpanded: true,
              decoration: const InputDecoration(labelText: 'Точка'),
              items: List.generate(
                  4,
                  (i) => DropdownMenuItem(
                      value: i, child: Text('${i + 1} · ${motionLabels[i]}'))),
              onChanged: busy ? null : (v) => change(() => point = v!)),
          DropdownButtonFormField<int>(
              initialValue: mode,
              isExpanded: true,
              decoration: const InputDecoration(labelText: 'Координаты'),
              items: [
                for (int i = 0; i < 3; i++)
                  DropdownMenuItem(
                      value: i,
                      child: Text([
                        'В кадре',
                        'С поправкой камеры',
                        'Относительно точки 1'
                      ][i]))
              ],
              onChanged: busy ? null : (v) => change(() => mode = v!)),
          const SizedBox(height: 8),
          SegmentedButton<bool>(
              segments: const [
                ButtonSegment(value: false, label: Text('X вправо')),
                ButtonSegment(value: true, label: Text('Y вниз'))
              ],
              selected: {
                vertical
              },
              onSelectionChanged:
                  busy ? null : (v) => change(() => vertical = v.first)),
          if (a != null) ...[
            Text(
                'Непрерывный участок ${show(a.start, 2)} – ${show(a.end, 2)} с · ${a.count} кадров'),
            Text('Амплитуда (полуразмах)  ${show(a.rangeAmplitude)} px',
                style: theme.textTheme.titleMedium),
            Text('Амплитуда гармоники  ${show(a.amplitude)} px'),
            Text('Частота  ${show(a.frequency)} Гц',
                style: theme.textTheme.titleMedium),
            Text('Период  ${show(a.period)} с'),
            Text('Разрешение спектра  ${show(a.resolution)} Гц'),
            if (a.frequencies.length > 1)
              SizedBox(
                  height: 145,
                  child: CustomPaint(
                      painter: _Spectrum(a, theme.colorScheme.primary))),
          ] else
            const Text(
                'Выберите более длинный участок с непрерывной траекторией.'),
          const Text(
              'Частота — выраженный максимум спектра в диапазоне 0,1–2 Гц. Для слабого или неоднозначного сигнала значение может отсутствовать. Амплитуда дана в пикселях.'),
          const Divider(height: 24),
          Text('Свободное затухание', style: theme.textTheme.titleMedium),
          CheckboxListTile(
              contentPadding: EdgeInsets.zero,
              value: free,
              subtitle: contourSelected
                  ? const Text(
                      'Выберите устойчивую метку. По верхнему краю силуэта затухание и β не оцениваются.')
                  : null,
              onChanged: busy || contourSelected
                  ? null
                  : (v) => change(() => free = v!),
              title: const Text(
                  'Выбран интервал свободных колебаний после прекращения нагрузки')),
          if (free) ...[
            Text('λ  ${show(a?.decay)} 1/с · R² ${show(a?.decayR2)}'),
            Text('Собственная частота  ${show(a?.naturalFrequency)} Гц'),
            TextField(
                enabled: !busy,
                keyboardType:
                    const TextInputType.numberWithOptions(decimal: true),
                decoration: const InputDecoration(
                    labelText: 'Эффективная масса моды, кг (если известна)'),
                onChanged: (v) => setState(() {
                      final m = double.tryParse(v.replaceAll(',', '.'));
                      mass = m != null && m.isFinite && m > 0 ? m : null;
                    })),
            Text('β  ${show(a?.beta(mass))} кг/с',
                style: theme.textTheme.titleMedium),
            const Text(
                'β = 2mλ для одномассовой линейной модели. Требуются минимум четыре согласованных убывающих пика и R² ≥ 0,90.')
          ],
          const Divider(height: 24),
          Text('Сравнение с акселерометром',
              style: theme.textTheme.titleMedium),
          const Text(
              'CSV с первой колонкой time_s (секунды от начала видео) и ускорением в остальных. Данные должны относиться к тому же дереву и записи.'),
          OutlinedButton.icon(
              onPressed: busy || pending ? null : readSensor,
              icon: const Icon(Icons.upload_file),
              label: const Text('Открыть CSV датчика')),
          if (sensor != null) ...[
            DropdownButtonFormField<int>(
                initialValue: sensorAxis,
                isExpanded: true,
                decoration: const InputDecoration(labelText: 'Канал датчика'),
                items: List.generate(
                    sensor!.names.length,
                    (i) => DropdownMenuItem(
                        value: i, child: Text(sensor!.names[i]))),
                onChanged: busy
                    ? null
                    : (v) => change(() {
                          sensorAxis = v!;
                          compareSway();
                        })),
            if (sway != null) ...[
              for (final (label, value) in commonLines.where((row) =>
                  row.$1.startsWith('Датчик') ||
                  row.$1.startsWith('Расхождение')))
                Text('$label — $value'),
              const Text('Для отдельной точки'),
            ],
            Text('Частота датчика  ${show(reference?.frequency)} Гц'),
            Text('Разница  ${show(error)} Гц · ${show(relativeError, 1)} %'),
            if (reference == null)
              const Text(
                  'Совпадающий непрерывный интервал датчика отсутствует.'),
          ],
          if (status != null) Text(status!),
          if (busy) const LinearProgressIndicator(),
          const SizedBox(height: 12),
          FilledButton.icon(
              onPressed: busy || pending ? null : () => export(true),
              icon: const Icon(Icons.picture_as_pdf_outlined),
              label: const Text('Экспорт графиков PDF')),
          OutlinedButton.icon(
              onPressed: busy || pending ? null : () => export(false),
              icon: const Icon(Icons.table_chart_outlined),
              label: const Text('Экспорт данных CSV')),
        ])));
  }
}

class _Spectrum extends CustomPainter {
  _Spectrum(this.a, this.color);
  final Oscillation a;
  final Color color;
  @override
  void paint(Canvas canvas, Size size) {
    final peak = a.powers.reduce(math.max);
    if (peak <= 0) return;
    final left = 8.0, bottom = size.height - 20, width = size.width - 16;
    final f0 = a.frequencies.first, f1 = a.frequencies.last;
    final path = Path();
    for (int i = 0; i < a.powers.length; i++) {
      final x = left + width * (a.frequencies[i] - f0) / (f1 - f0);
      final y = bottom - (bottom - 8) * a.powers[i] / peak;
      if (i == 0) {
        path.moveTo(x, y);
      } else {
        path.lineTo(x, y);
      }
    }
    canvas.drawPath(
        path,
        Paint()
          ..color = color
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.5);
    for (final f in [f0, f1]) {
      final label = TextPainter(
          text: TextSpan(
              text: '${f.toStringAsFixed(2)} Гц',
              style: TextStyle(color: color, fontSize: 12)),
          textDirection: TextDirection.ltr)
        ..layout();
      label.paint(canvas,
          Offset(f == f0 ? left : size.width - left - label.width, bottom + 1));
      label.dispose();
    }
  }

  @override
  bool shouldRepaint(_Spectrum old) => old.a != a || old.color != color;
}
