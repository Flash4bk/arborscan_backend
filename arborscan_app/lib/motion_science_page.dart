import 'dart:convert';
import 'dart:math' as math;
import 'package:flutter/material.dart';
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
  late List<double?> values;
  @override
  void initState() {
    super.initState();
    calculate();
  }

  void calculate() {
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
  List<(String, String)> get summary => [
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
            estimate?.start ?? interval.start, estimate?.end ?? interval.end);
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
          Text('Измерение колебаний', style: theme.textTheme.titleLarge),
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
          Text(
              'Интервал ${show(interval.start, 2)} – ${show(interval.end, 2)} с'),
          RangeSlider(
              values: interval,
              max: times.last,
              labels:
                  RangeLabels(show(interval.start, 2), show(interval.end, 2)),
              onChanged: busy ? null : (v) => setState(() => interval = v),
              onChangeEnd: busy ? null : (_) => change(() {})),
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
              onChanged: busy ? null : (v) => change(() => free = v!),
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
              onPressed: busy ? null : readSensor,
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
                onChanged: busy ? null : (v) => change(() => sensorAxis = v!)),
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
              onPressed: busy ? null : () => export(true),
              icon: const Icon(Icons.picture_as_pdf_outlined),
              label: const Text('Экспорт графиков PDF')),
          OutlinedButton.icon(
              onPressed: busy ? null : () => export(false),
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
