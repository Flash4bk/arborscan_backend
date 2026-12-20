import 'dart:convert';
import 'dart:math' as math;
import 'package:flutter/material.dart';
import 'axis_motion.dart';
import 'motion_export.dart';
import 'motion_result.dart';

String axisCsv(MotionResult r) {
  final axis = r.axis!;
  final csv = StringBuffer(
      'time_us,stem_shift_px,bow_px,crown_relative_px,crown_mad_px,stem_inliers,crown_valid');
  for (int i = 0; i < axis.rows.first.length; i++) {
    final key = i < 9 ? 'stem${i + 1}' : 'crown${i - 8}';
    csv.write(',${key}_x_px,${key}_y_px');
  }
  csv.writeln();
  for (int i = 0; i < r.times.length; i++) {
    final p = axis.samples[i];
    csv.writeln([
      r.times[i],
      decimal(p.stem, 6),
      decimal(p.bow, 6),
      decimal(p.crown, 6),
      decimal(p.local, 6),
      p.stemCount,
      p.crownCount,
      for (final v in axis.rows[i]) ...[decimal(v?.x, 6), decimal(v?.y, 6)]
    ].join(','));
  }
  return csv.toString();
}

class AxisPanel extends StatefulWidget {
  const AxisPanel(this.result, {super.key});
  final MotionResult result;
  @override
  State<AxisPanel> createState() => _AxisPanelState();
}

class _AxisPanelState extends State<AxisPanel> {
  int frame = 0;
  bool busy = false;
  String fmt(double? x) => x == null
      ? '—'
      : (x.abs() < .005 ? 0.0 : x).toStringAsFixed(2).replaceAll('.', ',');
  Future<void> export() async {
    setState(() => busy = true);
    var message = 'Не удалось сохранить CSV';
    try {
      final state = await saveMotionFile(
          'csv', utf8.encode('\ufeff${axisCsv(widget.result)}'));
      message = state == 'saved' ? 'Таблица сохранена' : 'Сохранение отменено';
    } catch (_) {
      message = 'Не удалось сохранить CSV';
    } finally {
      if (mounted) {
        setState(() => busy = false);
        ScaffoldMessenger.of(context)
            .showSnackBar(SnackBar(content: Text(message)));
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final r = widget.result;
    final a = r.axis!;
    final values = a.samples;
    final p = values[frame];
    final theme = Theme.of(context);
    final dark = theme.brightness == Brightness.dark;
    final valid = values.where((s) => s.bow != null).length;
    final paired = values.where((s) => s.crown != null).length;
    final peak =
        values.fold(0.0, (double v, s) => math.max(v, s.bow?.abs() ?? 0.0));
    Widget trace(String name, Color c, double? Function(AxisSample) f) {
      final series = values.map(f).toList();
      final max =
          series.fold(0.0, (double v, x) => math.max(v, x?.abs() ?? 0.0));
      return Padding(
          padding: const EdgeInsets.only(top: 12),
          child:
              Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            Row(children: [
              Expanded(
                  child: Text(name,
                      style: theme.textTheme.titleSmall?.copyWith(color: c))),
              Text('${fmt(f(p))} пикс.')
            ]),
            if (series.any((x) => x != null)) ...[
              SizedBox(
                  height: 65,
                  child: CustomPaint(
                      painter: _Trace(
                          r.times,
                          series,
                          frame,
                          math.max(max, 1.0),
                          c,
                          theme.colorScheme.outlineVariant))),
              Text('Максимум по модулю  ${fmt(max)} пикс.',
                  style: theme.textTheme.bodySmall),
            ] else
              const Text('Недостаточно устойчивых меток'),
          ]));
    }

    return Card(
        child: ExpansionTile(
            leading: const Icon(Icons.multiline_chart),
            title: const Text('Ствол и крона'),
            subtitle: Text(valid == 0
                ? 'Нет согласованных уровней ствола'
                : 'Изгиб · до ${fmt(peak)} пикс.'),
            childrenPadding: const EdgeInsets.fromLTRB(14, 0, 14, 16),
            expandedCrossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
          Text(
              'Ствол прослежен в $valid из ${r.times.length} кадров, вместе с кроной — в $paired.'),
          if (valid > 0 && peak < 1)
            const Text(
                'Изгиб меньше пикселя. На этом видео его трудно отличить от шума измерения.'),
          trace(
              'Верх участка относительно низа',
              dark ? Colors.amber.shade200 : Colors.brown.shade700,
              (s) => s.stem),
          trace(
              'Изгиб середины ствола', theme.colorScheme.primary, (s) => s.bow),
          trace(
              'Крона относительно ствола',
              dark ? Colors.lightBlue.shade200 : Colors.blue.shade800,
              (s) => s.crown),
          Slider(
              value: frame.toDouble(),
              min: 0,
              max: (values.length - 1).toDouble(),
              onChanged: (v) => setState(() => frame = v.round())),
          Text(
              '${fmt(r.times[frame] / 1e6)} с  ·  кадр ${frame + 1} из ${r.times.length}',
              textAlign: TextAlign.center),
          const Divider(),
          Text(
              'Опоры ствола  ${p.stemCount}/9   ·   Метки кроны  ${p.crownCount}/${a.rows.first.length - 9}'),
          Text('Разброс движений ветвей и листьев  ${fmt(p.local)} пикс.'),
          const SizedBox(height: 8),
          const Text(
              'По горизонтали графиков идёт время. Для каждого графика свой масштаб по вертикали. Плюс означает сдвиг вправо от положения на первом кадре. Пробелы означают нехватку меток.'),
          const SizedBox(height: 8),
          const Text(
              'Изгиб показывает, насколько середина видимого участка отошла от линии между его концами. Для кроны берём медиану сдвигов минимум трёх меток и вычитаем движение верха участка. Разброс — медиана расстояний до общего сдвига кроны.'),
          const SizedBox(height: 8),
          const Text(
              'Это оценки по изображению. В движение кроны может входить изгиб скрытой части ствола. Отдельно различить лист и ветку по этим меткам нельзя. Не используйте графики для вывода о безопасности дерева.'),
          OutlinedButton.icon(
              onPressed: busy ? null : export,
              icon: const Icon(Icons.file_download_outlined),
              label: const Text('Сохранить данные меток в CSV')),
        ]));
  }
}

class _Trace extends CustomPainter {
  _Trace(this.time, this.values, this.frame, this.limit, this.color, this.grid);
  final List<int> time;
  final List<double?> values;
  final int frame;
  final double limit;
  final Color color, grid;
  @override
  void paint(Canvas canvas, Size size) {
    double x(int i) => time[i] / time.last * size.width;
    double y(double value) => size.height * (.5 - .44 * value / limit);
    final line = Paint()..color = grid;
    canvas.drawLine(Offset(0, y(0)), Offset(size.width, y(0)), line);
    final path = Path();
    bool gap = true;
    for (int i = 0; i < time.length; i++) {
      final value = values[i];
      if (value == null) {
        gap = true;
        continue;
      }
      if (gap || i > 0 && time[i] - time[i - 1] > 251000) {
        path.moveTo(x(i), y(value));
      } else {
        path.lineTo(x(i), y(value));
      }
      gap = false;
    }
    canvas.drawPath(
        path,
        Paint()
          ..color = color
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1.5);
    canvas.drawLine(Offset(x(frame), 0), Offset(x(frame), size.height),
        line..color = color);
    if (values[frame] != null) {
      canvas.drawCircle(Offset(x(frame), y(values[frame]!)), 3, line);
    }
  }

  @override
  bool shouldRepaint(_Trace old) =>
      old.frame != frame || old.color != color || old.values != values;
}
