import 'dart:io';
import 'dart:math' as math;
import 'package:flutter/material.dart';
import 'motion_check.dart';
import 'axis_panel.dart';
import 'wind_response_page.dart';

import 'motion_result.dart';
import 'tracking_error.dart';
import 'tree_motion.dart';
import 'motion_science_page.dart';
import 'beta_motion_page.dart';

String _sec(int us) => (us / 1e6).toStringAsFixed(2).replaceAll('.', ',');
String _stamp(DateTime d) {
  String two(int v) => v.toString().padLeft(2, '0');
  return '${two(d.day)}.${two(d.month)}.${d.year} · ${two(d.hour)}:${two(d.minute)}:${two(d.second)}';
}

class MotionCharts extends StatefulWidget {
  const MotionCharts(this.data,
      {super.key, this.saved = false, this.firstFrame});
  final MotionResult data;
  final bool saved;
  final File? firstFrame;
  @override
  State<MotionCharts> createState() => _MotionChartsState();
}

class _MotionChartsState extends State<MotionCharts> {
  late bool stable = widget.data.reliable > 0;
  bool vertical = false;
  int frame = 0;
  bool saving = false;
  bool done = false;
  final visible = <int>{0, 1, 2, 3};
  final errors = <(bool, bool), List<double?>>{};

  Future<void> save() async {
    final r = widget.data;
    String name = '';
    final value = await showDialog<String>(
        context: context,
        builder: (ctx) => AlertDialog(
                title: const Text('Сохранить анализ'),
                content: SingleChildScrollView(
                    child: Column(mainAxisSize: MainAxisSize.min, children: [
                  TextField(
                      maxLength: 60,
                      onChanged: (v) => name = v,
                      decoration: InputDecoration(
                          labelText: 'Название', hintText: r.name)),
                  const Text(
                      'На устройстве сохранятся точки, правки и графики. Само видео не копируется. Результаты доступны всем, кто пользуется приложением на этом телефоне.')
                ])),
                actions: [
                  TextButton(
                      onPressed: () => Navigator.pop(ctx),
                      child: const Text('Отмена')),
                  FilledButton(
                      onPressed: () => Navigator.pop(
                          ctx, name.trim().isEmpty ? r.name : name.trim()),
                      child: const Text('Сохранить'))
                ]));
    if (value == null || !mounted) return;
    setState(() => saving = true);
    try {
      await MotionArchive()
          .save(MotionResult.fromJson({...r.toJson(), 'name': value}));
      if (mounted) setState(() => done = true);
    } catch (_) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(const SnackBar(
            content: Text(
                'Не удалось записать результат. Проверьте свободное место.')));
      }
    } finally {
      if (mounted) setState(() => saving = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final r = widget.data;
    final noise = errors.putIfAbsent(
        (stable, vertical),
        () => List.generate(
            4,
            (id) => previewTrackingPixels(r, id,
                stable: stable, vertical: vertical)));
    final theme = Theme.of(context);
    final colors = theme.brightness == Brightness.dark
        ? const [
            Color(0xffffb44c),
            Color(0xffff8c98),
            Color(0xff83e5b3),
            Color(0xff9ec6ff)
          ]
        : const [
            Color(0xff9b5800),
            Color(0xffb33555),
            Color(0xff00755c),
            Color(0xff3559b3)
          ];
    double? value(int i, int id) {
      final d = r.delta(i, id, stable);
      return vertical ? d?.dy : d?.dx;
    }

    String first(int i) =>
        i < 0 ? 'без пропусков' : 'первый пропуск на ${_sec(r.times[i])} с';
    final a = r.comparison;
    return Scaffold(
        appBar: AppBar(title: const Text('Движение дерева')),
        body: SafeArea(
            child: ListView(
                padding: const EdgeInsets.fromLTRB(18, 10, 18, 32),
                children: [
              Text(r.name, style: theme.textTheme.titleLarge),
              if (r.contourTip)
                const Text(
                    'Точка 4 показывает верх силуэта. При порывах самым высоким может стать другой лист. Для оценки изгиба ствола используйте устойчивые метки.'),
              Text('${_stamp(r.created)} · ${r.width} × ${r.height}'),
              const SizedBox(height: 12),
              Text(
                  'Все четыре точки в ${r.complete} из ${r.times.length} кадров',
                  style: theme.textTheme.titleMedium),
              Text(
                  'Автовосстановлений — ${r.returns}  ·  Правок после старта — ${r.edits}'),
              if (r.axis != null) AxisPanel(r),
              if (a.isNotEmpty) ...[
                const Divider(height: 24),
                Text('Сравнение без последующих правок',
                    style: theme.textTheme.titleMedium),
                Text('Одинаковые исходные точки, ${r.times.length} кадров'),
                Text('v39   ${a[0]} · ${first(a[2])}'),
                Text('v40   ${a[1]} · ${first(a[3])}'),
                Text('Выбранные точки   ${r.complete} · ${first(r.firstLost)}'),
                const Text(
                    'Показана непрерывность отслеживания. Точность координат не проверена.'),
              ],
              const SizedBox(height: 12),
              OutlinedButton.icon(
                  onPressed: () => Navigator.push(
                      context,
                      MaterialPageRoute(
                          builder: (_) =>
                              WindResponsePage(result: r, stable: stable))),
                  icon: const Icon(Icons.scatter_plot_outlined),
                  label: const Text('Ветер и отклонение')),
              const SizedBox(height: 8),
              if (r.standingFit != null)
                FilledButton.icon(
                    onPressed: () => Navigator.push(
                        context,
                        MaterialPageRoute(
                            builder: (_) => BetaMotionPage(r, openFit: true))),
                    icon: const Icon(Icons.history),
                    label: const Text('Открыть сохранённый расчёт β')),
              FilledButton.icon(
                  onPressed: () => Navigator.push(
                      context,
                      MaterialPageRoute(
                          builder: (_) => BetaMotionPage(r,
                              firstFrame: widget.firstFrame))),
                  icon: const Icon(Icons.calculate_outlined),
                  label: const Text('Подготовка расчёта β')),
              const SizedBox(height: 8),
              OutlinedButton.icon(
                  onPressed: () => Navigator.push(
                      context,
                      MaterialPageRoute(
                          builder: (_) => MotionScience(r,
                              vertical: vertical, stable: stable))),
                  icon: const Icon(Icons.analytics_outlined),
                  label: const Text('Параметры колебаний и экспорт')),
              const Divider(height: 24),
              Text('Смещение от первого кадра',
                  style: theme.textTheme.titleMedium),
              const SizedBox(height: 8),
              SegmentedButton<bool>(segments: const [
                ButtonSegment(value: false, label: Text('X вправо')),
                ButtonSegment(value: true, label: Text('Y вниз'))
              ], selected: {
                vertical
              }, onSelectionChanged: (v) => setState(() => vertical = v.first)),
              SwitchListTile.adaptive(
                  contentPadding: EdgeInsets.zero,
                  title: const Text('Вычесть сдвиг камеры'),
                  subtitle: Text(
                      'Фон согласован на ${r.reliable} из ${r.times.length - 1} следующих кадров'),
                  value: stable,
                  onChanged: r.reliable == 0
                      ? null
                      : (v) => setState(() => stable = v)),
              ExpansionTile(
                  tilePadding: EdgeInsets.zero,
                  title:
                      Text('Погрешность отслеживания ${vertical ? "Y" : "X"}'),
                  subtitle: Text(noise.every((v) => v == null)
                      ? 'Нет непрерывной записи для оценки'
                      : 'По точкам, пикс.  ${noise.map((v) => v?.toStringAsFixed(2) ?? "—").join("  ·  ")}'),
                  children: [
                    for (var j = 0; j < 4; j++)
                      Text(
                          '${j + 1} · ${motionLabels[j]} · ${noise[j]?.toStringAsFixed(2) ?? "—"} пикс.'),
                    const Text(
                        'Оценка по первым 70 % самого длинного непрерывного участка каждой точки. Нужны 8 секунд и 32 кадра. Быстрое движение влияет на оценку, а плавное смещение метки может остаться незамеченным. Для β берётся общий участок с ветром.')
                  ]),
              Text('Пиксели · ${_sec(r.times[frame])} с · кадр ${frame + 1}',
                  style: theme.textTheme.bodySmall),
              const SizedBox(height: 8),
              SizedBox(
                  height: 198,
                  child: CustomPaint(
                      painter: _Plot(r, colors, theme.colorScheme.onSurface,
                          visible.toSet(), frame, value))),
              Slider(
                  value: frame.toDouble(),
                  min: 0,
                  max: r.times.length - 1.0,
                  onChanged: (v) => setState(() => frame = v.round()),
                  semanticFormatterCallback: (v) =>
                      '${_sec(r.times[v.round()])} с'),
              for (int id = 0; id < 4; id++)
                MotionCheck(
                    dense: true,
                    activeColor: colors[id],
                    title: Text('${id + 1} · ${motionLabels[id]}',
                        style: TextStyle(color: colors[id])),
                    secondary: Text(value(frame, id)
                            ?.toStringAsFixed(2)
                            .replaceAll('.', ',') ??
                        '—'),
                    value: visible.contains(id),
                    onChanged: (v) => setState(() {
                          if (v == true) {
                            visible.add(id);
                          } else if (visible.length > 1) {
                            visible.remove(id);
                          }
                        })),
              const Text(
                  'Разрывы означают потерю точки или ненадёжный фон при включённой компенсации. Измеряется сдвиг в плоскости кадра. Поворот и приближение камеры не компенсируются. Ветви на фоне могут исказить результат.'),
              const SizedBox(height: 10),
              for (int j = 0; j < 4; j++)
                Text(
                    '№ ${j + 1} · пропущено ${r.rows.where((row) => row[j] == null).length} · восстановлено ${r.recoveries[j]}'),
            ])),
        bottomNavigationBar: widget.saved
            ? null
            : SafeArea(
                child: Padding(
                    padding: const EdgeInsets.all(12),
                    child: FilledButton.icon(
                        onPressed: saving || done ? null : save,
                        icon: Icon(done ? Icons.check : Icons.save_outlined),
                        label: Text(done
                            ? 'Сохранено на телефоне'
                            : 'Сохранить результат')))));
  }
}

class _Plot extends CustomPainter {
  _Plot(this.r, this.colors, this.ink, this.visible, this.frame, this.value);
  final MotionResult r;
  final List<Color> colors;
  final Color ink;
  final Set<int> visible;
  final int frame;
  final double? Function(int, int) value;
  @override
  void paint(Canvas canvas, Size size) {
    var scale = .5;
    for (final id in visible) {
      for (int i = 0; i < r.times.length; i++) {
        scale = math.max(scale, value(i, id)?.abs() ?? 0);
      }
    }
    scale = (scale * 2).ceil() / 2;
    final top = 10.0,
        left = 48.0,
        h = size.height - 36,
        w = size.width - left - 9;
    double x(int i) => left + w * r.times[i] / r.times.last;
    double y(double v) => top + h * .5 * (1 - v / scale);
    void label(String s, double dx, double dy, double align) {
      final t = TextPainter(
          text: TextSpan(text: s, style: TextStyle(color: ink, fontSize: 11)),
          textDirection: TextDirection.ltr)
        ..layout();
      t.paint(canvas, Offset(dx - t.width * align, dy - t.height / 2));
      t.dispose();
    }

    final grid = Paint()..color = ink.withAlpha(55);
    for (final n in [-1, 0, 1]) {
      final v = n * scale;
      canvas.drawLine(Offset(left, y(v)), Offset(left + w, y(v)), grid);
      label(v.toStringAsFixed(1).replaceAll('.', ','), left - 6, y(v), 1);
    }
    for (final t in [0.0, .5, 1.0]) {
      label('${_sec((r.times.last * t).round())} с', left + w * t, top + h + 15,
          t);
    }
    canvas.drawLine(Offset(x(frame), top), Offset(x(frame), top + h),
        Paint()..color = ink.withAlpha(150));
    for (final id in visible) {
      final pen = Paint()
        ..color = colors[id]
        ..strokeWidth = 1.6
        ..style = PaintingStyle.stroke;
      Offset? prev;
      for (int i = 0; i < r.times.length; i++) {
        final v = value(i, id);
        if (v == null) {
          prev = null;
          continue;
        }
        final pt = Offset(x(i), y(v));
        if (prev != null) {
          canvas.drawLine(prev, pt, pen);
        } else {
          canvas.drawCircle(pt, .9, pen);
        }
        if (i == frame) canvas.drawCircle(pt, 3, pen);
        prev = pt;
      }
    }
  }

  @override
  bool shouldRepaint(_Plot old) => true;
}

class MotionHistory extends StatefulWidget {
  const MotionHistory({super.key});
  @override
  State<MotionHistory> createState() => _MotionHistoryState();
}

class _MotionHistoryState extends State<MotionHistory> {
  final store = MotionArchive();
  late Future<List<File>> files = store.list();
  Future<void> remove(File f) async {
    final ok = await showDialog<bool>(
        context: context,
        builder: (c) => AlertDialog(
                title: const Text('Удалить результат с телефона?'),
                content: const Text('Исходное видео сохранится.'),
                actions: [
                  TextButton(
                      onPressed: () => Navigator.pop(c, false),
                      child: const Text('Отмена')),
                  TextButton(
                      onPressed: () => Navigator.pop(c, true),
                      child: const Text('Удалить'))
                ]));
    if (ok != true || !mounted) return;
    try {
      await f.delete();
      if (mounted) setState(() => files = store.list());
    } catch (_) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
            const SnackBar(content: Text('Не удалось удалить запись.')));
      }
    }
  }

  @override
  Widget build(BuildContext context) => Scaffold(
      appBar: AppBar(title: const Text('Видеоанализы')),
      body: SafeArea(
          child: FutureBuilder<List<File>>(
              future: files,
              builder: (context, s) {
                if (s.hasError) {
                  return const Center(
                      child: Text('Не удалось открыть список.'));
                }
                if (!s.hasData) {
                  return const Center(child: CircularProgressIndicator());
                }
                if (s.data!.isEmpty) {
                  return const Center(
                      child: Text('Сохранённых анализов пока нет.'));
                }
                return ListView.builder(
                    itemCount: s.data!.length,
                    itemBuilder: (context, index) {
                      final f = s.data![index];
                      return FutureBuilder<MotionResult>(
                          key: ValueKey(f.path),
                          future: store.read(f),
                          builder: (c, item) {
                            final d = item.data;
                            return Card(
                                margin: const EdgeInsets.fromLTRB(14, 6, 14, 6),
                                clipBehavior: Clip.antiAlias,
                                child: ListTile(
                                    leading: Icon(d?.standingFit == null
                                        ? Icons.timeline
                                        : Icons.functions),
                                    title: Text(d?.name ??
                                        (item.hasError
                                            ? 'Ошибка чтения'
                                            : 'Загрузка…')),
                                    subtitle: d == null
                                        ? null
                                        : Text(
                                            '${_stamp(d.created)} · ${d.complete}/${d.times.length}'),
                                    onTap: d == null
                                        ? null
                                        : () async {
                                            await Navigator.push(
                                                context,
                                                MaterialPageRoute(
                                                    builder: (_) =>
                                                        MotionCharts(d,
                                                            saved: true)));
                                            if (mounted) {
                                              setState(
                                                  () => files = store.list());
                                            }
                                          },
                                    trailing: IconButton(
                                        icon: const Icon(Icons.delete_outline),
                                        tooltip: 'Удалить',
                                        onPressed: () => remove(f))));
                          });
                    });
              })));
}
