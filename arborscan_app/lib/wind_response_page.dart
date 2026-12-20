import 'dart:convert';
import 'dart:math' as math;
import 'package:flutter/material.dart';
import 'motion_check.dart';

import 'app_theme.dart';
import 'beta_motion.dart';
import 'magnolia_samples.dart';
import 'magnolia_samples47.dart';
import 'motion_export.dart';
import 'motion_result.dart';
import 'standing_tree_model.dart';
import 'tree_motion.dart';
import 'wind_response.dart';

String _n(double x, [int digits = 2]) =>
    x.toStringAsFixed(digits).replaceAll('.', ',');
String _r(double? r) => r == null ? '—' : _n(r, 3);

class WindResponsePage extends StatefulWidget {
  const WindResponsePage(
      {super.key, this.result, this.csv, this.scale, this.stable = false});
  final MotionResult? result;
  final String? csv;
  final VideoScale? scale;
  final bool stable;
  @override
  State<WindResponsePage> createState() => _WindResponseState();
}

class _WindResponseState extends State<WindResponsePage> {
  bool latest = true;
  bool spread = true, busy = false, aligned = false;
  late bool stable = widget.stable;
  int point = 3, seconds = 5, index = 0;
  WindHistory? wind;
  VideoScale? scale;
  String? message;
  bool get demo => widget.result == null;
  String get unit => scale == null ? 'пикс.' : 'мм';
  double get factor => scale == null ? 1 : scale!.metersPerPixel * 1000;
  @override
  void initState() {
    super.initState();
    final saved = widget.result?.betaSetup;
    final raw = widget.csv ??
        (saved?['wind_aligned'] == true ? saved!['wind_csv'] : null);
    if (raw is String) {
      try {
        wind = parseHorizontalWind(raw);
        aligned = true;
      } on FormatException catch (e) {
        message = e.message;
      }
    }
    scale = widget.scale;
    if (widget.csv == null && scale == null && saved?['plane'] == true) {
      try {
        final fields = saved!['fields'] as Map;
        double number(String k) =>
            double.parse((fields[k] as String).replaceAll(',', '.'));
        Offset xy(String k) {
          final p = saved[k] as List;
          return Offset(
              (p.first as num).toDouble(), (p.last as num).toDouble());
        }

        final m = number('length');
        if (saved['first'] != null) {
          scale = VideoScale.fromPoints(
              widget.result!, m, xy('first'), xy('second'));
        } else if (number('pixels') <=
            Offset(widget.result!.width - 1.0, widget.result!.height - 1.0)
                .distance) {
          scale = VideoScale(m, number('pixels'));
        }
      } catch (_) {
        scale = null;
      }
    }
    if (!factor.isFinite || factor > 1e9) scale = null;
  }

  Future<void> read() async {
    setState(() {
      busy = true;
      message = null;
    });
    try {
      final raw = await motionFiles.invokeMethod<String>('read_sensor');
      if (!mounted || raw == null) return;
      final series = parseHorizontalWind(raw);
      setState(() {
        wind = series;
        aligned = false;
        index = 0;
      });
    } on FormatException catch (e) {
      if (mounted) setState(() => message = e.message);
    } catch (_) {
      if (mounted) setState(() => message = 'Не удалось прочитать файл ветра.');
    } finally {
      if (mounted) setState(() => busy = false);
    }
  }

  Future<void> export(List<WindObservation> list) async {
    setState(() => busy = true);
    try {
      final csv = StringBuffer(
          'sample,wind_m_s,sd_px,range_px,valid_frames,ref_sd_px,ref_range_px,rmse_px,trajectory_r,point,stable,mm_per_pixel,wind_type,tracking_method\r\n');
      for (final p in list) {
        csv.writeln([
          p.label,
          p.speed,
          p.sd,
          p.range,
          p.frames,
          p.referenceSd ?? '',
          p.referenceRange ?? '',
          p.rmse ?? '',
          p.agreement ?? '',
          demo ? 4 : point + 1,
          stable,
          scale == null ? '' : factor,
          demo ? 'minute_mean' : 'mean_abs_x',
          demo
              ? (latest ? 'v47_contour' : 'v46_seeded_patch')
              : (point == 3 && widget.result!.contourTip ? 'contour' : 'patch')
        ].join(','));
      }
      final saved = await saveMotionFile('csv', utf8.encode('\ufeff$csv'));
      if (mounted) {
        setState(() => message =
            saved == 'saved' ? 'Таблица сохранена' : 'Сохранение отменено');
      }
    } catch (_) {
      if (mounted) setState(() => message = 'Не удалось сохранить CSV.');
    } finally {
      if (mounted) setState(() => busy = false);
    }
  }

  void change(VoidCallback f) => setState(() {
        f();
        index = 0;
        message = null;
      });
  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context), color = theme.colorScheme;
    final r = widget.result;
    final win = demo
        ? WindWindows(latest ? magnoliaSamples47 : magnoliaSamples, 0)
        : wind != null && aligned
            ? windWindows(r!, wind!,
                point: point, stable: stable, seconds: seconds)
            : const WindWindows([], 0);
    final list = win.samples;
    final p = list.isEmpty ? null : list[index];
    final title = spread ? 'Разброс' : 'Размах';
    final refColor = theme.brightness == Brightness.dark
        ? const Color(0xffffbd74)
        : const Color(0xff9a4a0b);
    Widget block(List<Widget> children, {bool active = false}) => Card(
        color: active ? AppTheme.color(context, AppTheme.surface2) : null,
        child: Padding(
            padding: const EdgeInsets.all(14),
            child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: children)));
    Widget controls(List<Widget> items) =>
        Wrap(spacing: 8, runSpacing: 4, children: items);
    Widget chip(String text, bool selected, VoidCallback f) => ChoiceChip(
        label: Text(text),
        selected: selected,
        onSelected: (_) => f(),
        showCheckmark: true,
        selectedColor: color.primary,
        checkmarkColor: color.onPrimary,
        labelStyle:
            TextStyle(color: selected ? color.onPrimary : color.onSurface),
        side: BorderSide(color: selected ? color.primary : color.outline));
    return Scaffold(
        appBar: AppBar(title: const Text('Ветер и отклонение')),
        body: SafeArea(
            child: SingleChildScrollView(
                padding: const EdgeInsets.fromLTRB(14, 8, 14, 30),
                child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      if (demo) ...[
                        Text('Магнолия · Ланкастер',
                            style: theme.textTheme.titleLarge),
                        const SizedBox(height: 4),
                        Text('20 видео по 60 секунд · одно дерево',
                            style: theme.textTheme.bodyMedium),
                        const SizedBox(height: 6),
                        controls([
                          chip('47 · Силуэт', latest,
                              () => setState(() => latest = true)),
                          chip('46 · Участок', !latest,
                              () => setState(() => latest = false)),
                        ]),
                        const SizedBox(height: 12),
                      ] else
                        block([
                          Text(r!.name, style: theme.textTheme.titleMedium),
                          if (r.contourTip && point == 3)
                            const Text(
                                'Верхняя граница кроны может переходить между листьями.'),
                          const SizedBox(height: 6),
                          const Text(
                              'Выберите точку и добавьте ветер за время съёмки. Каждая отметка на графике соответствует одному интервалу.'),
                          const SizedBox(height: 10),
                          controls([
                            for (int j = 0; j < 4; j++)
                              chip('${j + 1} · ${motionLabels[j]}', point == j,
                                  () => change(() => point = j))
                          ]),
                          SwitchListTile(
                              contentPadding: EdgeInsets.zero,
                              title: const Text('Вычесть сдвиг камеры'),
                              value: stable,
                              onChanged: r.reliable > 0
                                  ? (v) => change(() => stable = v)
                                  : null),
                          Text('Интервал', style: theme.textTheme.titleMedium),
                          controls([
                            for (final s in [5, 10, 15, 30])
                              chip('$s с', seconds == s,
                                  () => change(() => seconds = s))
                          ]),
                          const SizedBox(height: 10),
                          OutlinedButton.icon(
                              onPressed: busy ? null : read,
                              icon: const Icon(Icons.upload_file),
                              label: Text(wind == null
                                  ? 'Загрузить CSV ветра'
                                  : 'Заменить CSV ветра')),
                          const SizedBox(height: 8),
                          if (wind != null)
                            MotionCheck(
                                value: aligned,
                                onChanged: (v) =>
                                    change(() => aligned = v ?? false),
                                title: const Text(
                                    'Время отсчитано от начала видео, X направлен вправо'),
                                subtitle: Text(
                                    '${wind!.times.length} замеров · ${_n(wind!.times.first)}–${_n(wind!.times.last)} с')),
                          const Text(
                              'Для графика берётся среднее значение модуля скорости по X.'),
                          const ExpansionTile(
                              tilePadding: EdgeInsets.zero,
                              title: Text('Формат CSV и хранение'),
                              children: [
                                SelectableText(
                                    'time_s,wind_x_m_s,wind_z_m_s\nМинимум 9 строк данных. Время в секундах, скорость в м/с. Файл, загруженный здесь, используется до закрытия графика. Для сохранения с расчётом откройте «Подготовка расчёта β».')
                              ]),
                          if (scale != null)
                            Text(
                                'Масштаб по эталону · ${_n(factor, 3)} мм/пикс.'),
                        ]),
                      if (message != null)
                        Padding(
                            padding: const EdgeInsets.symmetric(vertical: 8),
                            child: Text(message!,
                                style: theme.textTheme.titleSmall)),
                      if (p == null && aligned)
                        block([
                          const Text(
                              'Нет целых интервалов. Проверьте синхронизацию, пропуски и точку. Попробуйте меньший интервал.')
                        ]),
                      if (p != null) ...[
                        block([
                          controls([
                            chip('Разброс', spread,
                                () => setState(() => spread = true)),
                            chip('Размах', !spread,
                                () => setState(() => spread = false))
                          ]),
                          const SizedBox(height: 10),
                          Text('$title по X, $unit',
                              style: theme.textTheme.titleMedium),
                          const SizedBox(height: 8),
                          LayoutBuilder(builder: (ctx, b) {
                            final painter = _ResponsePlot(
                                list,
                                spread,
                                index,
                                factor,
                                color.primary,
                                refColor,
                                color.onSurface,
                                color.outline);
                            final size = Size(b.maxWidth, 220);
                            return Semantics(
                                label:
                                    'Выберите измерение на графике или стрелками ниже',
                                child: GestureDetector(
                                    key: const ValueKey('wind-plot'),
                                    behavior: HitTestBehavior.opaque,
                                    onTapUp: (event) => setState(() => index =
                                        painter.closest(
                                            size, event.localPosition)),
                                    child: CustomPaint(
                                        size: size, painter: painter)));
                          }),
                          Text(
                              demo
                                  ? 'Средний ветер за минуту, м/с'
                                  : 'Средняя скорость |X|, м/с',
                              textAlign: TextAlign.right,
                              style: theme.textTheme.bodySmall),
                          const SizedBox(height: 10),
                          if (demo)
                            Wrap(spacing: 14, children: [
                              Text('● ArborScan',
                                  style: TextStyle(
                                      color: color.primary,
                                      fontWeight: FontWeight.bold)),
                              Text('◇ Исследователи',
                                  style: TextStyle(
                                      color: refColor,
                                      fontWeight: FontWeight.bold))
                            ]),
                          const SizedBox(height: 10),
                          DecoratedBox(
                              decoration: BoxDecoration(
                                  borderRadius: BorderRadius.circular(12),
                                  color: AppTheme.color(
                                      context, AppTheme.surface2),
                                  border:
                                      Border.all(color: color.outlineVariant)),
                              child: Padding(
                                  padding:
                                      const EdgeInsets.fromLTRB(8, 4, 8, 12),
                                  child: Column(children: [
                                    Row(children: [
                                      IconButton(
                                          tooltip: 'Предыдущее измерение',
                                          onPressed: index > 0
                                              ? () => setState(() => index--)
                                              : null,
                                          icon: const Icon(Icons.chevron_left)),
                                      Expanded(
                                          child: Text(
                                              '${index + 1} из ${list.length} · ${_n(p.speed, 3)} м/с',
                                              textAlign: TextAlign.center,
                                              style:
                                                  theme.textTheme.titleSmall)),
                                      IconButton(
                                          tooltip: 'Следующее измерение',
                                          onPressed: index + 1 < list.length
                                              ? () => setState(() => index++)
                                              : null,
                                          icon: const Icon(Icons.chevron_right))
                                    ]),
                                    Text(p.label, textAlign: TextAlign.center),
                                    const SizedBox(height: 6),
                                    Text(
                                        '${_n(p.value(spread) * factor)} $unit',
                                        style: theme.textTheme.titleLarge),
                                    if (demo) ...[
                                      Text(
                                          'У авторов  ${_n(p.reference(spread)!)} $unit',
                                          style: TextStyle(color: refColor)),
                                      Text(
                                          'RMS  ${_n(p.rmse!)} пикс.  ·  r траекторий  ${_r(p.agreement)}',
                                          textAlign: TextAlign.center)
                                    ],
                                    Text(
                                        'Кадры  ${p.frames}${p.total == null ? "" : " из ${p.total}"}',
                                        style: theme.textTheme.bodySmall),
                                  ]))),
                          const SizedBox(height: 12),
                          Text(
                              'Связь с ветром · r = ${_r(windCorrelation(list, spread))}',
                              style: theme.textTheme.titleSmall),
                          if (demo)
                            Text(
                                'По данным авторов · r = ${_r(windCorrelation(list, spread, reference: true))}'),
                          if (!demo && windCorrelation(list, spread) == null)
                            const Text(
                                'Для r нужны хотя бы три интервала с меняющимися скоростью и движением.'),
                          const SizedBox(height: 6),
                          Text(spread
                              ? 'Разброс — стандартное отклонение положения точки от её среднего за интервал.'
                              : 'Размах — расстояние между крайними положениями точки за интервал.'),
                          if (win.skipped > 0)
                            Text(
                                'Пропущено интервалов из-за разрывов или правок · ${win.skipped}'),
                        ]),
                        OutlinedButton.icon(
                            onPressed: busy ? null : () => export(list),
                            icon: const Icon(Icons.download_outlined),
                            label: const Text('Сохранить таблицу CSV')),
                        const SizedBox(height: 12),
                      ],
                      block([
                        Text('Как читать график',
                            style: theme.textTheme.titleMedium),
                        const SizedBox(height: 6),
                        Text(demo
                            ? 'Нажмите на точку или ромб. Каждая пара показывает движение верхушки за одну минуту. Переключайте версии, чтобы сравнить одну запись. Для каждой версии расчёт на S24 Ultra учитывает кадры, где она дала результат. При пропусках наборы кадров различаются. RMS показывает среднеквадратичное расхождение относительно средних положений. В карточке r сравнивает траектории за минуту. Под ней r показывает связь выбранной меры движения с ветром по всем записям.'
                            : 'Каждая точка показывает движение за указанный интервал. Интервалы с пропусками, правками и разрывами ветра больше секунды исключены. Неполный остаток видео пропускается.'),
                        const SizedBox(height: 8),
                        const Text(
                            'Чем ближе r к +1, тем сильнее прямая линейная связь. Это не оценка точности β или риска падения.'),
                        if (demo) ...[
                          const SizedBox(height: 8),
                          Text(
                              'В ${list.where((v) => v.sd < v.referenceSd!).length} из ${list.length} записей разброс в ArborScan меньше, чем у авторов. Авторы измеряли верх силуэта. Версия 47 ищет его автоматически. В версии 46 начальная метка задана отдельно, затем отслеживается участок кроны.'),
                          const SizedBox(height: 8),
                          const Text(
                              'В архиве одно среднее значение ветра за минуту. Для проверки порывов нужен частый ряд замеров.'),
                          const SizedBox(height: 8),
                          const SelectableText(
                              'J. L. Cardona и J. O. Dabiri, 2022 · CC BY 4.0\nhttps://purl.stanford.edu/mg505cc6103\nСтатистика пересчитана для кадров ArborScan.')
                        ],
                      ], active: true),
                    ]))));
  }
}

class _ResponsePlot extends CustomPainter {
  _ResponsePlot(this.list, this.spread, this.selected, this.factor, this.app,
      this.ref, this.ink, this.border);
  final List<WindObservation> list;
  final bool spread;
  final int selected;
  final double factor;
  final Color app, ref, ink, border;
  double _upper(double value) {
    final step =
        math.pow(10, (math.log(value / 4) / math.ln10).floor()).toDouble();
    final tick = step * (value / (4 * step) < 2 ? .2 : .5);
    return 4 * tick * (value / (4 * tick)).ceil();
  }

  late final double maxY = _upper(math.max(
      .000001,
      list
              .map((p) => math.max(p.value(spread), p.reference(spread) ?? 0))
              .reduce(math.max) *
          factor *
          1.05));
  late final double minX =
      math.max(0, list.map((p) => p.speed).reduce(math.min).floorToDouble());
  late final double maxX = math.max(
      minX + 1, list.map((p) => p.speed).reduce(math.max).ceilToDouble());
  Offset coordinate(Size s, int i, bool source) {
    final p = list[i];
    return Offset(
        49 + (p.speed - minX) / (maxX - minX) * (s.width - 68),
        12 +
            (1 -
                    (source ? p.reference(spread)! : p.value(spread)) *
                        factor /
                        maxY) *
                (s.height - 40));
  }

  int closest(Size s, Offset tap) {
    int best = 0;
    double distance = double.infinity;
    for (int i = 0; i < list.length; i++) {
      for (final source in [false, if (list[i].referenceSd != null) true]) {
        final d = (coordinate(s, i, source) - tap).distance;
        if (d < distance) {
          distance = d;
          best = i;
        }
      }
    }
    return best;
  }

  @override
  void paint(Canvas c, Size s) {
    final grid = Paint()..color = border.withValues(alpha: .38);
    void label(String t, Offset pos, bool vertical) {
      final a = TextPainter(
          text: TextSpan(
              text: t,
              style: TextStyle(fontFamily: 'Atlas', fontSize: 11, color: ink)),
          textDirection: TextDirection.ltr)
        ..layout();
      a.paint(
          c,
          Offset(
              (pos.dx - (vertical ? a.width : a.width / 2))
                  .clamp(0, math.max(0.0, s.width - a.width)),
              pos.dy - a.height / 2));
      a.dispose();
    }

    for (int j = 0; j <= 4; j++) {
      final y = 12 + (s.height - 40) * (1 - j / 4);
      c.drawLine(Offset(43, y), Offset(s.width - 12, y), grid);
      label(
          _n(
              maxY * j / 4,
              maxY < 1
                  ? 3
                  : maxY < 10
                      ? 2
                      : 1),
          Offset(39, y),
          true);
      if (s.width >= 280 || j.isEven) {
        label(_n(minX + (maxX - minX) * j / 4, 2),
            Offset(49 + (s.width - 68) * j / 4, s.height - 10), false);
      }
    }
    final x = coordinate(s, selected, false).dx;
    c.drawLine(Offset(x, 10), Offset(x, s.height - 28),
        Paint()..color = ink.withValues(alpha: .55));
    for (final i in [
      ...List.generate(list.length, (i) => i).where((i) => i != selected),
      selected
    ]) {
      final a = coordinate(s, i, false);
      if (list[i].referenceSd != null) {
        final b = coordinate(s, i, true);
        c.drawLine(
            a,
            b,
            Paint()
              ..color = ref.withValues(alpha: .5)
              ..strokeWidth = 1.5);
        c.drawPath(
            Path()
              ..moveTo(b.dx, b.dy - 6)
              ..relativeLineTo(6, 6)
              ..relativeLineTo(-6, 6)
              ..relativeLineTo(-6, -6)
              ..close(),
            Paint()
              ..color = ref
              ..style = PaintingStyle.stroke
              ..strokeWidth = i == selected ? 2.8 : 1.6);
      }
      c.drawCircle(a, i == selected ? 5 : 3.5, Paint()..color = app);
      if (i == selected) {
        c.drawCircle(
            a,
            9,
            Paint()
              ..color = app
              ..style = PaintingStyle.stroke
              ..strokeWidth = 1.6);
      }
    }
  }

  @override
  bool shouldRepaint(_ResponsePlot old) => true;
}
