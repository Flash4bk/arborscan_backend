import 'dart:async';
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'motion_check.dart';
import 'wind_response_page.dart';

import 'package:flutter/services.dart';

import 'app_theme.dart';
import 'tree_motion.dart';
import 'motion_charts.dart';

const _mint = Color(0xff84f5bb);
const _gold = Color(0xffffcc66);

class TreeMotionTab extends StatefulWidget {
  const TreeMotionTab({super.key, required this.active});
  final bool active;
  @override
  State<TreeMotionTab> createState() => _TreeMotionTabState();
}

class _TreeMotionTabState extends State<TreeMotionTab>
    with WidgetsBindingObserver {
  final _service = MotionService();
  final _view = TransformationController();
  MotionClip? _clip;
  String? _busy, _error;
  int _progress = 0;
  bool _compare = false;
  bool _mask = true;
  bool _trail = true;
  bool _supports = false;
  bool _edit = false;
  bool _dirty = false;
  Timer? _timer;
  bool get _playing => _timer != null;
  bool _visible = true;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    MotionService.channel.setMethodCallHandler((call) async {
      if (mounted && _busy != null && call.method == 'progress') {
        setState(() => _progress = call.arguments as int);
      }
    });
  }

  @override
  void didUpdateWidget(TreeMotionTab oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!widget.active) _stop();
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    _visible = TickerMode.valuesOf(context).enabled;
    if (!_visible) _stop();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state != AppLifecycleState.resumed && _playing) setState(_stop);
  }

  @override
  void dispose() {
    _stop();
    WidgetsBinding.instance.removeObserver(this);
    MotionService.channel.setMethodCallHandler(null);
    if (_busy != null) unawaited(_service.cancel().catchError((_) {}));
    if (_clip != null) unawaited(_service.clear().catchError((_) {}));
    _view.dispose();
    super.dispose();
  }

  void _stop() {
    _timer?.cancel();
    _timer = null;
  }

  void _seek(int index) => setState(() {
        _stop();
        _clip!.frame = index;
      });

  void _play(MotionClip c) {
    if (_playing) {
      setState(_stop);
      return;
    }
    if (c.frame == c.times.length - 1) c.frame = 0;
    final start = c.times[c.frame];
    final clock = Stopwatch()..start();
    void schedule() {
      final next = c.frame + 1;
      if (next >= c.times.length) {
        _stop();
        return;
      }
      _timer = Timer(
          Duration(
              microseconds: math.max(
                  0, c.times[next] - start - clock.elapsedMicroseconds)), () {
        if (!mounted || !_visible || !widget.active) {
          _stop();
          return;
        }
        setState(() {
          c.frame = next;
          schedule();
        });
      });
    }

    setState(() {
      _edit = false;
      schedule();
    });
  }

  Future<void> _run(String title, Future<void> Function() task) async {
    if (_busy != null) return;
    setState(() {
      _stop();
      _busy = title;
      _progress = 0;
      _error = null;
    });
    try {
      await task();
    } on PlatformException catch (e) {
      _error = e.message ?? 'Не удалось обработать запись.';
    } on MissingPluginException {
      _error = 'Видеоанализ доступен в версии для Android.';
    } catch (_) {
      _error = 'Не удалось обработать кадры. Откройте видео заново.';
    } finally {
      if (mounted) setState(() => _busy = null);
    }
  }

  Future<void> _choose() => _run('Подготовка кадров', () async {
        final raw = await _service.choose();
        if (raw == null || !mounted) return;
        _clip = MotionClip(raw);
        _reset();
      });

  void _reset() {
    _view.value = Matrix4.identity();
    _mask = true;
    _trail = true;
    _supports = false;
    _edit = _clip?.tree == -1;
    _dirty = false;
    _error = null;
  }

  Future<void> _track(MotionClip c) => _run('Отслеживание точек', () async {
        final data =
            await _service.track(c, compare: _compare && c.anchors.length == 1);
        if (data == null || !mounted) return;
        c.accept(data);
        _dirty = false;
        _edit = false;
        _view.value = Matrix4.identity();
      });

  Future<void> _discard(int? newTree) async {
    final c = _clip!;
    setState(_stop);
    if (c.edited || c.tracks != null) {
      final ok = await showDialog<bool>(
          context: context,
          builder: (ctx) => AlertDialog(
                title: Text(
                    newTree == null ? 'Закрыть видео?' : 'Сменить дерево?'),
                content: const Text(
                    'Несохранённые правки и траектории этой сессии будут потеряны. Сохранённые анализы и видео останутся.'),
                actions: [
                  TextButton(
                      onPressed: () => Navigator.pop(ctx, false),
                      child: const Text('Отмена')),
                  FilledButton(
                      onPressed: () => Navigator.pop(ctx, true),
                      child: const Text('Продолжить')),
                ],
              ));
      if (!mounted || ok != true) return;
    }
    if (newTree == null) {
      await _run('Закрытие видео', () async {
        await _service.clear();
        _clip = null;
      });
    } else {
      setState(() {
        c.select(newTree);
        _reset();
      });
    }
  }

  String _time(int us) {
    final cs = (us / 10000).round();
    return '${cs ~/ 6000}:${(cs ~/ 100 % 60).toString().padLeft(2, "0")}.${(cs % 100).toString().padLeft(2, "0")}';
  }

  @override
  Widget build(BuildContext context) {
    final c = _clip;
    final theme = Theme.of(context);
    return SingleChildScrollView(
        key: ValueKey(_busy ?? c?.folder ?? 'motion-entry'),
        padding: const EdgeInsets.fromLTRB(16, 12, 16, 32),
        child:
            Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
          if (_error != null)
            Padding(
                padding: const EdgeInsets.only(bottom: 12),
                child: Text(_error!,
                    style: TextStyle(color: theme.colorScheme.error))),
          if (_busy != null) ...[
            const SizedBox(height: 36),
            Text(_busy!, style: theme.textTheme.titleLarge),
            const SizedBox(height: 16),
            LinearProgressIndicator(
                value: _progress <= 0 ? null : _progress / 100),
            const SizedBox(height: 12),
            if (_progress > 0) Text('$_progress %'),
            if (_busy != 'Закрытие видео')
              TextButton(
                  onPressed: () async {
                    try {
                      await _service.cancel();
                    } on PlatformException {
                      return;
                    }
                  },
                  child: const Text('Отменить')),
          ] else if (c == null) ...[
            const SizedBox(height: 8),
            DecoratedBox(
                decoration: BoxDecoration(
                    color: AppTheme.color(context, AppTheme.surface2),
                    border: Border.all(color: theme.colorScheme.outline),
                    borderRadius: BorderRadius.circular(19)),
                child: Padding(
                    padding: const EdgeInsets.all(20),
                    child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          const Icon(Icons.video_camera_back_outlined,
                              size: 36),
                          const SizedBox(height: 16),
                          Text('Движение ствола и кроны',
                              style: theme.textTheme.titleLarge),
                          const SizedBox(height: 10),
                          const Text(
                              'Выберите запись до 3 минут. ArborScan попробует найти дерево и устойчивые развилки. Если дерево не найдено, укажите четыре точки вручную.'),
                          const SizedBox(height: 20),
                          SizedBox(
                              width: double.infinity,
                              child: FilledButton.icon(
                                  onPressed: _choose,
                                  icon:
                                      const Icon(Icons.video_library_outlined),
                                  label: const Text('Выбрать видео'))),
                        ]))),
            const SizedBox(height: 12),
            Card(
                clipBehavior: Clip.antiAlias,
                child: ListTile(
                  contentPadding:
                      const EdgeInsets.symmetric(horizontal: 14, vertical: 6),
                  leading: Icon(Icons.scatter_plot_outlined,
                      color: theme.colorScheme.primary),
                  title: const Text('Ветер и отклонение',
                      style: TextStyle(fontWeight: FontWeight.w700)),
                  subtitle:
                      const Text('Магнолия · 20 записей с измерениями ветра'),
                  trailing: const Icon(Icons.chevron_right),
                  onTap: () => Navigator.of(context).push(MaterialPageRoute(
                      builder: (_) => const WindResponsePage())),
                )),
            OutlinedButton.icon(
                onPressed: () => Navigator.push(context,
                    MaterialPageRoute(builder: (_) => const MotionHistory())),
                icon: const Icon(Icons.history),
                label: const Text('Сохранённые видеоанализы')),
            MotionCheck(
                value: _compare,
                onChanged: (v) => setState(() => _compare = v ?? false),
                title: const Text('Сравнить с версией 39'),
                subtitle: const Text(
                    'Запустить оба алгоритма до ручных правок. Потребуется больше времени.')),
            const SizedBox(height: 8),
            Card(
                clipBehavior: Clip.antiAlias,
                child: ExpansionTile(
                    leading: const Icon(Icons.help_outline),
                    title: Text('Как снять дерево',
                        style: theme.textTheme.titleMedium),
                    expandedCrossAxisAlignment: CrossAxisAlignment.start,
                    childrenPadding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
                    children: const [
                      Text(
                          'Для своего графика откройте «Графики и сохранение» → «Ветер и отклонение» и загрузите CSV с измерениями ветра за время записи.'),
                      SizedBox(height: 10),
                      Text(
                          'Закрепите камеру. Оставьте в кадре весь ствол и крону одного дерева. Снимайте без приближения и поворотов. Рекомендуется MP4 (H.264).'),
                      SizedBox(height: 16),
                      Text(
                          'Обработка идёт на устройстве. Видео не отправляется на сервер. Чтобы оставить графики и точки на телефоне, откройте «Графики и сохранение» после расчёта.'),
                      SizedBox(height: 12),
                      Text(
                          'Для подбора β нужны масштаб, параметры дерева и ветер. По одной записи риск падения определить нельзя.'),
                    ])),
          ] else
            ..._editor(c, theme),
        ]));
  }

  List<Widget> _editor(MotionClip c, ThemeData theme) {
    final last = c.times.length - 1;
    final i = c.frame;
    final tracked = c.tracks != null;
    final gap = tracked && !_dirty && c.nextGap != null;
    final missing = List.generate(4, (id) => id)
        .where((id) => c.at(i, id) == null)
        .toList();
    final ready = c.ready;
    return [
      Row(children: [
        Expanded(
            child: Text('${_time(c.times[i])}  /  ${_time(c.times.last)}',
                style: theme.textTheme.titleMedium)),
        IconButton(
            tooltip: 'Закрыть видео',
            onPressed: () => _discard(null),
            icon: const Icon(Icons.close)),
      ]),
      Center(
          child: ConstrainedBox(
        constraints:
            BoxConstraints(maxHeight: MediaQuery.sizeOf(context).height * .43),
        child: AspectRatio(
            aspectRatio: c.width / c.height,
            child: ClipRRect(
              borderRadius: BorderRadius.circular(14),
              child: InteractiveViewer(
                transformationController: _view,
                maxScale: 5,
                child: LayoutBuilder(
                    builder: (context, b) => GestureDetector(
                          key: const ValueKey('motion-canvas'),
                          behavior: HitTestBehavior.opaque,
                          onTapUp: !_edit || _playing
                              ? null
                              : (d) {
                                  final p = d.localPosition;
                                  setState(() {
                                    c.place(Offset(
                                        (p.dx / b.maxWidth).clamp(0, 1),
                                        (p.dy / b.maxHeight).clamp(0, 1)));
                                    _dirty = tracked;
                                  });
                                },
                          child: Stack(fit: StackFit.expand, children: [
                            ColoredBox(
                                color: Colors.black,
                                child: Image.file(File('${c.folder}/$i.jpg'),
                                    fit: BoxFit.fill,
                                    errorBuilder: (_, __, ___) => const Center(
                                        child: Text('Откройте видео заново',
                                            style: TextStyle(
                                                color: Colors.white))))),
                            if (_mask && i == 0 && c.tree >= 0)
                              Image.memory(c.trees[c.tree].mask,
                                  fit: BoxFit.fill,
                                  filterQuality: FilterQuality.low),
                            CustomPaint(
                                painter: _Points(
                                    c,
                                    _trail && !_dirty,
                                    _edit ? c.selected : null,
                                    _supports && !_dirty)),
                          ]),
                        )),
              ),
            )),
      )),
      Row(children: [
        IconButton(
            tooltip: 'Предыдущий кадр',
            onPressed: i > 0 ? () => _seek(i - 1) : null,
            icon: const Icon(Icons.skip_previous_rounded)),
        IconButton.filled(
            tooltip: _playing ? 'Пауза' : 'Воспроизвести',
            onPressed: () => _play(c),
            icon: Icon(
                _playing ? Icons.pause_rounded : Icons.play_arrow_rounded)),
        Expanded(
            child: Slider(
                value: i.toDouble(),
                max: last.toDouble(),
                onChanged: (v) => _seek(v.round()))),
        IconButton(
            tooltip: 'Следующий кадр',
            onPressed: i < last ? () => _seek(i + 1) : null,
            icon: const Icon(Icons.skip_next_rounded)),
      ]),
      if (tracked && !_dirty)
        FilledButton.icon(
            icon: const Icon(Icons.show_chart),
            label: const Text('Графики и сохранение'),
            onPressed: () {
              setState(_stop);
              final result = c.result('Дерево · ${_time(c.times.last)}');
              Navigator.push(
                  context,
                  MaterialPageRoute(
                      builder: (_) => MotionCharts(result,
                          firstFrame: File('${c.folder}/0.jpg'))));
            }),
      if (tracked && !_dirty && c.axis != null)
        Align(
            alignment: Alignment.centerLeft,
            child: FilterChip(
                selected: _supports,
                onSelected: (value) => setState(() => _supports = value),
                label: const Text('Показать опоры ствола и кроны'))),
      if (tracked && !_dirty && c.axis != null && _supports)
        const Text(
            'Жёлтые штрихи — срезы ствола, голубые точки — участки кроны. Опоры выбираются по первому кадру. Поздние правки меняют только четыре основные метки.'),
      if (tracked && !_dirty && c.axis == null)
        const Text(
            'Для оценки изгиба нужны два различимых края ствола. Проверьте точки 1 и 2 на первом кадре.'),
      if (i == 0 && c.trees.isEmpty && !ready)
        Text(c.modelError
            ? 'Модель недоступна. Расставьте точки вручную.'
            : 'Дерево не выделено. Укажите точки на первом кадре. Для сравнения с магнолией поставьте точку 4 на самую верхушку.'),
      if (c.skyCandidate && !_playing)
        Card(
          child: Padding(
            padding: const EdgeInsets.all(12),
            child:
                Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text(
                  c.useContour
                      ? 'Верхушка по силуэту'
                      : 'Верхушка по ручной метке',
                  style: theme.textTheme.titleMedium),
              const SizedBox(height: 4),
              Text(c.useContour
                  ? 'Проверьте ствол и крону на фоне неба. Точка 4 следует за самым высоким видимым листом. Чтобы следить за одной ветвью, поставьте точку 4 на её развилку вручную.'
                  : 'Для всей записи включено отслеживание участка ветви. Чтобы вернуться к силуэту, отмените правки точки 4.'),
            ]),
          ),
        ),
      if (i == 0 && c.trees.isNotEmpty)
        Wrap(
            crossAxisAlignment: WrapCrossAlignment.center,
            spacing: 8,
            children: [
              if (c.trees.length > 1)
                DropdownButton<int>(
                    value: c.tree,
                    items: List.generate(
                        c.trees.length,
                        (j) => DropdownMenuItem(
                            value: j,
                            child:
                                Text('Дерево ${j + 1} из ${c.trees.length}'))),
                    onChanged: (j) {
                      if (j != null && j != c.tree) _discard(j);
                    }),
              FilterChip(
                  label: const Text('Маска'),
                  selected: _mask,
                  onSelected: (v) => setState(() => _mask = v)),
            ]),
      if (!tracked && i > 0)
        TextButton(
            onPressed: () => _seek(0), child: const Text('К первому кадру')),
      if (gap)
        OutlinedButton.icon(
            icon: const Icon(Icons.location_searching),
            onPressed: () => setState(() {
                  _stop();
                  c.showGap();
                  _edit = true;
                }),
            label: const Text('Найти потерянную точку')),
      if (tracked && !_dirty && !_playing && c.tipJumpCount > 0) ...[
        OutlinedButton.icon(
          onPressed: () => _seek(c.nextTipJump!),
          icon: const Icon(Icons.skip_next_outlined),
          label: Text('К скачку верхушки · всего ${c.tipJumpCount}'),
        ),
        const Text(
            'Сдвиг по горизонтали от 4 % ширины кадра за шаг. Проверьте соседние кадры. Это может быть порыв ветра или смена верхнего листа.'),
      ],
      if (tracked && !_dirty && !gap)
        const Text(
            'Все четыре точки прослежены. Проверьте их положение на видео.'),
      if (_dirty)
        const Text(
            'Правки внесены. Пересчитайте траектории, чтобы обновить остальные кадры.'),
      if (!_playing && (i == 0 || tracked)) ...[
        const SizedBox(height: 8),
        Wrap(spacing: 8, runSpacing: 4, children: [
          for (int id = 0; id < 4; id++)
            ChoiceChip(
              selectedColor: theme.colorScheme.primary,
              showCheckmark: false,
              side: BorderSide(
                  color: c.selected == id && _edit
                      ? theme.colorScheme.primary
                      : theme.colorScheme.outline),
              labelStyle: TextStyle(
                  color: c.selected == id && _edit
                      ? theme.colorScheme.onPrimary
                      : theme.colorScheme.onSurface,
                  fontWeight: FontWeight.w600),
              label: Text('${id + 1} · ${motionLabels[id]}'),
              avatar: Icon(
                  c.manual(id)
                      ? Icons.edit
                      : missing.contains(id)
                          ? Icons.add_location_alt_outlined
                          : Icons.check,
                  color: c.selected == id && _edit
                      ? theme.colorScheme.onPrimary
                      : theme.colorScheme.onSurface,
                  size: 16),
              selected: c.selected == id && _edit,
              onSelected: (_) => setState(() {
                c.selected = id;
                _edit = true;
              }),
            ),
        ]),
        if (_edit)
          Padding(
              padding: const EdgeInsets.only(top: 8),
              child: DecoratedBox(
                  decoration: BoxDecoration(
                      border: Border.all(color: theme.colorScheme.primary),
                      borderRadius: BorderRadius.circular(12),
                      color: AppTheme.color(context, AppTheme.surface2)),
                  child: Padding(
                      padding: const EdgeInsets.all(12),
                      child: Text(
                          'Точка ${c.selected + 1} · ${motionLabels[c.selected]}. Нажмите на нужное место кадра. Для приближения разведите два пальца.')))),
        Wrap(
            spacing: 8,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              TextButton.icon(
                  icon: Icon(_edit ? Icons.done : Icons.edit_outlined),
                  onPressed: () => setState(() => _edit = !_edit),
                  label: Text(_edit ? 'Готово' : 'Править точки')),
              if (c.canUndo)
                IconButton(
                    tooltip: 'Отменить правку',
                    onPressed: () => setState(() {
                          c.undo();
                          _dirty = tracked;
                          _edit = true;
                        }),
                    icon: const Icon(Icons.undo)),
              if (tracked)
                FilterChip(
                    label: const Text('След'),
                    selected: _trail,
                    onSelected: (v) => setState(() => _trail = v)),
            ]),
        if (!tracked || _dirty)
          FilledButton.icon(
              onPressed: ready ? () => _track(c) : null,
              icon: const Icon(Icons.timeline),
              label:
                  Text(tracked ? 'Пересчитать траектории' : 'Отследить точки')),
      ],
      if (tracked && !_dirty)
        Text(
            'Автовосстановлений — ${c.recoveries.reduce((a, b) => a + b)}. Проверьте, остались ли точки на тех же ветвях.'),
      const SizedBox(height: 12),
      Text(
          'Кадр ${i + 1} из ${last + 1} · до 8 кадров/с · ${c.width} × ${c.height}',
          style: theme.textTheme.bodySmall),
      const SizedBox(height: 8),
      const Text(
          'Проверяйте точки на стволе и ветвях. Если дерево распознано, маска видна на первом кадре. След показывает движение в кадре за последние 2 секунды, включая дрожание камеры.'),
    ];
  }
}

class _Points extends CustomPainter {
  _Points(this.c, this.trail, this.active, this.supports);
  final bool supports;
  final int? active;
  final MotionClip c;
  final bool trail;
  @override
  void paint(Canvas canvas, Size size) {
    Offset xy(Offset p) => Offset(p.dx * size.width, p.dy * size.height);
    if (supports && c.axis != null) {
      final row = c.axis!.rows[c.frame];
      final shadow = Paint()
        ..color = Colors.black
        ..strokeWidth = 4;
      for (int i = 0; i < row.length; i++) {
        final p = row[i];
        if (p == null) continue;
        final center = xy(Offset(p.x / (c.width - 1), p.y / (c.height - 1)));
        if (i < 9) {
          const d = Offset(4, 0);
          canvas.drawLine(center - d, center + d, shadow);
          canvas.drawLine(
              center - d,
              center + d,
              Paint()
                ..strokeWidth = 2
                ..color = _gold);
        } else {
          canvas.drawCircle(center, 3.8, shadow);
          canvas.drawCircle(
              center, 2.5, Paint()..color = Colors.lightBlueAccent);
        }
      }
    }
    for (int id = 0; id < 4; id++) {
      final point = c.at(c.frame, id);
      if (point == null) continue;
      final color = id < 2 ? _gold : _mint;
      if (trail && c.tracks != null) {
        final path = Path()..moveTo(xy(point).dx, xy(point).dy);
        for (int j = c.frame - 1;
            j >= 0 && c.times[c.frame] - c.times[j] <= 2000000;
            j--) {
          final p = c.at(j, id);
          if (p == null) break;
          path.lineTo(xy(p).dx, xy(p).dy);
        }
        canvas.drawPath(
            path,
            Paint()
              ..style = PaintingStyle.stroke
              ..strokeWidth = 4
              ..color = Colors.black54);
        canvas.drawPath(
            path,
            Paint()
              ..style = PaintingStyle.stroke
              ..strokeWidth = 2
              ..color = color);
      }
      final p = xy(point);
      final pen = Paint()..style = PaintingStyle.stroke;
      if (active == id) {
        canvas.drawCircle(
            p,
            13,
            pen
              ..color = Colors.black
              ..strokeWidth = 5);
        canvas.drawCircle(
            p,
            13,
            pen
              ..color = Colors.white
              ..strokeWidth = 2.5);
      }
      canvas.drawCircle(
          p,
          6,
          pen
            ..color = Colors.black87
            ..strokeWidth = 4);
      canvas.drawCircle(
          p,
          6,
          pen
            ..color = color
            ..strokeWidth = 2);
      final badge =
          p + Offset(p.dx > size.width - 30 ? -15 : 15, p.dy < 23 ? 13 : -13);
      canvas.drawCircle(badge, 9, Paint()..color = color);
      final text = TextPainter(
          text: TextSpan(
              text: '${id + 1}',
              style: const TextStyle(
                  color: Colors.black,
                  fontFamily: 'Atlas',
                  fontWeight: FontWeight.w700,
                  fontSize: 12)),
          textDirection: TextDirection.ltr)
        ..layout();
      text.paint(canvas, badge - Offset(text.width / 2, text.height / 2));
      text.dispose();
    }
  }

  @override
  bool shouldRepaint(_Points old) => true;
}
