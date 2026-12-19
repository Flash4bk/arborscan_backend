import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'motion_check.dart';
import 'wind_response_page.dart';

import 'beta_motion.dart';
import 'motion_export.dart';
import 'motion_result.dart';
import 'motion_sensor.dart';
import 'tree_motion.dart';
import 'standing_beta_page.dart';

class BetaMotionPage extends StatefulWidget {
  const BetaMotionPage(this.result,
      {super.key, this.firstFrame, this.openFit = false});
  final bool openFit;
  final MotionResult result;
  final File? firstFrame;

  @override
  State<BetaMotionPage> createState() => _BetaMotionPageState();
}

class _BetaMotionPageState extends State<BetaMotionPage> {
  late final r = widget.result;
  final fields = <String, String>{};
  final sections = <Map<String, String>>[];
  final densityController = TextEditingController();
  Offset? first, second;
  bool plane = false, busy = false, vertical = false, windAligned = false;
  CameraReference? camera;
  String? species, windCsv, message;
  String? massMessage;
  MetricMotion? metric;
  StemEstimate? stem;
  Map<String, Object?>? bundle;
  int frame = 0;

  @override
  void initState() {
    super.initState();
    fields['tip'] = '0';
    final stored = r.betaSetup;
    if (stored != null) {
      try {
        fields.addAll(Map<String, String>.from(stored['fields'] as Map));
        sections.addAll((stored['sections'] as List)
            .map((s) => Map<String, String>.from(s)));
        Offset? point(Object? v) => v == null
            ? null
            : Offset((v as List)[0].toDouble(), v[1].toDouble());
        first = point(stored['first']);
        second = point(stored['second']);
        plane = stored['plane'] == true;
        camera = CameraReference.values
            .where((v) => v.name == stored['camera'])
            .firstOrNull;
        species = stored['species'] as String?;
        if (!freshWoodDensity.containsKey(species)) species = null;
        windCsv = stored['wind_csv'] as String?;
        windAligned = stored['wind_aligned'] == true;
        _prepare();
      } catch (_) {
        message = 'Проверьте сохранённые параметры и повторите расчёт.';
      }
    }
    densityController.text = fields['density'] ?? '';
  }

  @override
  void dispose() {
    densityController.dispose();
    super.dispose();
  }

  void _edit(VoidCallback change) {
    setState(() {
      change();
      metric = null;
      stem = null;
      bundle = null;
      message = null;
      massMessage = null;
      frame = 0;
    });
  }

  Map<String, dynamic> get setup => {
        'fields': Map<String, String>.from(fields),
        'sections': sections.map((s) => Map<String, String>.from(s)).toList(),
        'first': first == null ? null : [first!.dx, first!.dy],
        'second': second == null ? null : [second!.dx, second!.dy],
        'plane': plane,
        'camera': camera?.name,
        'species': species,
        'wind_csv': windCsv,
        'wind_aligned': windAligned,
      };

  double? _number(String key, String label,
      {bool required = false, bool allowZero = false, bool signed = false}) {
    final raw = (fields[key] ?? '').trim();
    if (raw.isEmpty && !required) return null;
    final value = double.tryParse(raw.replaceAll(',', '.'));
    if (value == null ||
        !value.isFinite ||
        (!signed && (allowZero ? value < 0 : value <= 0))) {
      throw FormatException('Проверьте поле «$label».');
    }
    return value;
  }

  String? _source(String key, String label, bool required) {
    final v = (fields[key] ?? '').trim();
    if (v.isEmpty && required) throw FormatException('Укажите $label.');
    return v.isEmpty ? null : v;
  }

  VideoScale _scale() {
    if (!plane) throw const FormatException('Подтвердите условия калибровки.');
    final length = _number('length', 'Длина эталона', required: true)!;
    if (first != null && second != null) {
      return VideoScale.fromPoints(r, length, first!, second!);
    }
    if (first != null) {
      throw const FormatException('Отметьте второй конец эталона.');
    }
    final px = _number('pixels', 'Длина в пикселях', required: true)!;
    if (px >
        Offset((r.width - 1).toDouble(), (r.height - 1).toDouble()).distance) {
      throw const FormatException(
          'Длина эталона превышает диагональ обработанного кадра.');
    }
    return VideoScale(length, px);
  }

  StemEstimate? _stem() {
    final used = ['height', 'base', 'density']
            .any((k) => (fields[k] ?? '').trim().isNotEmpty) ||
        sections.isNotEmpty ||
        (fields['tip'] ?? '0') != '0';
    if (!used) return null;
    final height = _number('height', 'Высота ствола', required: true)!;
    final base = _number('base', 'Диаметр основания', required: true)! / 100;
    final tip =
        _number('tip', 'Диаметр вершины', required: true, allowZero: true)! /
            100;
    final density =
        _number('density', 'Плотность свежей древесины', required: true)!;
    final stations = [StemStation(0, base)];
    for (final section in sections) {
      final h = double.tryParse((section['height'] ?? '').replaceAll(',', '.'));
      final d =
          double.tryParse((section['diameter'] ?? '').replaceAll(',', '.'));
      if (h == null || d == null || !h.isFinite || !d.isFinite) {
        throw const FormatException(
            'Заполните высоту и диаметр каждого добавленного сечения.');
      }
      stations.add(StemStation(h, d / 100));
    }
    stations.add(StemStation(height, tip));
    return StemEstimate(stations, density);
  }

  Map<String, Object?>? _wind() {
    if (windCsv != null) {
      if (!windAligned) {
        throw const FormatException(
            'Подтвердите синхронизацию ветрового CSV с видео.');
      }
      final s = SensorSeries.parse(windCsv!);
      if (s.names.length != 2 ||
          s.names[0] != 'wind_x_m_s' ||
          s.names[1] != 'wind_z_m_s') {
        throw const FormatException(
            'Нужны столбцы time_s,wind_x_m_s,wind_z_m_s.');
      }
      if (s.times.last < 0 || s.times.first > r.times.last / 1e6) {
        throw const FormatException(
            'Время данных ветра не пересекается с видео.');
      }
      return {
        'method': 'synchronized_samples',
        'source': _source('windSource', 'источник ветра', true),
        'full_video_time_covered':
            s.times.first <= 0 && s.times.last >= r.times.last / 1e6,
        'samples': [
          for (var i = 0; i < s.times.length; i++)
            {
              'time_s': s.times[i],
              'wind_xz_m_s': [s.channels[0][i], s.channels[1][i]]
            }
        ],
      };
    }
    final x = _number('windX', 'Ветер X', signed: true);
    final z = _number('windZ', 'Ветер Z', signed: true);
    if (x == null && z == null) return null;
    if (x == null || z == null) {
      throw const FormatException('Укажите обе компоненты ветра.');
    }
    return {
      'method': 'constant_assumption',
      'wind_xz_m_s': [x, z],
      'source': _source('windSource', 'источник ветра', true)
    };
  }

  void _prepare() {
    final calibration = _scale();
    if (camera == null) {
      throw const FormatException('Выберите способ учёта движения камеры.');
    }
    if (camera == CameraReference.correctedTranslation && r.reliable == 0) {
      throw const FormatException(
          'Нет надёжных сдвигов фона. Для такой записи компенсация недоступна.');
    }
    final mass = _stem();
    final originHeight =
        _number('originHeight', 'Высота точки 1', allowZero: true);
    if (originHeight != null &&
        mass != null &&
        originHeight > mass.profile.last.heightM) {
      throw const FormatException('Высота точки 1 превышает высоту ствола.');
    }
    final densitySource = mass == null
        ? null
        : species == null
            ? _source('densitySource', 'источник плотности', true)
            : '$freshDensitySource — ${species!}';
    final geometrySource = mass == null
        ? null
        : _source('geometrySource', 'источник обмеров ствола', true);
    final crownMass = _number('crownMass', 'Масса кроны');
    final elasticGpa = _number('elastic', 'Модуль упругости');
    _source('extraSource', 'источники массы кроны и модуля упругости',
        crownMass != null || elasticGpa != null);
    final elasticPa = elasticGpa == null ? null : elasticGpa * 1e9;
    if (elasticPa != null && !elasticPa.isFinite) {
      throw const FormatException('Некорректный модуль упругости.');
    }
    final wind = _wind();
    final observations = MetricMotion(r, calibration, camera!);
    final inputs = setup..remove('wind_csv');
    final data = observations.toJson(
        inputs: inputs,
        stem: mass,
        densitySource: densitySource,
        geometrySource: geometrySource,
        pointOneHeightAboveGroundM: originHeight,
        crownMassKg: crownMass,
        elasticModulusPa: elasticPa,
        wind: wind);
    metric = observations;
    stem = mass;
    bundle = data;
    frame = 0;
    message = null;
  }

  void prepare() {
    setState(() {
      metric = null;
      stem = null;
      bundle = null;
      try {
        _prepare();
      } on FormatException catch (e) {
        message = e.message;
      } catch (_) {
        message = 'Не удалось подготовить данные. Проверьте параметры.';
      }
    });
  }

  void calculateStem() {
    setState(() {
      try {
        stem = _stem();
        if (stem == null) {
          massMessage =
              'Укажите высоту, диаметры и плотность свежей древесины.';
        } else {
          massMessage =
              'Объём ${format(stem!.volumeM3, 3)} м³ · масса ствола ${format(stem!.massKg, 1)} кг';
        }
      } on FormatException catch (e) {
        massMessage = e.message;
      }
    });
  }

  Future<void> readWind() async {
    setState(() => busy = true);
    try {
      final raw = await motionFiles.invokeMethod<String>('read_sensor');
      if (raw == null || !mounted) return;
      final s = SensorSeries.parse(raw);
      if (s.names.join(',') != 'wind_x_m_s,wind_z_m_s') {
        throw const FormatException(
            'Нужны столбцы time_s,wind_x_m_s,wind_z_m_s.');
      }
      _edit(() {
        windCsv = raw;
        windAligned = false;
      });
    } on FormatException catch (e) {
      if (mounted) setState(() => message = e.message);
    } catch (_) {
      if (mounted) setState(() => message = 'Не удалось прочитать CSV ветра.');
    } finally {
      if (mounted) setState(() => busy = false);
    }
  }

  Future<void> deliver(String type) async {
    final data = metric;
    if (data == null || bundle == null || busy) return;
    setState(() => busy = true);
    try {
      if (type == 'archive') {
        final name = r.name.endsWith(' · β') ? r.name : '${r.name} · β';
        await MotionArchive().save(MotionResult.fromJson({
          ...r.toJson(),
          'name': name,
          'beta_setup': setup,
          'standing_fit': null
        }));
        if (mounted) {
          setState(() => message =
              'Параметры и исходные траектории сохранены отдельной записью.');
        }
      } else {
        final bytes = utf8.encode(type == 'csv'
            ? data.csv()
            : const JsonEncoder.withIndent('  ').convert(bundle));
        final status = await saveMotionFile(type, bytes);
        if (mounted) {
          setState(() => message =
              status == 'saved' ? 'Файл сохранён.' : 'Сохранение отменено.');
        }
      }
    } catch (_) {
      if (mounted) setState(() => message = 'Не удалось сохранить данные.');
    } finally {
      if (mounted) setState(() => busy = false);
    }
  }

  Widget field(String key, String label,
      {bool signed = false, bool text = false}) {
    return Padding(
        padding: const EdgeInsets.only(bottom: 8),
        child: TextFormField(
          key: ValueKey('beta-$key'),
          initialValue: fields[key] ?? '',
          enabled: !busy,
          keyboardType: text
              ? TextInputType.text
              : TextInputType.numberWithOptions(decimal: true, signed: signed),
          decoration: InputDecoration(labelText: label),
          onChanged: (v) => _edit(() => fields[key] = v),
        ));
  }

  Widget title(String text) => Padding(
      padding: const EdgeInsets.only(top: 18, bottom: 8),
      child: Text(text, style: Theme.of(context).textTheme.titleMedium));

  Widget referenceImage() {
    return Center(
        child: ConstrainedBox(
      constraints:
          BoxConstraints(maxHeight: MediaQuery.sizeOf(context).height * .42),
      child: AspectRatio(
          aspectRatio: r.width / r.height,
          child: ClipRect(
              child: InteractiveViewer(
            maxScale: 6,
            child: LayoutBuilder(
                builder: (context, b) => GestureDetector(
                      behavior: HitTestBehavior.opaque,
                      key: const ValueKey('beta-reference-image'),
                      onTapUp: busy
                          ? null
                          : (d) => _edit(() {
                                final p = Offset(
                                    (d.localPosition.dx / b.maxWidth)
                                        .clamp(0, 1),
                                    (d.localPosition.dy / b.maxHeight)
                                        .clamp(0, 1));
                                if (first == null || second != null) {
                                  first = p;
                                  second = null;
                                } else {
                                  second = p;
                                }
                              }),
                      child: Stack(fit: StackFit.expand, children: [
                        Image.file(widget.firstFrame!,
                            fit: BoxFit.fill,
                            errorBuilder: (_, __, ___) => const Center(
                                child: Text(
                                    'Кадр недоступен. Используйте ручной ввод пикселей.'))),
                        IgnorePointer(
                            child: CustomPaint(
                                painter: _ReferencePainter(first, second))),
                      ]),
                    )),
          ))),
    ));
  }

  String format(double? v, [int digits = 4]) =>
      v == null ? '—' : v.toStringAsFixed(digits);

  Widget results() {
    final m = metric!;
    final data = stem;
    final theme = Theme.of(context);
    return Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
      title('Результаты измерения'),
      Text('Масштаб ${format(m.scale.metersPerPixel, 6)} м/пиксель'),
      if (data != null) ...[
        Text('Объём ствола ${format(data.volumeM3, 3)} м³'),
        Text('Оценка массы ствола ${format(data.massKg, 1)} кг',
            style: theme.textTheme.titleMedium),
      ] else
        const Text('Масса ствола пока не задана.'),
      Text('Обработка ${m.times.length} кадров, четыре точки.'),
      const SizedBox(height: 8),
      SegmentedButton<bool>(segments: const [
        ButtonSegment(value: false, label: Text('X вправо')),
        ButtonSegment(value: true, label: Text('Z вверх'))
      ], selected: {
        vertical
      }, onSelectionChanged: (v) => setState(() => vertical = v.first)),
      const SizedBox(height: 8),
      for (final (label, select)
          in <(String, Offset? Function(KinematicSample))>[
        ('Смещение, м', (s) => s.displacement),
        ('Скорость, м/с', (s) => s.velocity),
        ('Ускорение, м/с²', (s) => s.acceleration),
      ]) ...[
        Text(label, style: theme.textTheme.titleMedium),
        SizedBox(
            height: 145,
            child: CustomPaint(
                painter: _MetricPlot(
                    m.times,
                    m.tracks
                        .map((track) => track.map((s) {
                              final p = select(s);
                              return vertical ? p?.dy : p?.dx;
                            }).toList())
                        .toList(),
                    frame,
                    theme.colorScheme.onSurface))),
      ],
      Text('Время ${format(m.times[frame], 3)} с'),
      Slider(
          value: frame.toDouble(),
          max: m.times.length - 1.0,
          onChanged: (v) => setState(() => frame = v.round())),
      for (var id = 0; id < 4; id++) ...[
        Text('${id + 1}. ${motionLabels[id]}',
            style: TextStyle(color: _colors[id], fontWeight: FontWeight.w600)),
        Text(
            'Смещение ${format(vertical ? m.tracks[id][frame].displacement?.dy : m.tracks[id][frame].displacement?.dx)} м · скорость ${format(m.tracks[id][frame].velocity?.distance)} м/с · ускорение ${format(m.tracks[id][frame].acceleration?.distance)} м/с²'),
        Text(
            'Скорость доступна на ${m.tracks[id].where((s) => s.velocity != null).length} из ${m.times.length} кадров.'),
      ],
      const Text(
          'Разрывы на графиках означают отсутствующие измерения. Скорость и ускорение оцениваются по пяти соседним кадрам без пропусков и ручных скачков.'),
      const SizedBox(height: 12),
      FilledButton.icon(
          onPressed: busy
              ? null
              : () => Navigator.push(
                  context,
                  MaterialPageRoute(
                      builder: (_) =>
                          StandingBetaPage(m, bundle!, setup: setup))),
          icon: const Icon(Icons.analytics_outlined),
          label: const Text('Модель дерева и подбор β')),
      FilledButton.icon(
          onPressed: busy ? null : () => deliver('archive'),
          icon: const Icon(Icons.save_outlined),
          label: const Text('Сохранить отдельный анализ')),
      OutlinedButton.icon(
          onPressed: busy ? null : () => deliver('csv'),
          icon: const Icon(Icons.table_chart_outlined),
          label: const Text('Экспорт траекторий CSV')),
      OutlinedButton.icon(
          onPressed: busy ? null : () => deliver('json'),
          icon: const Icon(Icons.data_object),
          label: const Text('Экспорт данных для β (JSON)')),
      const Text(
          'JSON содержит исходные отметки времени, масштаб, положения, скорости, ускорения, профиль ствола, источники и условия опыта. Для расчёта используйте «Модель дерева и подбор β».'),
    ]);
  }

  @override
  Widget build(BuildContext context) {
    if (widget.openFit &&
        metric != null &&
        bundle != null &&
        r.standingFit != null) {
      return StandingBetaPage(metric!, bundle!,
          setup: setup, snapshot: r.standingFit);
    }
    final hasFrame = widget.firstFrame?.existsSync() ?? false;
    double? distance;
    if (first != null && second != null) {
      final d = second! - first!;
      distance = Offset(d.dx * (r.width - 1), d.dy * (r.height - 1)).distance;
    }
    return Scaffold(
        appBar: AppBar(title: const Text('Подготовка расчёта β')),
        body: SafeArea(
            child: ListView(padding: const EdgeInsets.all(16), children: [
          Text(r.name, style: Theme.of(context).textTheme.titleLarge),
          const Text(
              'Перемещение ствола и кроны в метрах, скорость и ускорение. Для будущего подбора аэродинамического коэффициента.'),
          title('Масштаб видео'),
          if (hasFrame) ...[
            const Text(
                'Отметьте оба конца эталона на первом кадре. При необходимости приблизьте изображение.'),
            referenceImage(),
            Text(distance == null
                ? 'Выбрано отметок: ${first == null ? 0 : 1} из 2'
                : 'Длина эталона ${format(distance, 2)} пикселя'),
          ] else if (distance != null)
            Text('Сохранённые отметки эталона — ${format(distance, 2)} пикселя')
          else
            const Text(
                'В архиве отсутствует первый кадр. Введите длину эталона в пикселях именно обработанного кадра. Для визуальной разметки откройте исходное видео.'),
          if (first != null)
            TextButton(
                onPressed: busy
                    ? null
                    : () => _edit(() {
                          first = null;
                          second = null;
                        }),
                child: const Text('Сбросить отметки')),
          if (first == null)
            field('pixels',
                'Длина эталона в пикселях (${r.width} × ${r.height})'),
          field('length', 'Известная длина эталона, м'),
          field('referenceSource', 'Описание эталона и источник длины',
              text: true),
          MotionCheck(
              value: plane,
              onChanged: busy ? null : (v) => _edit(() => plane = v ?? false),
              title: const Text(
                  'Эталон и движение находятся в одной плоскости, масштаб постоянен, камера не наклоняется и не приближает.')),
          DropdownButtonFormField<CameraReference>(
              initialValue: camera,
              decoration: const InputDecoration(labelText: 'Камера'),
              items: const [
                DropdownMenuItem(
                    value: CameraReference.fixedCamera,
                    child: Text('Камера закреплена')),
                DropdownMenuItem(
                    value: CameraReference.correctedTranslation,
                    child: Text('Вычесть перенос фона')),
              ],
              onChanged: busy ? null : (v) => _edit(() => camera = v)),
          const Text(
              'Оси X и Z лежат в плоскости видео. Направление Z соответствует верху кадра. Поворот и движение в глубину не измеряются.'),
          field('originHeight', 'Высота точки 1 над землёй, м (если известна)'),
          title('Геометрия ствола и масса (по обмерам)'),
          field('height', 'Полная высота ствола, м'),
          field('base', 'Диаметр у основания, см'),
          for (var i = 0; i < sections.length; i++) ...[
            Text('Промежуточное сечение ${i + 1}'),
            Row(children: [
              Expanded(
                  child: TextFormField(
                      key: ValueKey('beta-section-h-$i'),
                      initialValue: sections[i]['height'],
                      enabled: !busy,
                      keyboardType:
                          const TextInputType.numberWithOptions(decimal: true),
                      decoration: const InputDecoration(labelText: 'Высота, м'),
                      onChanged: (v) =>
                          _edit(() => sections[i]['height'] = v))),
              const SizedBox(width: 8),
              Expanded(
                  child: TextFormField(
                      key: ValueKey('beta-section-d-$i'),
                      initialValue: sections[i]['diameter'],
                      enabled: !busy,
                      keyboardType:
                          const TextInputType.numberWithOptions(decimal: true),
                      decoration:
                          const InputDecoration(labelText: 'Диаметр, см'),
                      onChanged: (v) =>
                          _edit(() => sections[i]['diameter'] = v))),
            ]),
          ],
          Wrap(spacing: 8, children: [
            TextButton.icon(
                onPressed: busy || sections.length >= 30
                    ? null
                    : () => _edit(
                        () => sections.add({'height': '', 'diameter': ''})),
                icon: const Icon(Icons.add),
                label: const Text('Добавить сечение')),
            if (sections.isNotEmpty)
              TextButton(
                  onPressed:
                      busy ? null : () => _edit(() => sections.removeLast()),
                  child: const Text('Убрать последнее')),
          ]),
          field('tip', 'Диаметр вершины, см (0 для острия)'),
          field('geometrySource', 'Источник размеров ствола', text: true),
          const Text(
              'Объём складывается из участков между измеренными диаметрами. При двух крайних диаметрах используется одна коническая форма.'),
          DropdownButtonFormField<String>(
              initialValue: species,
              isExpanded: true,
              decoration: const InputDecoration(
                  labelText: 'Порода для справочной плотности'),
              items: [
                const DropdownMenuItem<String>(
                    value: '', child: Text('Ввести плотность самостоятельно')),
                for (final e in freshWoodDensity.entries)
                  DropdownMenuItem(value: e.key, child: Text(e.key)),
              ],
              onChanged: busy
                  ? null
                  : (v) => _edit(() {
                        species = v == null || v.isEmpty ? null : v;
                        if (species != null) {
                          final value =
                              freshWoodDensity[species]!.toStringAsFixed(0);
                          fields['density'] = value;
                          densityController.text = value;
                        } else {
                          fields.remove('density');
                          densityController.clear();
                        }
                      })),
          TextField(
              key: const ValueKey('beta-density'),
              controller: densityController,
              enabled: !busy && species == null,
              keyboardType:
                  const TextInputType.numberWithOptions(decimal: true),
              decoration: const InputDecoration(
                  labelText: 'Плотность свежей древесины, кг/м³'),
              onChanged: (v) => _edit(() => fields['density'] = v)),
          if (species != null)
            const Text(freshDensitySource)
          else
            field('densitySource', 'Источник плотности', text: true),
          const Text(
              'Масса учитывает только ствол по заданной плотности. Плотность коры, пустоты и влажность требуют отдельной оценки.'),
          OutlinedButton.icon(
              onPressed: busy ? null : calculateStem,
              icon: const Icon(Icons.calculate_outlined),
              label: const Text('Рассчитать массу ствола')),
          if (massMessage != null) Text(massMessage!),
          title('Дополнительные данные для модели'),
          field('crownMass', 'Масса кроны, кг (если известна)'),
          field('elastic', 'Модуль упругости, ГПа (если известен)'),
          field('extraSource',
              'Источники массы кроны и модуля упругости, условия закрепления',
              text: true),
          const Text(
              'Ветер задаётся в той же плоскости: положительное X вправо, Z вверх. Для подбора β нужны синхронные замеры у дерева.'),
          if (windCsv == null) ...[
            field('windX', 'Ветер X, м/с (условно постоянный)', signed: true),
            field('windZ', 'Ветер Z, м/с (условно постоянный)', signed: true),
          ] else ...[
            const Text('CSV ветра выбран'),
            MotionCheck(
                value: windAligned,
                onChanged:
                    busy ? null : (v) => _edit(() => windAligned = v ?? false),
                title: const Text(
                    'Время CSV отсчитывается от старта этого видео, оси совпадают')),
            TextButton(
                onPressed: busy
                    ? null
                    : () => _edit(() {
                          windCsv = null;
                          windAligned = false;
                        }),
                child: const Text('Убрать CSV ветра')),
          ],
          OutlinedButton.icon(
              onPressed: busy ? null : readWind,
              icon: const Icon(Icons.upload_file),
              label: const Text('Загрузить синхронный CSV ветра')),
          const Text(
              'Столбцы: time_s,wind_x_m_s,wind_z_m_s. Требуется минимум 9 записей.'),
          if (windCsv != null && windAligned)
            OutlinedButton.icon(
                onPressed: busy
                    ? null
                    : () {
                        VideoScale? scale;
                        try {
                          scale = _scale();
                        } on FormatException {
                          scale = null;
                        }
                        Navigator.push(
                            context,
                            MaterialPageRoute(
                                builder: (_) => WindResponsePage(
                                    result: r,
                                    csv: windCsv,
                                    scale: scale,
                                    stable: camera ==
                                        CameraReference.correctedTranslation)));
                      },
                icon: const Icon(Icons.scatter_plot_outlined),
                label: const Text('Ветер и отклонение')),
          field('windSource', 'Источник ветра, прибор и условия', text: true),
          const SizedBox(height: 12),
          FilledButton.icon(
              onPressed: busy ? null : prepare,
              icon: const Icon(Icons.calculate_outlined),
              label: const Text('Рассчитать и подготовить данные')),
          if (message != null)
            Padding(
                padding: const EdgeInsets.symmetric(vertical: 10),
                child: Text(message!)),
          if (busy) const LinearProgressIndicator(),
          if (metric != null) results(),
        ])));
  }
}

const _colors = [
  Color(0xffcc7900),
  Color(0xffc33e68),
  Color(0xff00926d),
  Color(0xff4384d3)
];

class _ReferencePainter extends CustomPainter {
  const _ReferencePainter(this.a, this.b);
  final Offset? a, b;
  @override
  void paint(Canvas canvas, Size size) {
    Offset p(Offset n) => Offset(n.dx * size.width, n.dy * size.height);
    final pen = Paint()
      ..color = Colors.amberAccent
      ..strokeWidth = 2;
    if (a != null && b != null) canvas.drawLine(p(a!), p(b!), pen);
    for (final v in [a, b].whereType<Offset>()) {
      canvas.drawCircle(p(v), 5, Paint()..color = Colors.black);
      canvas.drawCircle(p(v), 3, pen);
    }
  }

  @override
  bool shouldRepaint(_ReferencePainter old) => old.a != a || old.b != b;
}

class _MetricPlot extends CustomPainter {
  const _MetricPlot(this.times, this.series, this.frame, this.ink);
  final List<double> times;
  final List<List<double?>> series;
  final int frame;
  final Color ink;
  @override
  void paint(Canvas canvas, Size size) {
    if (size.width < 90 || size.height < 50) return;
    final maxAbs = series
        .expand((s) => s.whereType<double>())
        .fold<double>(0, (m, v) => math.max(m, v.abs()));
    final limit = math.max(maxAbs, 1e-6);
    final left = 62.0,
        top = 12.0,
        w = size.width - left - 10,
        h = size.height - 35;
    double x(int i) =>
        left + w * (times[i] - times.first) / (times.last - times.first);
    double y(double value) => top + h * .5 * (1 - value / limit);
    void text(String s, Offset p, bool right) {
      final label = TextPainter(
          text: TextSpan(text: s, style: TextStyle(color: ink, fontSize: 10)),
          textDirection: TextDirection.ltr)
        ..layout();
      label.paint(canvas,
          Offset(p.dx - (right ? label.width : 0), p.dy - label.height / 2));
      label.dispose();
    }

    final grid = Paint()..color = ink.withAlpha(55);
    for (final v in [-limit, 0.0, limit]) {
      canvas.drawLine(Offset(left, y(v)), Offset(left + w, y(v)), grid);
      text(v.toStringAsPrecision(3), Offset(left - 5, y(v)), true);
    }
    text('${times.first.toStringAsFixed(1)} с', Offset(left, size.height - 10),
        false);
    text('${times.last.toStringAsFixed(1)} с',
        Offset(left + w, size.height - 10), true);
    canvas.drawLine(Offset(x(frame), top), Offset(x(frame), top + h),
        Paint()..color = ink.withAlpha(160));
    for (var id = 0; id < series.length; id++) {
      final pen = Paint()
        ..color = _colors[id]
        ..strokeWidth = 1.6;
      Offset? last;
      for (var i = 0; i < times.length; i++) {
        final v = series[id][i];
        if (v == null) {
          last = null;
          continue;
        }
        final point = Offset(x(i), y(v));
        if (last != null) {
          canvas.drawLine(last, point, pen);
        } else {
          canvas.drawCircle(point, 1, pen);
        }
        if (i == frame) canvas.drawCircle(point, 3, pen);
        last = point;
      }
    }
    if (series.every((s) => s.every((v) => v == null))) {
      text('Нет непрерывных измерений', Offset(left + 5, top + h / 2), false);
    }
  }

  @override
  bool shouldRepaint(_MetricPlot old) => true;
}
