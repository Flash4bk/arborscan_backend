import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:arborscan_app/beta_motion.dart';
import 'package:arborscan_app/beta_motion_page.dart';
import 'package:arborscan_app/motion_charts.dart';
import 'package:arborscan_app/motion_result.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;

MotionResult example(
    {bool gaps = false,
    bool movingCamera = true,
    Map<String, dynamic>? setup}) {
  final times = [
    0,
    125000,
    263000,
    381000,
    521000,
    642000,
    770000,
    901000,
    1037000,
    1160000,
    1283000
  ];
  final camera = List<Offset?>.generate(
      times.length,
      (i) => movingCamera
          ? Offset(2 * t(i, times), -4 * t(i, times))
          : Offset.zero);
  final rows = List.generate(times.length, (i) {
    final time = t(i, times);
    return List<Offset?>.generate(4, (id) {
      if (gaps && i == 7 && id == 2) return null;
      final k = id + 1.0;
      final x = k * (.2 * time + .05 * time * time),
          z = k * (.3 * time - .04 * time * time);
      final shift = camera[i]!;
      return Offset(.4 + x / 10 + shift.dx / 400,
          .8 - id * .18 - z / 10 + shift.dy / 300);
    });
  });
  if (gaps) camera[4] = null;
  return MotionResult(
      'Контроль 43',
      401,
      301,
      times,
      rows,
      camera,
      [0, 0, 0, 0],
      [],
      gaps
          ? {
              '5': {
                '1': [.4, .62]
              }
            }
          : {},
      DateTime(2026),
      betaSetup: setup);
}

double t(int i, List<int> times) => times[i] / 1e6;

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test(
      'scale uses horizontal and vertical pixel dimensions and rejects bad reference',
      () {
    final r = example();
    final s = VideoScale.fromPoints(
        r, 5, const Offset(.1, .1), const Offset(.4, .6333333333333333));
    expect(s.lengthPx, closeTo(200, 1e-10));
    expect(s.metersPerPixel, closeTo(.025, 1e-10));
    expect(() => VideoScale(0, 100), throwsFormatException);
    expect(() => VideoScale(2, 0), throwsFormatException);
    expect(
        () => VideoScale.fromPoints(r, 1, Offset.zero, const Offset(1.1, .2)),
        throwsFormatException);
  });

  test(
      'analytic quadratic trajectories yield physical displacement, speed and acceleration on all points',
      () {
    final r = example();
    final m = MetricMotion(
        r, VideoScale(10, 400), CameraReference.correctedTranslation);
    for (var id = 0; id < 4; id++) {
      final k = id + 1.0;
      for (var i = 0; i < r.times.length; i++) {
        final time = t(i, r.times), p = m.tracks[id][i];
        expect(p.displacement!.dx,
            closeTo(k * (.2 * time + .05 * time * time), 1e-10));
        expect(p.displacement!.dy,
            closeTo(k * (.3 * time - .04 * time * time) * .75, 1e-10));
        if (i < 2 || i >= r.times.length - 2) {
          expect(p.velocity, isNull);
          expect(p.acceleration, isNull);
        } else {
          expect(p.velocity!.dx, closeTo(k * (.2 + .1 * time), 1e-9));
          expect(p.velocity!.dy, closeTo(k * (.3 - .08 * time) * .75, 1e-9));
          expect(p.acceleration!.dx, closeTo(k * .1, 1e-8));
          expect(p.acceleration!.dy, closeTo(-k * .08 * .75, 1e-8));
        }
      }
    }
    final raw =
        MetricMotion(r, VideoScale(10, 400), CameraReference.fixedCamera);
    expect(raw.tracks[0][5].velocity!.dx - m.tracks[0][5].velocity!.dx,
        closeTo(.05, 1e-9));
    expect(raw.tracks[0][5].velocity!.dy - m.tracks[0][5].velocity!.dy,
        closeTo(.10, 1e-9));
  });

  test(
      'tracking gaps and manual anchors suppress derivatives without filling positions',
      () {
    final r = example(gaps: true);
    final m = MetricMotion(
        r, VideoScale(10, 400), CameraReference.correctedTranslation);
    expect(m.tracks[0][4].position, isNull);
    expect(m.tracks[1][5].manual, isTrue);
    expect(m.tracks[2][7].displacement, isNull);
    expect(m.tracks[3][6].acceleration, isNull);
    expect(m.tracks[3][7].velocity, isNotNull);
    final fixed =
        MetricMotion(r, VideoScale(10, 400), CameraReference.fixedCamera);
    for (var i = 3; i <= 6; i++) {
      expect(fixed.tracks[1][i].velocity, isNull);
    }
    expect(fixed.tracks[0][4].velocity, isNotNull);
    expect(fixed.tracks[2][7].position, isNull);
  });

  test('cylinder, cone, two-section frustum estimates and invalid profiles',
      () {
    final cylinder = StemEstimate(
        [const StemStation(0, .4), const StemStation(10, .4)], 800);
    expect(cylinder.volumeM3, closeTo(.4 * math.pi, 1e-12));
    expect(cylinder.massKg, closeTo(320 * math.pi, 1e-10));
    final cone =
        StemEstimate([const StemStation(0, .4), const StemStation(10, 0)], 800);
    expect(cone.volumeM3, cylinder.volumeM3 / 3);
    final sections = StemEstimate([
      const StemStation(0, .5),
      const StemStation(4, .3),
      const StemStation(10, 0)
    ], 900);
    expect(sections.volumeM3,
        closeTo(math.pi * (4 * (.25 + .15 + .09) + 6 * .09) / 12, 1e-12));
    expect(sections.massKg, closeTo(sections.volumeM3 * 900, 1e-12));
    expect(
        () => StemEstimate([
              const StemStation(0, .4),
              const StemStation(3, .3),
              const StemStation(2, 0)
            ], 800),
        throwsFormatException);
    expect(
        () => StemEstimate(
            [const StemStation(0, .4), const StemStation(3, -.1)], 800),
        throwsFormatException);
    expect(
        () => StemEstimate(
            [const StemStation(0, .4), const StemStation(3, 0)], 0),
        throwsFormatException);
  });

  test(
      'JSON and CSV carry all points, units, gaps, manual corrections and no fabricated beta',
      () async {
    final r = example(gaps: true, setup: {
      'fields': {'length': '10', 'pixels': '400'}
    });
    final m = MetricMotion(
        r, VideoScale(10, 400), CameraReference.correctedTranslation);
    final exported =
        jsonDecode(jsonEncode(m.toJson(inputs: r.betaSetup!))) as Map;
    expect(exported['schema'], 'arborscan-standing-tree-observation-v1');
    expect(exported['beta_kg_s'], isNull);
    expect(exported['stem'], isNull);
    expect(exported['wind'], isNull);
    final frames = exported['frames'] as List;
    expect(frames.length, r.times.length);
    expect(frames[4]['points'][0]['position_xz_m'], isNull);
    expect(frames[5]['points'][1]['manual_anchor'], isTrue);
    final rows = m.csv().trim().split('\n');
    expect(rows.length, 1 + r.times.length * 4);
    expect(rows.every((line) => line.split(',').length == 12), isTrue);
    expect(rows[1 + 4 * 4].split(',').sublist(2, 11).every((v) => v.isEmpty),
        isTrue);
    final dir = Directory.systemTemp.createTempSync('beta43_');
    addTearDown(() => dir.deleteSync(recursive: true));
    final archive = MotionArchive(dir);
    final reopened = await archive.read(await archive.save(r));
    expect(reopened.betaSetup, r.betaSetup);
    expect(
        MotionResult.fromJson({...r.toJson()}..remove('beta_setup')).betaSetup,
        isNull);
  });

  testWidgets('normal entry point, saved setup, graphs, and export controls',
      (tester) async {
    final r = example(setup: {
      'fields': {
        'length': '10',
        'pixels': '400',
        'height': '10',
        'base': '40',
        'tip': '40',
        'density': '800',
        'geometrySource': 'контрольный цилиндр',
        'densitySource': 'условная плотность'
      },
      'sections': [],
      'first': null,
      'second': null,
      'plane': true,
      'camera': 'correctedTranslation',
      'species': null,
      'wind_csv': null,
      'wind_aligned': false,
    });
    await tester.pumpWidget(MaterialApp(home: MotionCharts(r, saved: true)));
    await tester.tap(find.text('Подготовка расчёта β'));
    await tester.pumpAndSettle();
    expect(find.byType(BetaMotionPage), findsOneWidget);
    final list = find.byType(Scrollable).first;
    await tester.scrollUntilVisible(
        find.textContaining('Оценка массы ствола 1005.3'), 300,
        scrollable: list, maxScrolls: 40);
    expect(find.textContaining('Оценка массы ствола 1005.3'), findsOneWidget);
    await tester.scrollUntilVisible(find.text('Модель дерева и подбор β'), 350,
        scrollable: list, maxScrolls: 30);
    await tester.pumpAndSettle();
    await tester.tap(find.text('Модель дерева и подбор β'));
    await tester.pumpAndSettle();
    expect(find.text('Модель дерева и β'), findsOneWidget);
    expect(find.text('• масса кроны'), findsOneWidget);
    await tester.tap(find.text('К подготовке данных'));
    await tester.pumpAndSettle();
    await tester.scrollUntilVisible(find.text('Экспорт траекторий CSV'), 400,
        scrollable: list, maxScrolls: 30);
    expect(find.text('Экспорт траекторий CSV'), findsOneWidget);
    expect(find.text('Экспорт данных для β (JSON)'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('manual calibration and calculation from editable fields',
      (tester) async {
    await tester.pumpWidget(
        MaterialApp(home: BetaMotionPage(example(movingCamera: false))));
    await tester.enterText(find.byKey(const ValueKey('beta-pixels')), '400');
    await tester.enterText(find.byKey(const ValueKey('beta-length')), '10');
    await tester.ensureVisible(find.byType(CheckboxListTile).first);
    await tester.tap(find.byType(CheckboxListTile).first);
    await tester.pump();
    await tester.ensureVisible(find.text('Камера'));
    // Select fixed camera via dropdown.
    await tester.tap(find.text('Камера'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Камера закреплена').last);
    await tester.pumpAndSettle();
    final list = find.byType(Scrollable).first;
    await tester.scrollUntilVisible(
        find.text('Рассчитать и подготовить данные'), 350,
        scrollable: list, maxScrolls: 45);
    await tester.tap(find.text('Рассчитать и подготовить данные'));
    await tester.pumpAndSettle();
    await tester.scrollUntilVisible(
        find.text('Масштаб 0.025000 м/пиксель'), 250,
        scrollable: list, maxScrolls: 10);
    expect(find.text('Масштаб 0.025000 м/пиксель'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('first-frame ruler tap measures processed-frame pixels',
      (tester) async {
    final folder = Directory.systemTemp.createTempSync('beta43_frame_');
    addTearDown(() => folder.deleteSync(recursive: true));
    final file = File('${folder.path}/frame.jpg');
    file.writeAsBytesSync(img.encodeJpg(img.Image(width: 401, height: 301)));
    await tester.pumpWidget(
        MaterialApp(home: BetaMotionPage(example(), firstFrame: file)));
    final canvas = find.byKey(const ValueKey('beta-reference-image'));
    await tester.ensureVisible(canvas);
    await tester.pumpAndSettle();
    var bounds = tester.getRect(canvas);
    await tester
        .tapAt(bounds.topLeft + Offset(bounds.width * .25, bounds.height * .5));
    await tester.pumpAndSettle();
    expect(find.text('Выбрано отметок: 1 из 2'), findsOneWidget);
    await tester.ensureVisible(canvas);
    await tester.pumpAndSettle();
    bounds = tester.getRect(canvas);
    await tester
        .tapAt(bounds.topLeft + Offset(bounds.width * .75, bounds.height * .5));
    await tester.pumpAndSettle();
    expect(find.text('Длина эталона 200.00 пикселя'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  test('write complete control exports only when explicitly requested', () {
    final r = example();
    final m = MetricMotion(
        r, VideoScale(10, 400), CameraReference.correctedTranslation);
    final cylinder = StemEstimate(
        [const StemStation(0, .4), const StemStation(10, .4)], 800);
    final cone =
        StemEstimate([const StemStation(0, .4), const StemStation(10, 0)], 800);
    final input = m.toJson(
        inputs: {'synthetic': true, 'known_camera': '(2t, -4t) px'},
        stem: cylinder,
        densitySource: 'synthetic 800 kg/m3',
        geometrySource: 'analytic cylinder');
    input['validation'] = {
      'case': 'analytic_quadratic_4_points',
      'expected_at_s': .642,
      'point': 4,
      'displacement_xz_m': [.5960328, .52834032],
      'velocity_xz_m_s': [1.0568, .74592],
      'acceleration_xz_m_s2': [.4, -.24],
      'cone_volume_m3': cone.volumeM3,
      'cone_mass_kg': cone.massKg
    };
    final directory = Platform.environment['ARBORSCAN_43_EVIDENCE_DIR'];
    if (directory != null) {
      final folder = Directory(directory)..createSync(recursive: true);
      File('${folder.path}/control.json')
          .writeAsStringSync(const JsonEncoder.withIndent('  ').convert(input));
      File('${folder.path}/control.csv').writeAsStringSync(m.csv());
    }
    expect(input['beta_kg_s'], isNull);
  });
}
