import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:arborscan_app/beta_motion.dart';
import 'package:arborscan_app/beta_motion_page.dart';
import 'package:arborscan_app/tracking_error.dart';
import 'package:arborscan_app/motion_result.dart';
import 'package:arborscan_app/standing_tree_model.dart';
import 'package:flutter/material.dart';
import 'package:arborscan_app/standing_beta_page.dart';
import 'package:flutter_test/flutter_test.dart';

StandingTreeParameters modelInput(
        {int terms = 2, double gravity = 9.81, double? root}) =>
    StandingTreeParameters(
        stem: StemEstimate(
            [const StemStation(0, .28), const StemStation(12, .28)], 700),
        elasticPa: 5e9,
        crownMassKg: 150,
        crownBottomM: 7,
        crownTopM: 12,
        structuralDampingRate: .18,
        rootStiffnessNmRad: root,
        gravity: gravity,
        bendingTerms: terms);

WindHistory windInput(double duration) {
  final t = List.generate((duration / .05).round() + 1, (i) => i * .05);
  return WindHistory.samples(
      t,
      t
          .map((s) => 3 + 2 * math.sin(1.1 * s) + .8 * math.sin(2.4 * s))
          .toList());
}

List<double> add(List<double> a, List<double> b, double factor) =>
    List.generate(a.length, (i) => a[i] + factor * b[i]);

/// Independent explicit RK4 reference (different integrator from the app).
Matrix reference(StandingTreeModel m, WindHistory wind, List<double> t,
    List<double> heights, double beta, List<double> q0, List<double> v0) {
  final n = m.size;
  var state = [...q0, ...v0];
  final initial = heights.map((z) => _project(m.shape(z), q0)).toList();
  List<double> f(double time, List<double> y) => [
        ...y.sublist(n),
        ...m.acceleration(y.sublist(0, n), y.sublist(n), wind.at(time)!, beta)
      ];
  final rows = <List<double>>[];
  for (var i = 0; i < t.length; i++) {
    if (i > 0) {
      final span = t[i] - t[i - 1],
          steps = (span / .0015).ceil(),
          h = span / steps;
      for (var j = 0; j < steps; j++) {
        final a = t[i - 1] + j * h, b = j == steps - 1 ? t[i] : a + h;
        final k1 = f(a, state),
            k2 = f((a + b) / 2, add(state, k1, h / 2)),
            k3 = f((a + b) / 2, add(state, k2, h / 2)),
            k4 = f(b, add(state, k3, h));
        state = List.generate(state.length,
            (k) => state[k] + h * (k1[k] + 2 * k2[k] + 2 * k3[k] + k4[k]) / 6);
      }
    }
    rows.add([
      for (var j = 0; j < heights.length; j++)
        _project(m.shape(heights[j]), state.sublist(0, n)) - initial[j]
    ]);
  }
  return rows;
}

double _project(List<double> a, List<double> b) =>
    List.generate(a.length, (i) => a[i] * b[i]).reduce((a, b) => a + b);

void main() {
  test(
      'uniform cantilever and elastic rotational support match analytical tip deflection',
      () {
    for (final root in <double?>[null, 1e6]) {
      final p = modelInput(gravity: 0, root: root);
      final m = StandingTreeModel(p);
      final ei = p.elasticPa * math.pi * math.pow(.28, 4) / 64;
      const force = 1000.0, h = 12.0;
      final expected = force * h * h * h / (3 * ei) +
          (root == null ? 0 : force * h * h / root);
      expect(m.staticDisplacement(h, force), closeTo(expected, 1e-10));
    }
  });
  test(
      'mass and distributed drag integrals have the correct dimensions and shape',
      () {
    final p = modelInput(gravity: 0);
    final m = StandingTreeModel(p);
    final h = p.height, from = p.crownBottomM, to = p.crownTopM;
    final expectedForce =
        (math.pow(to, 3) - math.pow(from, 3)) / (3 * h * h * (to - from));
    expect(m.crownForce[0], closeTo(expectedForce, 1e-12));
    final expectedDrag = (math.pow(to, 5) - math.pow(from, 5)) /
        (5 * math.pow(h, 4) * (to - from));
    expect(m.crownDrag[0][0], closeTo(expectedDrag, 1e-12));
    expect(m.mass[0][0],
        closeTo(p.stem.massKg / 5 + p.crownMassKg * expectedDrag, 1e-9));
    expect(
        m.damping(60)[0][0],
        closeTo(p.structuralDampingRate * m.mass[0][0] + 60 * m.crownDrag[0][0],
            1e-9));
  });
  test('fit beta against independent RK4 and an unknown initial motion', () {
    final p = modelInput(terms: 3), m = StandingTreeModel(p);
    final times = List.generate(257, (i) => i / 8.0),
        wind = windInput(times.last);
    final heights = [3.0, 6.0, 9.0, 11.0];
    const truth = 65.0;
    final values = reference(
        m, wind, times, heights, truth, [.035, -.02, .01], [.018, -.012, .003]);
    final obs = StandingObservations(times, heights, [1, 2, 3, 4], values);
    final result = fitStandingBeta(StandingFitInput(
        parameters: p,
        observations: obs,
        wind: wind,
        betaMax: 250,
        positionErrorM: .004));
    stdout.writeln(jsonEncode({'truth': truth, ...result.toJson()}
      ..remove('predictions_x_m')
      ..remove('search_profile')));
    expect(result.candidate, closeTo(truth, 1.5));
    expect(result.trainRmse, lessThan(.004));
    expect(result.validationRmse, lessThan(.006));
    expect(result.beta, isNotNull);
    expect(result.trainFrames, 179);
    final uncertain = fitStandingBeta(StandingFitInput(
        parameters: p,
        observations: obs,
        wind: wind,
        betaMax: 250,
        positionErrorM: .025));
    expect(uncertain.beta, isNull);
    expect(uncertain.candidate, closeTo(truth, 1.5));
    final folder = Platform.environment['AS44_EVIDENCE_DIR'];
    if (folder != null) {
      Directory(folder).createSync(recursive: true);
      File('$folder/forced-fit.json')
          .writeAsStringSync(const JsonEncoder.withIndent('  ').convert({
        'synthetic': true,
        'known_beta_kg_s': truth,
        'reference_integrator': 'RK4 max step .0015 s',
        'parameters': p.toJson(),
        'wind': wind.toJson(),
        'observations': obs.toJson(),
        'fit': result.toJson(),
        'uncertain_fit': uncertain.toJson()
      }));
    }
  });
  test('no motion under constant wind cannot identify beta from displacements',
      () {
    final p = modelInput(), times = List.generate(97, (i) => i / 8.0);
    final wind = WindHistory.constant(5);
    final obs = StandingObservations(times, [4, 8, 11], [1, 2, 3],
        List.generate(times.length, (_) => [0, 0, 0]));
    final result = fitStandingBeta(StandingFitInput(
        parameters: p,
        observations: obs,
        wind: wind,
        betaMax: 200,
        positionErrorM: .005));
    expect(result.beta, isNull);
    expect(result.problems, isNotEmpty);
  });
  test('wind interpolation never crosses a large gap or extrapolates', () {
    final w = WindHistory.samples([0, .5, 1, 3], [2, 4, 0, 6]);
    expect(w.at(.25), 3);
    expect(w.at(2), isNull);
    expect(w.at(-1), isNull);
    expect(w.covers(0, 1), isTrue);
    expect(w.covers(.9, 3), isFalse);
    final missing =
        WindHistory.samples([0, .25, .5, .75, 1], [1, 2, null, 4, 5]);
    expect(missing.at(.4), isNull);
    expect(missing.covers(0, 1), isFalse);
    expect(missing.covers(.75, 1), isTrue);
  });
  test(
      'video preparation retains actual timestamps and respects gap, manual anchor and wind coverage',
      () {
    final t = List.generate(161, (i) => i * 125000);
    final rows = List.generate(
        t.length,
        (i) => List<Offset?>.generate(
            4,
            (j) => i == 30 && j == 2
                ? null
                : Offset(.4 + .0001 * i * j, .8 - .15 * j)));
    final r = MotionResult(
        'Synthetic',
        401,
        301,
        t,
        rows,
        List.filled(t.length, Offset.zero),
        [0, 0, 0, 0],
        [],
        {
          '40': {
            '2': [.408, .5]
          }
        },
        DateTime(2026));
    final metric =
        MetricMotion(r, VideoScale(10, 400), CameraReference.fixedCamera);
    final selected = selectStandingObservations(
        metric: metric,
        ids: [1, 2, 3],
        heights: [3, 6, 9],
        wind: WindHistory.constant(3),
        start: 0,
        end: 20);
    expect(selected.times.first, 5);
    expect(selected.times.last, 20);
    expect(selected.values.first, [0, 0, 0]);
  });

  test('elastic base with independent wind and a known beta', () {
    final p = modelInput(root: 1.5e6), m = StandingTreeModel(p);
    final times = List.generate(193, (i) => i / 8.0),
        wind = windInput(times.last);
    final heights = [2.0, 5.0, 8.0, 11.0];
    final values = reference(
        m, wind, times, heights, 90.0, [.01, .03, -.01], [.01, -.015, .005]);
    final obs = StandingObservations(times, heights, [1, 2, 3, 4], values);
    final fit = fitStandingBeta(StandingFitInput(
        parameters: p,
        observations: obs,
        wind: wind,
        betaMax: 300,
        positionErrorM: .004));
    expect(fit.candidate, closeTo(90, 2));
    expect(fit.trainRmse, lessThan(.004));
    expect(fit.validationRmse, lessThan(.006));
    expect(fit.beta, isNotNull);
    final folder = Platform.environment['AS44_EVIDENCE_DIR'];
    if (folder != null) {
      Directory(folder).createSync(recursive: true);
      File('$folder/elastic-base-fit.json')
          .writeAsStringSync(const JsonEncoder.withIndent('  ').convert({
        'synthetic': true,
        'known_beta_kg_s': 90,
        'reference_integrator': 'RK4 max step .0015 s',
        'parameters': p.toJson(),
        'wind': wind.toJson(),
        'observations': obs.toJson(),
        'fit': fit.toJson()
      }));
    }
  });

  test(
      'incompatible held-out trajectory rejects an apparently good training fit',
      () {
    final p = modelInput(), m = StandingTreeModel(p);
    final times = List.generate(193, (i) => i / 8.0),
        wind = windInput(times.last);
    final heights = [3.0, 6.0, 9.0, 11.0];
    final values =
        simulateStanding(m, wind, times, heights, 55, [0, 0], [0, 0]);
    final trainFrames = (times.length * .70).floor();
    for (var i = trainFrames; i < values.length; i++) {
      for (var j = 0; j < heights.length; j++) {
        values[i][j] += .15 * math.sin(1.7 * times[i]);
      }
    }
    final fit = fitStandingBeta(StandingFitInput(
        parameters: p,
        observations:
            StandingObservations(times, heights, [1, 2, 3, 4], values),
        wind: wind,
        betaMax: 250,
        positionErrorM: .004));
    expect(fit.candidate, closeTo(55, 2));
    expect(fit.beta, isNull);
    expect(fit.validationRmse, greaterThan(.05));
  });

  test('unstable slender stem is rejected instead of producing beta', () {
    final p = StandingTreeParameters(
        stem: StemEstimate(
            [const StemStation(0, .01), const StemStation(20, .01)], 700),
        elasticPa: 5e9,
        crownMassKg: 200,
        crownBottomM: 15,
        crownTopM: 20,
        structuralDampingRate: .1);
    expect(() => StandingTreeModel(p), throwsFormatException);
  });

  test(
      'tracking noise uses real timestamps and leaves validation data untouched',
      () {
    final times =
        List.generate(161, (i) => i / 8 + .004 * math.sin(i.toDouble()));
    final rows = [
      for (final t in times) [t * .1, .003 * t * t * t]
    ];
    final obs = StandingObservations(times, [3, 8], [1, 2], rows);
    TrackingError measure({bool moving = false}) =>
        estimateTrackingError(obs, .006, correctedCamera: moving);
    final clean = measure();
    expect(clean.worst, lessThan(1e-10));
    expect(clean.meters, closeTo(.006 / math.sqrt(6), 1e-10));
    expect(measure(moving: true).meters, greaterThan(clean.meters));
    for (var i = clean.trainFrames; i < rows.length; i++) {
      rows[i][1] += 40 * i;
    }
    expect(measure().meters, clean.meters);
    for (var i = 1; i < clean.trainFrames; i++) {
      rows[i][1] += i.isEven ? .01 : -.01;
    }
    expect(measure().jitter[1], greaterThan(.01));
    expect(measure().jitter.first, lessThan(1e-10));
    expect(measure().meters, greaterThan(clean.meters));
    times[4] = times[3];
    expect(() => measure(), throwsFormatException);
  });

  test('known white noise on four points is measured on its original scale',
      () {
    final rng = math.Random(97);
    final t = List.generate(1201, (i) => i / 8.0);
    final x = [
      for (final time in t)
        [
          for (var k = 1; k <= 4; k++)
            .02 * math.sin(time) +
                .001 * k * math.sqrt(12) * (rng.nextDouble() - .5)
        ]
    ];
    final e = estimateTrackingError(
        StandingObservations(t, [1, 2, 3, 4], [1, 2, 3, 4], x), .001,
        correctedCamera: false);
    for (var i = 0; i < 4; i++) {
      expect(e.jitter[i], closeTo((i + 1) * .001, .00045));
    }
    expect(e.meters, closeTo(.004 * math.sqrt(2), .00065));
  });

  test('tracking preview avoids manual edits, camera gaps and lost points', () {
    final r = MotionResult(
        'test',
        640,
        480,
        List.generate(81, (i) => i * 125000),
        List.generate(
            81,
            (i) => [
                  const Offset(.5, .2),
                  i == 40 ? null : const Offset(.5, .4),
                  Offset(.4 + i % 2 * .01, .6),
                  const Offset(.5, .8)
                ]),
        List.generate(81, (i) => i == 40 ? null : Offset.zero),
        [0, 0, 0, 0],
        [],
        {
          '40': {
            '0': [.5, .2]
          }
        },
        DateTime(2026));
    double? preview(int id, {bool stable = false, bool vertical = false}) =>
        previewTrackingPixels(r, id, stable: stable, vertical: vertical);
    expect(preview(0), isNull);
    expect(preview(1), isNull);
    expect(preview(2, stable: true), isNull);
    expect(preview(2), greaterThan(1));
    expect(preview(2, vertical: true), closeTo(1 / math.sqrt(6), 1e-10));
    expect(preview(3), isNotNull);
  });

  testWidgets(
      'prepared observations open a fit page and produce a conditional result',
      (tester) async {
    final p = modelInput(), model = StandingTreeModel(p);
    final times = List.generate(193, (i) => i / 8.0),
        wind = windInput(times.last);
    final heights = [2.0, 5.0, 8.0, 11.0];
    final values = simulateStanding(
        model, wind, times, heights, 65, [.02, -.01], [.01, 0]);
    final rows = List.generate(
        times.length,
        (i) => List<Offset?>.generate(
            4,
            (j) =>
                Offset(.5 + values[i][j] / 16, .85 - (heights[j] - 2) / 16)));
    final r = MotionResult(
        'Контроль стоящего дерева',
        801,
        801,
        times.map((t) => (t * 1e6).round()).toList(),
        rows,
        List.filled(times.length, Offset.zero),
        [0, 0, 0, 0],
        [],
        {},
        DateTime(2026));
    final metric =
        MetricMotion(r, VideoScale(16, 800), CameraReference.fixedCamera);
    final bundle = metric.toJson(
        inputs: {
          'fields': {'extraSource': 'synthetic'}
        },
        stem: p.stem,
        densitySource: 'synthetic',
        geometrySource: 'synthetic',
        pointOneHeightAboveGroundM: 2,
        crownMassKg: p.crownMassKg,
        elasticModulusPa: p.elasticPa,
        wind: {
          'method': 'synchronized_samples',
          'source': 'synthetic',
          'samples': [
            for (var i = 0; i < wind.times.length; i++)
              {
                'time_s': wind.times[i],
                'wind_xz_m_s': [wind.speeds[i], 0]
              }
          ]
        });
    final archive = _MemoryArchive();
    final setup = <String, dynamic>{
      'fields': {
        'length': '16',
        'pixels': '800',
        'height': '12',
        'base': '28',
        'tip': '28',
        'density': '700',
        'originHeight': '2',
        'crownMass': '150',
        'elastic': '5',
        'referenceSource': 'synthetic',
        'geometrySource': 'synthetic',
        'densitySource': 'synthetic',
        'extraSource': 'synthetic',
        'windSource': 'synthetic'
      },
      'sections': [],
      'plane': true,
      'camera': 'fixedCamera',
      'wind_aligned': true,
      'wind_csv': [
        'time_s,wind_x_m_s,wind_z_m_s',
        for (var i = 0; i < wind.times.length; i++)
          '${wind.times[i]},${wind.speeds[i]},0'
      ].join('\n')
    };
    await tester.pumpWidget(MaterialApp(
        home:
            StandingBetaPage(metric, bundle, setup: setup, archive: archive)));
    final list = find.byType(Scrollable).first;
    Future<void> visible(Finder finder) async {
      if (finder.evaluate().isEmpty) {
        await tester.scrollUntilVisible(finder, 200,
            scrollable: list, maxScrolls: 40);
      } else {
        await tester.ensureVisible(finder);
      }
      await tester.pumpAndSettle();
    }

    Future<void> field(String key, String value) async {
      final finder = find.byKey(ValueKey('standing-$key'));
      await visible(finder);
      await tester.enterText(finder, value);
      await tester.pump();
    }

    await field('crownBottom', '7');
    await field('crownTop', '12');
    await visible(find.text('Закрепление основания'));
    await tester.tap(find.text('Закрепление основания'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Жёсткое закрепление').last);
    await tester.pumpAndSettle();
    await field('rootSource', 'control fixture');
    await field('alpha', '0.18');
    await field('dampingSource', 'control fixture');
    final check = find.text(
        'Высоты проверены, ствол близок к вертикали, изгиб и ветер X лежат в плоскости видео.');
    await visible(check);
    await tester.tap(check);
    await tester.pumpAndSettle();
    final errorField = find.byKey(const ValueKey('standing-error'));
    await visible(errorField);
    await tester.showKeyboard(errorField);
    tester.testTextInput.enterText('0');
    await tester.pumpAndSettle();
    expect(tester.testTextInput.isVisible, isTrue);
    tester.testTextInput.enterText('0.004');
    await tester.pumpAndSettle();
    expect(
        tester
            .widget<EditableText>(find.descendant(
                of: errorField, matching: find.byType(EditableText)))
            .controller
            .text,
        '0.004');
    final reset = find.text('Вернуть автоматическую оценку');
    await visible(reset);
    await tester.tap(reset);
    await tester.pumpAndSettle();
    expect(find.text('Вернуть автоматическую оценку'), findsNothing);
    await field('error', '0.004');
    await field('betaMax', '250');
    final run = find.text('Автоматически подобрать β');
    await visible(run);
    await tester.tap(run);
    await tester.pump();
    for (var i = 0; i < 180; i++) {
      if (find.byType(LinearProgressIndicator).evaluate().isEmpty) break;
      await tester.runAsync(
          () => Future<void>.delayed(const Duration(milliseconds: 25)));
      await tester.pump();
    }
    await visible(find.text('Результат подбора'));
    expect(find.text('Результат подбора'), findsOneWidget);
    final save = find.text('Сохранить расчёт в историю');
    await visible(save);
    await tester.tap(save);
    await tester.pumpAndSettle();
    final stored = archive.record!;
    final snapshot = stored.standingFit!;
    expect(snapshot['position_error_m'], .004);
    expect(snapshot['error_source'], 'manual');
    expect(snapshot['form']['fields']['alpha'], '0.18');
    expect(snapshot['fit']['predictions_x_m'], hasLength(193));
    expect(snapshot['fit']['beta_kg_s'], closeTo(65, 1.5));
    expect(stored.betaSetup!['wind_csv'], setup['wind_csv']);
    await tester
        .pumpWidget(MaterialApp(home: BetaMotionPage(stored, openFit: true)));
    await tester.pumpAndSettle();
    expect(find.text('Расчёт из истории'), findsOneWidget);
    expect(find.text('Результат подбора'), findsOneWidget);
    await visible(find.text('Сохранить параметры и результат JSON'));
    expect(find.text('Сохранить параметры и результат JSON'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });
}

class _MemoryArchive extends MotionArchive {
  MotionResult? record;
  @override
  Future<File> save(MotionResult result) async {
    record = MotionResult.fromJson(jsonDecode(jsonEncode(result.toJson())));
    return File('mock.json');
  }
}
