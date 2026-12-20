import 'dart:math' as math;
import 'package:arborscan_app/magnolia_samples.dart';
import 'package:arborscan_app/app_theme.dart';
import 'package:arborscan_app/motion_export.dart';
import 'package:arborscan_app/motion_result.dart';
import 'package:arborscan_app/standing_tree_model.dart';
import 'package:arborscan_app/wind_response.dart';
import 'package:arborscan_app/wind_response_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

MotionResult sample({Map<String, dynamic>? setup}) => MotionResult(
    'Тест дерева',
    101,
    201,
    List.generate(121, (i) => 125000 * i),
    List.generate(
        121,
        (i) => List<Offset?>.filled(
            4, Offset(.3 + (i % 2) * (1 + i ~/ 40) / 100, .6))),
    List<Offset?>.filled(121, Offset.zero),
    [0, 0, 0, 0],
    [],
    <String, dynamic>{},
    DateTime(2026),
    betaSetup: setup);
String csv() => [
      'time_s,wind_x_m_s,wind_z_m_s',
      for (int i = 0; i < 16; i++) '$i,$i,0'
    ].join('\n');
void main() {
  test('twenty paired S24 recordings, distinct minutes and shared timestamps',
      () {
    expect(magnoliaSamples.map((s) => s.label).toSet().length, 20);
    expect(magnoliaSamples.length, 20);
    expect(magnoliaSamples.first.speed, 5.322);
    expect(magnoliaSamples.last.speed, 15.79);
    expect(magnoliaSamples.where((s) => s.frames > s.total! || s.frames < 2),
        isEmpty);
    expect(magnoliaSamples.fold<int>(0, (n, s) => n + s.frames), 9483);
    expect(windCorrelation(magnoliaSamples, true), closeTo(0.896661, 1e-5));
    expect(windCorrelation(magnoliaSamples, true, reference: true),
        closeTo(0.89624, 1e-5));
    final rms = math.sqrt(magnoliaSamples.fold<double>(
            0, (d, s) => d + s.frames * s.rmse! * s.rmse!) /
        9483);
    expect(rms, closeTo(3.672099, 1e-5));
  });
  test('constant motion and no wind coverage cannot create a correlation', () {
    expect(
        windCorrelation(const [
          WindObservation('a', 1, 0, 0, 80),
          WindObservation('b', 2, 0, 0, 80),
          WindObservation('c', 3, 0, 0, 80)
        ], false),
        isNull);
    final out = windWindows(sample(), WindHistory.constant(5),
        point: 1, stable: false, seconds: 5);
    expect(out.samples, isEmpty);
  });
  test('time weighting, reversal of wind and unsupported intervals', () {
    final w = WindHistory.samples([0, .25, 1, 2], [0, 2, 2, -2]);
    expect(meanHorizontalSpeed(w, 0, 1), closeTo(1.75, 1e-8));
    expect(meanHorizontalSpeed(w, 1, 2), closeTo(1, 1e-8));
    expect(meanHorizontalSpeed(w, 1.25, 1.75), closeTo(.5, 1e-8));
    expect(meanHorizontalSpeed(w, 0, 2.1), isNull);
    expect(meanHorizontalSpeed(WindHistory.constant(5), 0, 1), isNull);
    expect(
        meanHorizontalSpeed(WindHistory.samples([0, 2], [3, 4]), 0, 2), isNull);
    expect(
        meanHorizontalSpeed(
            WindHistory.samples([0, .5, 1], [3, null, 4]), 0, 1),
        isNull);
    expect(() => parseHorizontalWind(csv().replaceFirst('wind_x_m_s', 'acc')),
        throwsFormatException);
  });
  test('three separate intervals, dispersion and range, velocity and r', () {
    final list = windWindows(sample(), parseHorizontalWind(csv()),
            point: 3, stable: true, seconds: 5)
        .samples;
    expect(list.length, 3);
    expect(list.first.frames, 40);
    expect(list.first.sd, closeTo(math.sqrt(10 / 39), 1e-9));
    expect(list.last.range, closeTo(3, 1e-9));
    expect(list.last.speed, 12.5);
    expect(windCorrelation(list, true), closeTo(1, 1e-9));
    expect(windCorrelation(list, false), closeTo(1, 1e-9));
    expect(windCorrelation(list.take(2).toList(), true), isNull);
    expect(windCorrelation(List.filled(3, list.first), true), isNull);
  });
  test('gaps, lost background, absent wind and manual anchors stay separate',
      () {
    final r = sample();
    r.anchors['15'] = {
      '3': [.4, .5]
    };
    r.rows[50][3] = null;
    r.camera[90] = null;
    final w = parseHorizontalWind(csv());
    WindWindows get(int id, bool stable) =>
        windWindows(r, w, point: id, stable: stable, seconds: 5);
    expect(get(3, false).samples.single.start, 10);
    expect(get(3, true).skipped, 3);
    expect(get(2, true).samples.length, 2);
    expect(
        windWindows(
                r, parseHorizontalWind(csv().replaceFirst('12,12,0', '12,,0')),
                point: 3, stable: false, seconds: 5)
            .samples,
        isEmpty);
  });
  testWidgets(
      'compare observations with their paired reference, tap and browse',
      (t) async {
    t.view.physicalSize = const Size(340, 780);
    t.view.devicePixelRatio = 1;
    addTearDown(t.view.resetPhysicalSize);
    addTearDown(t.view.resetDevicePixelRatio);
    await t.pumpWidget(
        MaterialApp(theme: AppTheme.dark(), home: const WindResponsePage()));
    await t.pumpAndSettle();
    expect(find.text('1 из 20 · 5,322 м/с'), findsOneWidget);
    await t.tap(find.text('Размах'));
    await t.pumpAndSettle();
    expect(find.textContaining('Размах по X'), findsOneWidget);
    await t.tap(find.byTooltip('Следующее измерение'));
    await t.pumpAndSettle();
    expect(find.text('2 из 20 · 6,605 м/с'), findsOneWidget);
    final box = t.getRect(find.byKey(const ValueKey('wind-plot')));
    await t.tapAt(box.bottomLeft + const Offset(48, -30));
    await t.pumpAndSettle();
    expect(t.takeException(), isNull);
  });
  testWidgets('user imported wind needs explicit time and axes confirmation',
      (t) async {
    final binding =
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
    binding.setMockMethodCallHandler(motionFiles, (call) async => csv());
    addTearDown(() => binding.setMockMethodCallHandler(motionFiles, null));
    await t.pumpWidget(MaterialApp(
        theme: AppTheme.light(), home: WindResponsePage(result: sample())));
    await t.ensureVisible(find.text('Загрузить CSV ветра'));
    await t.tap(find.text('Загрузить CSV ветра'));
    await t.pumpAndSettle();
    expect(find.byKey(const ValueKey('wind-plot')), findsNothing);
    final check = find.textContaining('Время отсчитано');
    await t.ensureVisible(check);
    await t.pumpAndSettle();
    await t.tap(check);
    await t.pumpAndSettle();
    expect(find.textContaining('1 из 3'), findsOneWidget);
    expect(find.textContaining('r = 1,000'), findsOneWidget);
    expect(t.takeException(), isNull);
  });
  testWidgets('restores wind and calibrated scale from local history',
      (t) async {
    final r = sample(setup: {
      'wind_csv': csv(),
      'wind_aligned': true,
      'plane': true,
      'fields': {'length': '1,5', 'pixels': '100'}
    });
    await t.pumpWidget(
        MaterialApp(theme: AppTheme.dark(), home: WindResponsePage(result: r)));
    await t.pumpAndSettle();
    expect(find.textContaining('Разброс по X, мм'), findsOneWidget);
    expect(find.textContaining('15,000 мм/пикс.'), findsOneWidget);
    expect(t.takeException(), isNull);
  });
}
