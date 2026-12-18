import 'dart:math' as math;

import 'package:arborscan_app/motion_consensus.dart';
import 'package:arborscan_app/motion_export.dart';
import 'package:arborscan_app/motion_result.dart';
import 'package:arborscan_app/motion_science_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

SwayInput signal(double f, {int n = 321, bool jitter = false}) {
  final times = List.generate(n, (i) => i / 8 + (jitter ? i % 3 * .009 : 0));
  final channels = List.generate(
      6,
      (j) => List<double?>.generate(n, (i) {
            final t = times[i];
            return (j + 1) * math.sin(2 * math.pi * f * t + .4 * j) + .01 * t;
          }));
  return (times: times, channels: channels, start: 0.0, end: times.last);
}

void main() {
  test('combines both axes and different heights with uneven sample times', () {
    for (final f in [.18, .27, .39, .61, 1.35]) {
      final a = estimateSway(signal(f, jitter: true))!;
      expect(a.hz, closeTo(f, .01));
      expect(a.points, 3);
      expect(a.subpixel, isFalse);
    }
  });
  test('one noisy branch cannot replace a shared off-axis signal', () {
    final s = signal(.31);
    for (final j in [0, 3]) {
      s.channels[j].fillRange(0, s.times.length, 0);
    }
    for (final j in [4, 5]) {
      for (int i = 0; i < s.times.length; i++) {
        s.channels[j][i] = 30 * math.sin(2 * math.pi * .66 * s.times[i]);
      }
    }
    expect(estimateSway(s)!.hz, closeTo(.31, .01));
    for (final j in [1, 2]) {
      s.channels[j].fillRange(0, s.times.length, 0);
    }
    expect(estimateSway(s), isNull);
  });
  test('common movement of the reference alone is rejected', () {
    final s = signal(.37);
    for (int j = 2; j < 6; j++) {
      s.channels[j] = s.channels[j % 2];
    }
    expect(estimateSway(s), isNull);
    final random = math.Random(198);
    for (int j = 0; j < 6; j++) {
      s.channels[j] = s.channels[j]
          .map<double?>((v) => v! + .2 * random.nextDouble())
          .toList();
    }
    expect(estimateSway(s), isNull);
  });
  test('equally strong separated peaks are ambiguous', () {
    final s = signal(.35);
    for (final j in [1, 3, 5]) {
      s.channels[j] = signal(.75).channels[j];
    }
    expect(estimateSway(s), isNull);
  });
  test('gaps never spliced, rejects loss of most common samples', () {
    final s = signal(.35);
    s.channels[0][70] = null;
    expect(estimateSway(s)!.start, s.times[71]);
    s.channels[3][200] = null;
    expect(estimateSway(s), isNull);
    expect(estimateSway(signal(.35, n: 5)), isNull);
  });
  test('window selection, subpixel and two half estimates', () {
    final s = signal(.49);
    for (final c in s.channels) {
      for (int i = 0; i < c.length; i++) {
        c[i] = c[i]! * 0.02;
      }
    }
    final a = estimateSway(
        (times: s.times, channels: s.channels, start: 4.0, end: 36.0))!;
    expect(a.start, 4);
    expect(a.end, 36);
    expect(a.subpixel, isTrue);
    expect(a.blended, isTrue);
    expect(a.hz, closeTo(.49, .01));
  });
  test('never blends conflicting windows or a second strong peak', () {
    for (final a in [
      const SwayEstimate(0, 60, .32, 3, .32, .49, false, null),
      const SwayEstimate(0, 60, .32, 3, .31, .32, false, .55)
    ]) {
      expect(a.blended, isFalse);
      expect(a.hz, a.full);
    }
  });
  test('constant and seeded noise tracks do not yield a common frequency', () {
    final s = signal(.4, n: 241);
    final random = math.Random(42);
    for (int j = 0; j < 6; j++) {
      for (int i = 0; i < 241; i++) {
        s.channels[j][i] = j.isEven ? 0 : random.nextDouble();
      }
    }
    expect(estimateSway(s), isNull);
  });
  testWidgets('saved tracks with no camera solution still yield joint estimate',
      (tester) async {
    final s = signal(.45);
    final result = MotionResult(
        'Контроль',
        641,
        361,
        s.times.map((t) => (1e6 * t).round()).toList(),
        List.generate(
            s.times.length,
            (i) => List.generate(
                4,
                (j) => Offset(
                    .4 + (j == 0 ? 0 : s.channels[2 * j - 2][i]! / 640),
                    .8 -
                        .2 * j +
                        (j == 0 ? 0 : s.channels[2 * j - 1][i]! / 360)))),
        List.filled(s.times.length, null),
        [0, 0, 0, 0],
        [],
        {},
        DateTime(2026));
    await tester.pumpWidget(MaterialApp(
        home: MotionScience(result, vertical: false, stable: true)));
    final label = find.textContaining('Общая частота по X и Y, Гц — ');
    for (var i = 0; i < 100 && label.evaluate().isEmpty; i++) {
      await tester.runAsync(
          () => Future<void>.delayed(const Duration(milliseconds: 25)));
      await tester.pump();
    }
    expect(label, findsOneWidget);
    final measured = tester.widget<Text>(label).data!.split(' — ').last;
    expect(double.parse(measured), closeTo(.45, .005));
    expect(find.textContaining('3 из 3 точек'), findsOneWidget);
    final lines = [
      ('Общая частота по X и Y, Гц', measured),
      for (int i = 0; i < 35; i++) ('Сравнение', 'Проверка окон и точки')
    ];
    expect(motionCsv(result, motionSignal(result, 3, true, 2), lines),
        contains('Гц = $measured'));
    final pdf = await tester
        .runAsync(() => motionPdf(result, 1, lines, [.1, .45, .6], [0, 10, 1]));
    expect(pdf, isNotNull);
    expect(tester.takeException(), isNull);
  });
}
