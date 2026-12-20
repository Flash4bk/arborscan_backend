import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:arborscan_app/axis_motion.dart';
import 'package:arborscan_app/axis_panel.dart';
import 'package:arborscan_app/motion_result.dart';

List<List<double>?> row(
        {double pan = 0, double tilt = 0, double bend = 0, double wind = 0}) =>
    [
      for (int i = 0; i < 9; i++)
        [90 + pan + tilt * i / 8 + bend * i * i / 64, 200.0 - 10 * i],
      for (int j = 0; j < 5; j++)
        [60 + 12 * j + pan + tilt + bend + wind, 60.0 + j]
    ];

MotionResult record(AxisMotion a) => MotionResult(
    'Контроль',
    220,
    260,
    [0, 125000],
    List.generate(2, (_) => List<Offset?>.filled(4, const Offset(.5, .4))),
    [Offset.zero, Offset.zero],
    [0, 0, 0, 0],
    [],
    {},
    DateTime(2026),
    axis: a);
AxisMotion data(List<List<double>?> r) =>
    AxisMotion.parse([row(), r], 2, 220, 260)!;
void main() {
  test('translation and tilt do not appear as bending', () {
    final p = data(row(pan: 8, tilt: 4, wind: 7)).samples.last;
    expect(p.stem, closeTo(4, 1e-8));
    expect(p.bow, closeTo(0, 1e-8));
    expect(p.crown, closeTo(7, 1e-8));
    expect(p.local, closeTo(0, 1e-8));
  });
  test(
      'quadratic deflection is separated from a single moving leaf and bad strip',
      () {
    final r = row(pan: -5, tilt: 2, bend: 8, wind: 4);
    r[11]![0] += 55;
    r[5]![0] -= 13;
    final p = data(r).samples.last;
    expect(p.stemCount, 8);
    expect(p.bow, closeTo(-2, 1e-8));
    expect(p.stem, closeTo(10, 1e-8));
    expect(p.crown, closeTo(4, 1e-8));
    expect(p.shiftAt(.5), closeTo(3, 1e-8));
    expect(p.shiftAt(2), isNull);
  });
  test('no filling through occlusion, sparse crown or invalid heights', () {
    final r = row()
      ..[0] = null
      ..[2] = null;
    expect(data(r).samples.last.bow, isNull);
    expect(data(r).samples.last.crown, isNull);
    final a = data(row()
      ..[9] = null
      ..[10] = null
      ..[11] = null);
    expect(a.samples.last.bow, isNotNull);
    expect(a.samples.last.crown, isNull);
    expect(
        () => AxisMotion.parse([r, row()], 2, 220, 260), throwsFormatException);
    expect(() => data(row()..[1] = [double.nan, 100]), throwsFormatException);
  });
  test('history and CSV preserve points, gaps and old results', () {
    final a = record(data(row(wind: 3)..[3] = null));
    final json = jsonDecode(jsonEncode(a.toJson()));
    final restored = MotionResult.fromJson(json);
    expect(restored.axis!.rows.last[3], isNull);
    expect(restored.axis!.samples.last.crown, closeTo(3, 1e-8));
    final csv = axisCsv(restored).trim().split('\n');
    expect(csv.length, 3);
    expect(csv.last.split(',').length, csv.first.split(',').length);
    expect(csv.last.split(',')[13], isEmpty);
    expect(MotionResult.fromJson(json..remove('support48')).axis, isNull);
  });
  testWidgets(
      'summary expands on narrow displays and exposes independent signals',
      (t) async {
    t.view.physicalSize = const Size(320, 800);
    t.view.devicePixelRatio = 1;
    addTearDown(t.view.resetPhysicalSize);
    addTearDown(t.view.resetDevicePixelRatio);
    await t.pumpWidget(MaterialApp(
        home: Scaffold(
            body: SingleChildScrollView(
                child: AxisPanel(record(data(row(bend: 6, wind: 3))))))));
    await t.tap(find.text('Ствол и крона'));
    await t.pumpAndSettle();
    expect(find.text('Изгиб середины ствола'), findsOneWidget);
    expect(find.text('Крона относительно ствола'), findsOneWidget);
    expect(find.byType(Slider), findsOneWidget);
    expect(t.takeException(), isNull);
  });
}
