import 'dart:math' as math;
import 'package:flutter_test/flutter_test.dart';
import 'package:arborscan_app/oscillation.dart';
import 'package:arborscan_app/motion_sensor.dart';
import 'package:arborscan_app/motion_result.dart';
import 'package:arborscan_app/motion_export.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  test('frequency, amplitude and period on uneven sampling', () {
    final t = List.generate(241, (i) => i / 8 + (i % 3) * .008);
    final y = t
        .map((s) => 3 * math.sin(2 * math.pi * .37 * s) + .14 * s + 2)
        .toList();
    final a = analyzeOscillation(t, y)!;
    expect(a.frequency, closeTo(.37, .012));
    expect(a.period, closeTo(1 / .37, .1));
    expect(a.amplitude, closeTo(3, .13));
    expect(a.decay, isNull);
    expect(a.beta(50), isNull);
    expect(a.naturalFrequency, isNull);
  });
  test('free decay gives lambda and modal beta if mass is supplied', () {
    final t = List.generate(481, (i) => i / 8);
    final y = t
        .map((s) => 10 * math.exp(-.05 * s) * math.cos(2 * math.pi * .4 * s))
        .toList();
    final a = analyzeOscillation(t, y, freeDecay: true)!;
    expect(a.frequency, closeTo(.4, .012));
    expect(a.decay, closeTo(.05, .01));
    expect(a.beta(20), closeTo(2, .4));
    expect(a.naturalFrequency, closeTo(.4, .012));
    expect(
        analyzeOscillation(t, List.filled(t.length, 1.0))!.frequency, isNull);
  });
  test('gaps never interpolated and sensor requires aligned explicit times',
      () {
    final t = List.generate(161, (i) => i / 8);
    final y = List<double?>.generate(161,
        (i) => i < 85 && i > 70 ? null : math.sin(2 * math.pi * .5 * t[i]));
    final a = analyzeOscillation(t, y)!;
    expect(a.count, 76);
    expect(a.start, 85 / 8);
    expect(
        () => SensorSeries.parse(
            'date,acc\n${List.generate(9, (i) => '$i,1').join('\n')}'),
        throwsFormatException);
    final s = SensorSeries.parse(
        'time_s,Ax,Ay\n${List.generate(481, (i) => '${i / 16},${math.sin(2 * math.pi * .29 * i / 16)},0').join('\n')}');
    expect(s.bestAxis(0, 30), 0);
    expect(analyzeOscillation(s.times, s.channels[0])!.frequency,
        closeTo(.29, .012));
  });
  test('CSV and PDF render a prior saved analysis including camera gaps',
      () async {
    final r = MotionResult(
        'Контроль',
        640,
        360,
        [0, 125000, 250000],
        List.generate(3,
            (i) => List.generate(4, (j) => Offset(.4 + i * .001, .6 - j * .1))),
        [Offset.zero, null, const Offset(1, 2)],
        [0, 0, 0, 0],
        [],
        {},
        DateTime(2026));
    expect(motionSignal(r, 3, false, 1)[1], isNull);
    expect(motionSignal(r, 3, false, 2).last, closeTo(0, 1e-8));
    final summary = [('Частота', '0.37')];
    final csv = motionCsv(r, motionSignal(r, 3, false, 1), summary);
    expect(csv, contains('stabilized_p4_x_px'));
    expect(csv, contains('Частота = 0.37'));
    final pdf = await motionPdf(r, 1, summary, [.1, .37, .5], [1, 8, 2]);
    expect(String.fromCharCodes(pdf.take(4)), '%PDF');
  });
}
