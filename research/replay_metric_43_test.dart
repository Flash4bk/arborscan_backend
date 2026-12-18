import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'package:arborscan_app/beta_motion.dart';
import 'package:arborscan_app/motion_result.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('replay of previously tracked analytic control video', () {
    final folder = Directory(Platform.environment['AS43_WORK']!);
    final lines = File(
      Platform.environment['AS43_VIDEO_CSV']!,
    ).readAsLinesSync();
    final rows = lines
        .skip(1)
        .where((l) => l.isNotEmpty)
        .map((l) => l.split(','))
        .toList();
    double? value(int i, int col) => double.tryParse(rows[i][col]);
    Offset? pair(int i, int c) {
      final x = value(i, c), y = value(i, c + 1);
      return x == null || y == null ? null : Offset(x, y);
    }

    final times = rows.map((r) => (double.parse(r[0]) * 1e6).round()).toList();
    final r = MotionResult(
      'Synthetic-decay-41, replay',
      640,
      360,
      times,
      List.generate(
        rows.length,
        (i) => List.generate(4, (j) {
          final v = pair(i, 1 + 2 * j);
          return v == null
              ? null
              : Offset(.5 + v.dx / 639, .8 - .15 * j + v.dy / 359);
        }),
      ),
      List.generate(rows.length, (i) {
        final p = pair(i, 1), q = pair(i, 9);
        return p == null || q == null ? null : p - q;
      }),
      [0, 0, 0, 0],
      [],
      {},
      DateTime(2026),
    );
    final s = VideoScale(1, 100);
    final m = MetricMotion(r, s, CameraReference.correctedTranslation);
    final sums = [0.0, 0.0, 0.0], counts = [0, 0, 0], peaks = [0.0, 0.0, 0.0];
    final omega = 2 * math.pi * .4;
    for (var i = 0; i < times.length; i++) {
      final t = m.times[i], e = .12 * math.exp(-.05 * t);
      final c = math.cos(omega * t), n = math.sin(omega * t);
      final expected = [
        e * c - .12,
        e * (-.05 * c - omega * n),
        e * ((.0025 - omega * omega) * c + .1 * omega * n),
      ];
      final sample = m.tracks[3][i];
      final observed = [
        sample.displacement?.dx,
        sample.velocity?.dx,
        sample.acceleration?.dx,
      ];
      for (var k = 0; k < 3; k++) {
        if (observed[k] != null) {
          final err = observed[k]! - expected[k];
          sums[k] += err * err;
          counts[k]++;
          peaks[k] = math.max(peaks[k], expected[k].abs());
        }
      }
    }
    final rmse = List.generate(3, (i) => math.sqrt(sums[i] / counts[i]));
    final record = {
      'source': 'ArborScan 41 S24 synthetic control CSV',
      'synthetic_scale_m_px': .01,
      'frames': times.length,
      'point': 4,
      'counts': counts,
      'quantity': ['dx_m', 'vx_m_s', 'ax_m_s2'],
      'rmse': rmse,
      'reference_peak_abs': peaks,
      'reference_formula': 'x=0.12*exp(-0.05*t)*cos(2*pi*0.4*t)-0.12',
      'positions_reconstructed_from_relative_pixel_tracks': true,
    };
    File(
      '${folder.path}/video-replay.json',
    ).writeAsStringSync(const JsonEncoder.withIndent('  ').convert(record));
    expect(counts[0], 321);
    expect(counts[1], 317);
    // Allow the finite-pixel tracker and finite-window derivative error.
    expect(rmse[0], lessThan(.02));
    expect(rmse[1], lessThan(.04));
    expect(rmse[2], lessThan(.25));
    print(jsonEncode(record));
  });
}
