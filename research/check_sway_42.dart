// Reproducible signal stress test. No footage or accelerometer data.
import 'dart:convert';
import 'dart:math';

import '../arborscan_app/lib/motion_consensus.dart';
import '../arborscan_app/lib/oscillation.dart';

void main() {
  final rng = Random(17042);
  double noise() => rng.nextDouble() * 2 - 1;
  final rows = <Map<String, Object?>>[];
  for (final kind in [
    'clean',
    'noisy',
    'branch',
    'noise-only',
    'reference-only',
  ]) {
    final errors = <double>[], manual = <double>[];
    int blended = 0, matched = 0;
    for (int trial = 0; trial < 40; trial++) {
      final f = .18 + 1.12 * rng.nextDouble();
      final angle = pi * rng.nextDouble();
      final t = List.generate(
        trial.isEven ? 241 : 481,
        (i) => i / 8 + noise() * .01,
      );
      final channels = List.generate(6, (_) => <double?>[]);
      final raw = <double>[];
      for (final time in t) {
        final sway = sin(2 * pi * f * time);
        final jitter = kind == 'clean' ? 0.0 : .12;
        final base = List.generate(
          2,
          (_) => kind == 'reference-only' ? sway : jitter * noise(),
        );
        for (int j = 0; j < 6; j++) {
          final axis = j % 2;
          final scale = (1 + j ~/ 2) * (axis == 0 ? cos(angle) : sin(angle));
          final v = kind == 'noise-only' || kind == 'reference-only'
              ? 0.0
              : scale * sway;
          final leaf = kind == 'branch' && j >= 4
              ? 5 * sin(2 * pi * 1.55 * time)
              : 0.0;
          final value = v + leaf + jitter * noise();
          channels[j].add(value - base[axis]);
          if (j == 4)
            raw.add(
              value + (kind == 'clean' ? 0 : 2 * sin(2 * pi * .15 * time)),
            );
        }
      }
      final a = estimateSway((
        times: t,
        channels: channels,
        start: t.first,
        end: t.last,
      ));
      if (a != null) {
        errors.add((a.hz - f).abs());
        if (a.blended) blended++;
        if ((a.hz - f).abs() <= a.resolution) matched++;
      }
      final x = analyzeOscillation(t, raw)?.frequency;
      if (x != null) manual.add((x - f).abs());
    }
    final hasSignal = !kind.endsWith('-only');
    double? mae(List<double> e) =>
        !hasSignal || e.isEmpty ? null : e.reduce((a, b) => a + b) / e.length;
    rows.add({
      'scenario': kind,
      'trials': 40,
      'reported': errors.length,
      'blended': blended,
      'within_one_bin': hasSignal ? matched : null,
      'mae_hz': mae(errors),
      'raw_x_mae_hz': mae(manual),
    });
  }
  print(const JsonEncoder.withIndent('  ').convert(rows));
}
