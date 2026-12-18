import 'dart:math' as math;

import 'oscillation.dart';

/// The six inputs are X,Y for points 2..4 relative to point 1, in pixels.
/// No sensor readings, species names or camera-correction tracks are used.
typedef SwayInput = ({
  List<double> times,
  List<List<double?>> channels,
  double start,
  double end,
});

class SwayEstimate {
  const SwayEstimate(this.start, this.end, this.full, this.points, this.halfA,
      this.halfB, this.subpixel, this.competitor);
  final double start, end, full;
  final int points;
  final double? halfA, halfB, competitor;
  final bool subpixel;

  double get resolution => 1 / (end - start);
  bool get consistent =>
      halfA != null &&
      halfB != null &&
      (halfA! - full).abs() <= 2 * resolution &&
      (halfB! - full).abs() <= 2 * resolution &&
      (halfA! - halfB!).abs() <= 2 * resolution;
  // Blend by duration only when the two estimates repeat the same peak.
  // These are overlapping measurements, not independent samples.
  bool get blended => consistent && competitor == null;
  double get hz => blended ? (2 * full + halfA! + halfB!) / 4 : full;
  String get quality {
    if (competitor != null) return 'Есть второй выраженный пик';
    if (halfA == null || halfB == null) {
      return 'Недостаточно данных для сравнения половин';
    }
    if (!consistent) return 'Частота меняется между участками';
    return (halfA! - halfB!).abs() > resolution
        ? 'Заметен разброс между половинами'
        : 'Половины записи согласуются';
  }
}

typedef _Peak = ({int point, double f, double weight});

// A bad reference alone creates the same complex harmonic in every
// difference, even if the remaining points have independent tracking noise.
// Check the selected frequency rather than comparing broadband excursions.
bool _distinctMotion(List<double> t, List<List<double?>> signals, double hz) {
  final duration = t.last - t.first;
  final coefficients = <List<double>>[];
  for (final signal in signals) {
    final y = signal.cast<double>();
    final (intercept, slope, _) = line(t, y);
    var u = 0.0, v = 0.0;
    for (int i = 0; i < t.length; i++) {
      final time = t[i] - t.first;
      final phase = 2 * math.pi * hz * time;
      final x = (y[i] - intercept - slope * t[i]) *
          (1 - math.cos(2 * math.pi * time / duration));
      u += x * math.cos(phase);
      v += x * math.sin(phase);
    }
    coefficients.add([u, v]);
  }
  var maximum = 0.0, difference = 0.0;
  for (int point = 0; point < 3; point++) {
    var energy = 0.0, delta = 0.0;
    for (int axis = 0; axis < 2; axis++) {
      final c = point * 2 + axis;
      for (int k = 0; k < 2; k++) {
        final v = coefficients[c][k], d = v - coefficients[(c + 2) % 6][k];
        energy += v * v;
        delta += d * d;
      }
    }
    maximum = math.max(maximum, energy);
    difference = math.max(difference, delta);
  }
  return maximum > 0 && difference >= .2 * .2 * maximum;
}

/// A point can contribute at most one vote, even if both axes have a peak.
({double hz, int points, double? competitor})? _vote(
    List<double> t, List<List<double?>> signals) {
  if (t.length < 8) return null;
  final resolution = 1 / (t.last - t.first);
  final peaks = <_Peak>[];
  for (var c = 0; c < signals.length; c++) {
    final s = analyzeOscillation(t, signals[c]);
    if (s == null || s.powers.length < 3) continue;
    final p = s.powers, f = s.frequencies;
    final sorted = p.toList()..sort();
    final maxPower = sorted.last;
    final noise = sorted[p.length ~/ 2];
    // Ignore numerical jitter after subtracting nearly identical tracks.
    if (s.rangeAmplitude < .001 || maxPower < 1e-10) continue;
    for (var i = 1; i < p.length - 1; i++) {
      if (p[i] <= p[i - 1] ||
          p[i] < p[i + 1] ||
          p[i] < 12 * noise ||
          p[i] < .20 * maxPower ||
          f[i] - f.first < resolution * .99 ||
          f.last - f[i] < resolution * .99) {
        continue;
      }
      peaks.add((point: c ~/ 2, f: f[i], weight: p[i] / maxPower));
    }
  }
  final groups = <({double hz, double score, int count})>[];
  peaks.sort((a, b) => a.f.compareTo(b.f));
  // The entire group must fit in one resolution bin, without chaining peaks.
  for (var i = 0; i < peaks.length; i++) {
    final votes = <int, _Peak>{};
    for (var j = i; j < peaks.length; j++) {
      final p = peaks[j];
      if (p.f - peaks[i].f > resolution * 1.001) break;
      if ((votes[p.point]?.weight ?? 0) < p.weight) votes[p.point] = p;
    }
    if (votes.length < 2) continue;
    final score = votes.values.fold<double>(0, (sum, p) => sum + p.weight);
    if (score < 1.2) continue;
    final hz =
        votes.values.fold<double>(0, (sum, p) => sum + p.f * p.weight) / score;
    groups.add((hz: hz, score: score, count: votes.length));
  }
  if (groups.isEmpty) return null;
  groups.sort((a, b) => b.score.compareTo(a.score));
  final best = groups.first;
  if (!_distinctMotion(t, signals, best.hz)) return null;
  final others = groups.where((g) => (g.hz - best.hz).abs() > resolution * 1.5);
  final rival = others.isEmpty ? null : others.first;
  if (rival != null && rival.score >= best.score * .95) return null;
  return (
    hz: best.hz,
    points: best.count,
    competitor:
        rival != null && rival.score >= best.score * .75 ? rival.hz : null
  );
}

SwayEstimate? estimateSway(SwayInput input) {
  final t = input.times, y = input.channels;
  if (t.length < 8 ||
      y.length != 6 ||
      y.any((c) => c.length != t.length) ||
      !input.start.isFinite ||
      !input.end.isFinite ||
      input.start >= input.end ||
      t.any((v) => !v.isFinite)) {
    return null;
  }
  final dt = [for (var i = 1; i < t.length; i++) t[i] - t[i - 1]]..sort();
  if (dt.first <= 0) return null;
  final gap = 2.5 * dt[dt.length ~/ 2];
  int a = 0, b = 0, run = 0;
  for (var i = 0; i <= t.length; i++) {
    final good = i < t.length &&
        t[i] >= input.start &&
        t[i] <= input.end &&
        y.every((c) => c[i]?.isFinite ?? false);
    if (!good || i > 0 && t[i] - t[i - 1] > gap) {
      if (i - run > b - a) {
        a = run;
        b = i;
      }
      run = good ? i : i + 1;
    }
  }
  if (b - a < 8 || t[b - 1] - t[a] < .5 * (input.end - input.start)) {
    return null;
  }
  final ts = t.sublist(a, b);
  final ys = y.map((c) => c.sublist(a, b)).toList();
  final best = _vote(ts, ys);
  if (best == null) return null;
  final mid = ts.indexWhere((v) => v >= (ts.first + ts.last) / 2);
  double? half(int lo, int hi) =>
      _vote(ts.sublist(lo, hi), ys.map((c) => c.sublist(lo, hi)).toList())?.hz;
  final small = ys.every((c) {
    final v = c.cast<double>();
    return v.reduce(math.max) - v.reduce(math.min) < 2;
  });
  return SwayEstimate(ts.first, ts.last, best.hz, best.points, half(0, mid),
      half(mid, ts.length), small, best.competitor);
}
