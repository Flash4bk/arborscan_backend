import 'dart:math' as math;

/// Spectral estimate on the longest uninterrupted interval. Times in seconds.
class Oscillation {
  const Oscillation(
      this.start,
      this.end,
      this.count,
      this.rangeAmplitude,
      this.frequency,
      this.amplitude,
      this.resolution,
      this.peakRatio,
      this.frequencies,
      this.powers,
      this.decay,
      this.decayR2);
  final double start, end, rangeAmplitude, resolution;
  final int count;
  final double? frequency, amplitude, peakRatio, decay, decayR2;
  final List<double> frequencies, powers;
  double? get period => frequency == null ? null : 1 / frequency!;
  double? get naturalFrequency => frequency == null || decay == null
      ? null
      : math
          .sqrt(frequency! * frequency! + math.pow(decay! / (2 * math.pi), 2));
  double? beta(double? mass) =>
      mass == null || mass <= 0 || decay == null ? null : 2 * mass * decay!;
}

(double, double, double) line(List<double> x, List<double> y) {
  final mx = x.reduce((a, b) => a + b) / x.length;
  final my = y.reduce((a, b) => a + b) / y.length;
  var xx = 0.0, xy = 0.0, yy = 0.0;
  for (int i = 0; i < x.length; i++) {
    final dx = x[i] - mx, dy = y[i] - my;
    xx += dx * dx;
    xy += dx * dy;
    yy += dy * dy;
  }
  final slope = xx > 0 ? xy / xx : 0.0;
  return (my - slope * mx, slope, xx > 0 && yy > 0 ? xy * xy / (xx * yy) : 0.0);
}

Oscillation? analyzeOscillation(List<double> times, List<double?> values,
    {double? start, double? end, bool freeDecay = false}) {
  if (times.length != values.length || times.length < 3) return null;
  final steps = <double>[
    for (int i = 1; i < times.length; i++) times[i] - times[i - 1]
  ];
  if (steps.any((v) => v <= 0 || !v.isFinite)) return null;
  steps.sort();
  final dt = steps[steps.length ~/ 2];
  int a = 0, b = 0, run = 0;
  for (int i = 0; i <= times.length; i++) {
    final ok = i < times.length &&
        values[i] != null &&
        values[i]!.isFinite &&
        times[i] >= (start ?? times.first) &&
        times[i] <= (end ?? times.last);
    if (!ok || i > 0 && times[i] - times[i - 1] > 2.5 * dt) {
      if (i - run > b - a) {
        a = run;
        b = i;
      }
      run = ok ? i : i + 1;
    }
  }
  if (b - a < 8) return null;
  final x = times.sublist(a, b).map((t) => t - times[a]).toList();
  final y = values.sublist(a, b).cast<double>();
  final duration = x.last;
  final range = (y.reduce(math.max) - y.reduce(math.min)) / 2;
  final resolution = 1 / duration;
  final (intercept, slope, _) = line(x, y);
  final detrended =
      List.generate(x.length, (i) => y[i] - intercept - slope * x[i]);
  final weights =
      x.map((t) => 0.5 - 0.5 * math.cos(2 * math.pi * t / duration)).toList();
  final minF = math.max(.10, 3 / duration);
  final maxF = math.min(2.0, .4 / dt);
  final fs = <double>[], power = <double>[], amplitudes = <double>[];
  if (maxF > minF) {
    final step = resolution / 5;
    for (double f = minF; f <= maxF + 1e-10; f += step) {
      var cc = 0.0, ss = 0.0, cs = 0.0, cy = 0.0, sy = 0.0;
      for (int i = 0; i < x.length; i++) {
        final c = math.cos(2 * math.pi * f * x[i]),
            s = math.sin(2 * math.pi * f * x[i]),
            w = weights[i];
        cc += w * c * c;
        ss += w * s * s;
        cs += w * c * s;
        cy += w * c * detrended[i];
        sy += w * s * detrended[i];
      }
      final det = cc * ss - cs * cs;
      if (det <= 1e-12) continue;
      final u = (cy * ss - sy * cs) / det, v = (sy * cc - cy * cs) / det;
      fs.add(f);
      power.add(math.max(0, u * cy + v * sy));
      amplitudes.add(math.sqrt(u * u + v * v));
    }
  }
  double? frequency, amplitude, ratio, decay, r2;
  if (power.length >= 3) {
    final peak = power.reduce(math.max);
    final k = power.indexOf(peak);
    final sorted = List<double>.from(power)..sort();
    final floor = sorted[sorted.length ~/ 2];
    ratio = peak / math.max(1e-20, floor);
    if (peak > 1e-14 && ratio >= 5 && k > 0 && k < power.length - 1) {
      frequency = fs[k];
      amplitude = amplitudes[k];
    }
  }
  // Estimate exponential envelope only on a user-identified free decay interval.
  if (freeDecay && frequency != null) {
    final period = 1 / frequency;
    final positive = <int>[];
    for (int i = 1; i < detrended.length - 1; i++) {
      if (detrended[i] > 0 &&
          detrended[i] >= detrended[i - 1] &&
          detrended[i] > detrended[i + 1]) {
        if (positive.isEmpty || x[i] - x[positive.last] > .60 * period) {
          positive.add(i);
        } else if (detrended[i] > detrended[positive.last]) {
          positive[positive.length - 1] = i;
        }
      }
    }
    if (positive.length >= 4) {
      final peakTimes = positive.map((i) => x[i]).toList();
      final logPeaks = positive.map((i) => math.log(detrended[i])).toList();
      final (_, s, fit) = line(peakTimes, logPeaks);
      final consistent = List.generate(
              positive.length - 1, (i) => peakTimes[i + 1] - peakTimes[i])
          .every((d) => d >= .75 * period && d <= 1.25 * period);
      final descending = List.generate(
              positive.length - 1, (i) => logPeaks[i + 1] <= logPeaks[i] + .08)
          .every((ok) => ok);
      if (consistent &&
          descending &&
          s < 0 &&
          fit >= .90 &&
          logPeaks.first - logPeaks.last >= .15) {
        decay = -s;
        r2 = fit;
      }
    }
  }
  return Oscillation(times[a], times[b - 1], b - a, range, frequency, amplitude,
      resolution, ratio, fs, power, decay, r2);
}
