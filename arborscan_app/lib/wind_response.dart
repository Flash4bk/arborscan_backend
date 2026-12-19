import 'dart:math' as math;
import 'motion_result.dart';
import 'motion_sensor.dart';
import 'standing_tree_model.dart';

/// X movement about its own mean. No still-air position is implied.
class WindObservation {
  const WindObservation(
      this.label, this.speed, this.sd, this.range, this.frames,
      {this.referenceSd,
      this.referenceRange,
      this.rmse,
      this.agreement,
      this.total,
      this.start});
  final String label;
  final double speed, sd, range;
  final double? referenceSd, referenceRange, rmse, agreement, start;
  final int frames;
  final int? total;

  double value(bool spread) => spread ? sd : range;
  double? reference(bool spread) => spread ? referenceSd : referenceRange;
}

double? windCorrelation(List<WindObservation> samples, bool spread,
    {bool reference = false}) {
  if (samples.length < 3) return null;
  double x = 0, y = 0, xx = 0, yy = 0, xy = 0;
  int n = 0;
  for (final p in samples) {
    final v = reference ? p.reference(spread) : p.value(spread);
    if (v == null) return null;
    final dx = p.speed - x, dy = v - y;
    n++;
    x += dx / n;
    y += dy / n;
    xx += dx * (p.speed - x);
    yy += dy * (v - y);
    xy += dx * (v - y);
  }
  if (xx < 1e-12 || yy < 1e-12) return null;
  final r = xy / math.sqrt(xx * yy);
  return r.isFinite ? r.clamp(-1.0, 1.0) : null;
}

WindHistory parseHorizontalWind(String csv) {
  final series = SensorSeries.parse(csv);
  if (series.names.join(',') != 'wind_x_m_s,wind_z_m_s') {
    throw const FormatException('Нужны столбцы time_s,wind_x_m_s,wind_z_m_s.');
  }
  if (series.channels.first.any((u) => u != null && u.abs() > 1e4)) {
    throw const FormatException('Проверьте единицы скорости ветра (м/с).');
  }
  return WindHistory.samples(series.times, series.channels.first);
}

/// Integral of |u_x|, with linear interpolation including any zero crossing.
/// Missing values and gaps over one second invalidate the entire interval.
double? meanHorizontalSpeed(WindHistory wind, double a, double b) {
  if (wind.isConstant || b <= a || !wind.covers(a, b)) return null;
  double prev = wind.at(a)!, t = a, area = 0;
  void add(double time, double u) {
    final sum = prev.abs() + u.abs();
    area +=
        (time - t) * .5 * (prev * u < 0 ? (prev * prev + u * u) / sum : sum);
    t = time;
    prev = u;
  }

  for (int j = 0; j < wind.times.length; j++) {
    final s = wind.times[j];
    if (s >= b) break;
    if (s > a) add(s, wind.speeds[j]!);
  }
  add(b, wind.at(b)!);
  return area / (b - a);
}

class WindWindows {
  const WindWindows(this.samples, this.skipped);
  final List<WindObservation> samples;
  final int skipped;
}

/// Non-overlapping windows [a,b). Require full camera coverage near both
/// boundaries, no manual reset and no frame loss in the selected channel.
WindWindows windWindows(MotionResult r, WindHistory wind,
    {required int point, required bool stable, required int seconds}) {
  if (!const [5, 10, 15, 30].contains(seconds) || point < 0 || point > 3) {
    throw const FormatException('Проверьте интервал и номер точки.');
  }
  final samples = <WindObservation>[];
  int skipped = 0, i = 0;
  if (r.times.last > 180000000) return const WindWindows([], 0);
  for (int a = 0; a + seconds <= r.times.last / 1e6 + .251; a += seconds) {
    final b = a + seconds;
    final speed = meanHorizontalSpeed(wind, a.toDouble(), b.toDouble());
    final x = <double>[];
    bool ok = true;
    double prev = a.toDouble();
    while (i < r.times.length && r.times[i] < b * 1000000) {
      final time = r.times[i] / 1e6;
      final v = r.delta(i, point, stable)?.dx;
      final edits = r.anchors['$i'];
      if (time - prev > .251 ||
          v == null ||
          !v.isFinite ||
          (i > 0 && edits is Map && edits.containsKey('$point'))) {
        ok = false;
      } else {
        x.add(v);
      }
      prev = time;
      i++;
    }
    if (speed == null || !ok || b - prev > .251 || x.length < seconds * 4) {
      skipped++;
      continue;
    }
    final mean = x.reduce((p, q) => p + q) / x.length;
    final sd = math.sqrt(
        x.fold<double>(0, (s, v) => s + (v - mean) * (v - mean)) /
            (x.length - 1));
    samples.add(WindObservation(
        '$a–$b с', speed, sd, x.reduce(math.max) - x.reduce(math.min), x.length,
        start: a.toDouble()));
  }
  return WindWindows(samples, skipped);
}
