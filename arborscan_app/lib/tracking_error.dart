import 'dart:math' as math;
import 'standing_tree_model.dart';
import 'motion_result.dart';

/// Repeatability proxy, in metres. Not a calibrated field error bound.
/// Only the common continuous training window is used, before fitting beta.
class TrackingError {
  const TrackingError(this.trainFrames, this.points, this.jitter, this.grid,
      this.metersPerPixel);
  final int trainFrames;
  final List<int> points;
  final List<double> jitter;
  final double grid, metersPerPixel;
  double get worst => jitter.reduce(math.max);
  double get meters => math.sqrt(2 * worst * worst + grid * grid);
  double get pixels => meters / metersPerPixel;
  Map<String, Object> toJson() => {
        'method': 'training_divided_difference_4_lag_1_2_v1',
        'train_frames': trainFrames,
        'point_ids': points,
        'per_point_position_jitter_m': jitter,
        'grid_allowance_m': grid,
        'estimated_displacement_error_m': meters,
        'estimated_displacement_error_px': pixels,
        'field_calibrated': false,
      };
}

TrackingError estimateTrackingError(
    StandingObservations o, double metersPerPixel,
    {required bool correctedCamera}) {
  final n = standingTrainFrames(o.times.length);
  if (!metersPerPixel.isFinite ||
      metersPerPixel <= 0 ||
      n < 22 ||
      o.points.isEmpty ||
      o.values.length != o.times.length) {
    throw const FormatException('Недостаточно данных для оценки погрешности.');
  }
  for (var i = 0; i < n; i++) {
    if (!o.times[i].isFinite ||
        (i > 0 &&
            (o.times[i] <= o.times[i - 1] ||
                o.times[i] - o.times[i - 1] > .6)) ||
        o.values[i].length != o.points.length ||
        o.values[i].any((v) => !v.isFinite)) {
      throw const FormatException('Проверьте время и координаты точек.');
    }
  }
  final jitter = List.filled(o.points.length, 0.0);
  // A fourth divided difference removes a local cubic motion at arbitrary
  // timestamps. Unit L2 norm gives unit gain for independent position noise.
  // Keep the larger RMS at adjacent and alternate frames for correlated jitter.
  for (final lag in [1, 2]) {
    final sums = List.filled(o.points.length, 0.0);
    final count = n - 4 * lag;
    for (var start = 0; start < count; start++) {
      final weights = List.generate(5, (i) {
        var product = 1.0;
        for (var j = 0; j < 5; j++) {
          if (i != j) {
            product *= o.times[start + i * lag] - o.times[start + j * lag];
          }
        }
        return 1.0 / product;
      });
      final norm2 = weights.fold<double>(0, (a, b) => a + b * b);
      for (var p = 0; p < sums.length; p++) {
        var residual = 0.0;
        for (var i = 0; i < 5; i++) {
          residual +=
              weights[i] * (o.values[start + i * lag][p] - o.values[start][p]);
        }
        sums[p] += residual * residual / norm2;
      }
    }
    for (var p = 0; p < sums.length; p++) {
      jitter[p] = math.max(jitter[p], math.sqrt(sums[p] / count));
    }
  }
  // Conservative resolution allowance: difference of two uniform half-pixel
  // rounding errors, and an additional pair for a moving camera. This is a
  // design allowance even for subpixel tracks, not an observed variance.
  final grid = metersPerPixel * math.sqrt((correctedCamera ? 2 : 1) / 6);
  final estimate = TrackingError(
      n, List.unmodifiable(o.points), jitter, grid, metersPerPixel);
  if (!estimate.meters.isFinite || estimate.meters <= 0) {
    throw const FormatException('Не удалось оценить разброс координат.');
  }
  return estimate;
}

/// Preview in native pixel coordinates, with no wind, size or height required.
/// Split at missing points, re-anchors and camera/timestamp discontinuities.
double? previewTrackingPixels(MotionResult result, int id,
    {required bool stable, required bool vertical}) {
  final t = result.times;
  final steps = [for (var i = 1; i < t.length; i++) t[i] - t[i - 1]]..sort();
  final gap = math.min(600000, 2.5 * steps[steps.length ~/ 2]);
  int start = 0, end = 0, run = 0;
  final samples = List.generate(t.length, (i) {
    final p = result.delta(i, id, stable && i != 0);
    return vertical ? p?.dy : p?.dx;
  });
  for (var i = 0; i <= t.length; i++) {
    final good = i < t.length && samples[i] != null;
    if (!good ||
        i > 0 &&
            (t[i] - t[i - 1] > gap ||
                (result.anchors['$i'] as Map?)?.containsKey('$id') == true)) {
      if (i - run > end - start) {
        start = run;
        end = i;
      }
      run = good ? i : i + 1;
    }
  }
  if (end - start < 32 || t[end - 1] - t[start] < 8000000) return null;
  final trace = StandingObservations([
    for (var i = start; i < end; i++) t[i] / 1e6
  ], const [], [
    id + 1
  ], [
    for (var i = start; i < end; i++) [samples[i]!]
  ]);
  try {
    return estimateTrackingError(trace, 1, correctedCamera: stable).pixels;
  } on FormatException {
    return null;
  }
}
