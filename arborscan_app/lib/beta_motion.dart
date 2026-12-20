import 'dart:math' as math;
import 'dart:ui';

import 'motion_result.dart';
import 'tree_motion.dart';

/// Pixel positions are in the upright processed frame; physical axes are
/// horizontal right (x) and vertical up (z). The model is planar.
class VideoScale {
  VideoScale(this.lengthM, this.lengthPx, {this.start, this.end}) {
    if (!lengthM.isFinite ||
        lengthM <= 0 ||
        !lengthPx.isFinite ||
        lengthPx < 2 ||
        !metersPerPixel.isFinite ||
        metersPerPixel <= 0) {
      throw const FormatException(
          'Введите положительную длину и эталон не короче двух пикселей.');
    }
  }

  factory VideoScale.fromPoints(
      MotionResult r, double lengthM, Offset a, Offset b) {
    if ([
      a,
      b
    ].any((p) => !p.isFinite || p.dx < 0 || p.dx > 1 || p.dy < 0 || p.dy > 1)) {
      throw const FormatException('Обе отметки должны находиться в кадре.');
    }
    final d = b - a;
    return VideoScale(
        lengthM, Offset(d.dx * (r.width - 1), d.dy * (r.height - 1)).distance,
        start: a, end: b);
  }

  final double lengthM, lengthPx;
  final Offset? start, end;
  double get metersPerPixel => lengthM / lengthPx;
  Map<String, Object?> toJson() => {
        'length_m': lengthM,
        'length_px': lengthPx,
        'm_per_px': metersPerPixel,
        'reference_method': start == null
            ? 'manual_processed_frame_pixels'
            : 'marked_first_frame',
        if (start != null)
          'first_frame_normalized_endpoints': [
            [start!.dx, start!.dy],
            [end!.dx, end!.dy]
          ],
      };
}

class StemStation {
  const StemStation(this.heightM, this.diameterM);
  final double heightM, diameterM;
  Map<String, double> toJson() =>
      {'height_m': heightM, 'diameter_m': diameterM};
}

class StemEstimate {
  StemEstimate(List<StemStation> profile, this.densityKgM3)
      : profile = List.unmodifiable(profile) {
    if (profile.length < 2 ||
        profile.length > 32 ||
        profile.first.heightM != 0 ||
        profile.first.diameterM <= 0 ||
        !densityKgM3.isFinite ||
        densityKgM3 <= 0 ||
        profile.any((s) =>
            !s.heightM.isFinite || !s.diameterM.isFinite || s.diameterM < 0)) {
      throw const FormatException(
          'Проверьте высоту, диаметры и плотность ствола.');
    }
    for (var i = 1; i < profile.length; i++) {
      if (profile[i].heightM <= profile[i - 1].heightM ||
          (i < profile.length - 1 && profile[i].diameterM <= 0)) {
        throw const FormatException(
            'Высоты сечений должны возрастать, а диаметр внутренних сечений быть положительным.');
      }
    }
    if (!volumeM3.isFinite ||
        volumeM3 <= 0 ||
        !massKg.isFinite ||
        massKg <= 0) {
      throw const FormatException('Недопустимый объём или масса.');
    }
  }

  final List<StemStation> profile;
  final double densityKgM3;
  List<double> get segmentVolumes => [
        for (var i = 1; i < profile.length; i++)
          math.pi *
              (profile[i].heightM - profile[i - 1].heightM) /
              12 *
              (math.pow(profile[i - 1].diameterM, 2) +
                  profile[i - 1].diameterM * profile[i].diameterM +
                  math.pow(profile[i].diameterM, 2)),
      ];
  double get volumeM3 => segmentVolumes.reduce((a, b) => a + b);
  double get massKg => volumeM3 * densityKgM3;
  Map<String, Object> toJson() => {
        'method': 'piecewise_circular_frusta_v1',
        'profile': profile.map((p) => p.toJson()).toList(),
        'density_kg_m3': densityKgM3,
        'volume_m3': volumeM3,
        'stem_mass_kg': massKg,
        'segments': [
          for (var i = 0; i < segmentVolumes.length; i++)
            {
              'z0_m': profile[i].heightM,
              'z1_m': profile[i + 1].heightM,
              'volume_m3': segmentVolumes[i],
              'stem_mass_kg': segmentVolumes[i] * densityKgM3,
            }
        ],
      };
}

/// Approximate fresh wood density from the existing ArborScan research
/// reference (Справочник лесничего, 2003, с. 113–114). Values for groups
/// of species do not measure the density of an individual stem with bark.
const freshWoodDensity = <String, double>{
  'Сосна обыкновенная': 863,
  'Ель европейская': 794,
  'Берёза повислая': 878,
  'Дуб черешчатый': 1020,
  'Осина': 762,
  'Липа мелколистная': 792,
  'Клён остролистный': 862,
  'Тополь чёрный': 750,
  'Ясень обыкновенный': 924,
  'Ольха чёрная': 827,
};
const freshDensitySource =
    'Справочник лесничего, 2003, с. 113–114, справочная масса 1 м³ свежей древесины (для тополя — среднее М. М. Орлова)';

enum CameraReference { fixedCamera, correctedTranslation }

class KinematicSample {
  const KinematicSample(this.position, this.displacement, this.velocity,
      this.acceleration, this.manual);
  final Offset? position, displacement, velocity, acceleration;
  final bool manual;
  static List<double>? _vec(Offset? p) => p == null ? null : [p.dx, p.dy];
  Map<String, Object?> toJson() => {
        'position_xz_m': _vec(position),
        'displacement_xz_m': _vec(displacement),
        'velocity_xz_m_s': _vec(velocity),
        'acceleration_xz_m_s2': _vec(acceleration),
        'manual_anchor': manual,
      };
}

/// Fit a local quadratic in actual presentation timestamps. Scaling the time
/// offsets into [-1, 1] avoids an ill-conditioned matrix for short intervals.
(Offset, Offset)? _derivatives(List<double> t, List<Offset> y) {
  final scale = math.max(t.first.abs(), t.last.abs());
  if (scale <= 0 || !scale.isFinite) return null;
  final matrix = List.generate(3, (_) => List.filled(3, 0.0));
  final rhs = List.filled(3, Offset.zero);
  for (var i = 0; i < t.length; i++) {
    final u = t[i] / scale;
    final row = [1.0, u, u * u];
    for (var j = 0; j < 3; j++) {
      rhs[j] += (y[i] - y[2]) * row[j];
      for (var k = 0; k < 3; k++) {
        matrix[j][k] += row[j] * row[k];
      }
    }
  }
  for (var j = 0; j < 3; j++) {
    var best = j;
    for (var k = j + 1; k < 3; k++) {
      if (matrix[k][j].abs() > matrix[best][j].abs()) best = k;
    }
    if (matrix[best][j].abs() < 1e-10) return null;
    final row = matrix[j];
    matrix[j] = matrix[best];
    matrix[best] = row;
    final b = rhs[j];
    rhs[j] = rhs[best];
    rhs[best] = b;
    final pivot = matrix[j][j];
    for (var k = j; k < 3; k++) {
      matrix[j][k] /= pivot;
    }
    rhs[j] /= pivot;
    for (var i = 0; i < 3; i++) {
      if (i == j) continue;
      final factor = matrix[i][j];
      for (var k = j; k < 3; k++) {
        matrix[i][k] -= factor * matrix[j][k];
      }
      rhs[i] -= rhs[j] * factor;
    }
  }
  final v = rhs[1] / scale, a = rhs[2] * (2 / (scale * scale));
  return v.isFinite && a.isFinite ? (v, a) : null;
}

class MetricMotion {
  MetricMotion(this.result, this.scale, this.cameraReference)
      : times = result.times.map((v) => v / 1e6).toList() {
    final steps = [
      for (var i = 1; i < times.length; i++) times[i] - times[i - 1]
    ]..sort();
    final gap = 2.5 * steps[steps.length ~/ 2];
    final origin = result.rows.first[0]!;
    final s = scale.metersPerPixel;
    tracks = List.generate(4, (id) {
      final first = result.rows.first[id]!;
      final start = Offset((first.dx - origin.dx) * (result.width - 1) * s,
          (origin.dy - first.dy) * (result.height - 1) * s);
      final positions = List<Offset?>.generate(times.length, (i) {
        final d = result.delta(i, id,
            cameraReference == CameraReference.correctedTranslation && i != 0);
        if (d == null || !d.isFinite) return null;
        final p = start + Offset(d.dx * s, -d.dy * s);
        return p.isFinite ? p : null;
      });
      bool manual(int i) =>
          i > 0 && (result.anchors['$i'] as Map?)?.containsKey('$id') == true;
      return List.generate(times.length, (i) {
        final p = positions[i];
        (Offset, Offset)? derivatives;
        if (i >= 2 && i + 2 < times.length) {
          final window = positions.sublist(i - 2, i + 3);
          // No derivative across a missing frame, a large timestamp gap or a
          // manual anchor that may change the observed feature.
          final continuous = List.generate(4, (j) => i - 1 + j)
              .every((k) => times[k] - times[k - 1] <= gap && !manual(k));
          if (continuous && !window.contains(null)) {
            derivatives = _derivatives(
                times.sublist(i - 2, i + 3).map((t) => t - times[i]).toList(),
                window.cast<Offset>());
          }
        }
        return KinematicSample(p, p == null ? null : p - start, derivatives?.$1,
            derivatives?.$2, manual(i));
      });
    });
  }
  final MotionResult result;
  final VideoScale scale;
  final CameraReference cameraReference;
  final List<double> times;
  late final List<List<KinematicSample>> tracks;

  String csv() {
    final b = StringBuffer(
        'time_s,point,position_x_m,position_z_m,displacement_x_m,displacement_z_m,velocity_x_m_s,velocity_z_m_s,acceleration_x_m_s2,acceleration_z_m_s2,speed_m_s,manual_anchor\n');
    String number(double? v) => v == null ? '' : v.toStringAsPrecision(10);
    List<String> pair(Offset? p) => [number(p?.dx), number(p?.dy)];
    for (var i = 0; i < times.length; i++) {
      for (var id = 0; id < tracks.length; id++) {
        final p = tracks[id][i];
        b.writeln([
          times[i].toStringAsFixed(6),
          id + 1,
          ...pair(p.position),
          ...pair(p.displacement),
          ...pair(p.velocity),
          ...pair(p.acceleration),
          number(p.velocity?.distance),
          p.manual ? 1 : 0
        ].join(','));
      }
    }
    return b.toString();
  }

  Map<String, Object?> toJson(
          {required Map<String, dynamic> inputs,
          StemEstimate? stem,
          String? densitySource,
          String? geometrySource,
          double? pointOneHeightAboveGroundM,
          double? crownMassKg,
          double? elasticModulusPa,
          Map<String, Object?>? wind}) =>
      {
        'schema': 'arborscan-standing-tree-observation-v1',
        'experiment_type': 'standing_tree_planar_observation',
        'name': result.name,
        'analysis_created': result.created.toIso8601String(),
        'frame_dimensions_px': [result.width, result.height],
        'calibration': scale.toJson(),
        'coordinate_frame': {
          'origin': 'point_1_at_first_frame',
          'origin_height_above_ground_m': pointOneHeightAboveGroundM,
          'axes': ['x_right', 'z_up'],
          'camera_reference': cameraReference.name,
          'metric_assumption': 'constant_scale_same_plane_no_rotation_or_zoom',
        },
        'derivative_method':
            'local_quadratic_5_actual_timestamps_no_gap_or_anchor_crossing',
        'inputs': inputs,
        'stem': stem?.toJson(),
        'density_source': densitySource,
        'geometry_source': geometrySource,
        'crown_mass_kg': crownMassKg,
        'elastic_modulus_pa': elasticModulusPa,
        'wind': wind,
        'beta_kg_s': null,
        'points': [
          for (var id = 0; id < tracks.length; id++)
            {
              'id': id + 1,
              'label': motionLabels[id],
              if (id == 3 && result.contourTip) 'method': 'silhouette_extremum'
            }
        ],
        'frames': [
          for (var i = 0; i < times.length; i++)
            {
              'time_s': times[i],
              'raw_normalized_points': result.rows[i]
                  .map((p) => p == null ? null : [p.dx, p.dy])
                  .toList(),
              'camera_shift_px': result.camera[i] == null
                  ? null
                  : [result.camera[i]!.dx, result.camera[i]!.dy],
              'points': [
                for (var id = 0; id < tracks.length; id++)
                  tracks[id][i].toJson()
              ]
            }
        ],
      };
}
