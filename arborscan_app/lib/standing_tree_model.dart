import 'dart:math' as math;

import 'beta_motion.dart';

typedef Matrix = List<List<double>>;
Matrix _matrix(int n, int m) => List.generate(n, (_) => List.filled(m, 0.0));
double _dot(List<double> a, List<double> b) {
  var sum = 0.0;
  for (var i = 0; i < a.length; i++) {
    sum += a[i] * b[i];
  }
  return sum;
}

List<double> _multiply(Matrix a, List<double> v) =>
    a.map((row) => _dot(row, v)).toList();

/// Diagonally scaled Cholesky for small symmetric positive definite systems.
/// A nearly singular system is rejected rather than regularized silently.
class _PositiveSystem {
  _PositiveSystem(Matrix a, {double tolerance = 1e-12}) {
    final n = a.length;
    scale = List.generate(n, (i) {
      final v = a[i][i];
      if (!v.isFinite || v <= 0) {
        throw const FormatException(
            'Матрица вырождена или потеряла устойчивость.');
      }
      return math.sqrt(v);
    });
    l = _matrix(n, n);
    for (var i = 0; i < n; i++) {
      for (var j = 0; j <= i; j++) {
        var v = a[i][j] / scale[i] / scale[j];
        for (var k = 0; k < j; k++) {
          v -= l[i][k] * l[j][k];
        }
        if (i == j) {
          if (!v.isFinite || v <= tolerance) {
            throw const FormatException(
                'Матрица вырождена или потеряла устойчивость.');
          }
          l[i][j] = math.sqrt(v);
        } else {
          l[i][j] = v / l[j][j];
        }
      }
    }
  }
  late final Matrix l;
  late final List<double> scale;
  List<double> solve(List<double> b) {
    final n = l.length;
    final y = List<double>.filled(n, 0), x = List<double>.filled(n, 0);
    for (var i = 0; i < n; i++) {
      var v = b[i] / scale[i];
      for (var j = 0; j < i; j++) {
        v -= l[i][j] * y[j];
      }
      y[i] = v / l[i][i];
    }
    for (var i = n - 1; i >= 0; i--) {
      var v = y[i];
      for (var j = i + 1; j < n; j++) {
        v -= l[j][i] * x[j];
      }
      x[i] = v / l[i][i];
    }
    return List.generate(n, (i) => x[i] / scale[i]);
  }
}

/// Parametric planar, initially vertical, slender stem. Small horizontal
/// deflections, circular sections, uniform E and density, crown mass and
/// aerodynamic load distributed uniformly over a declared crown interval.
class StandingTreeParameters {
  StandingTreeParameters({
    required this.stem,
    required this.elasticPa,
    required this.crownMassKg,
    required this.crownBottomM,
    required this.crownTopM,
    required this.structuralDampingRate,
    this.rootStiffnessNmRad,
    this.gravity = 9.81,
    this.bendingTerms = 2,
  }) {
    final numbers = [
      elasticPa,
      crownMassKg,
      crownBottomM,
      crownTopM,
      structuralDampingRate,
      gravity
    ];
    if (numbers.any((v) => !v.isFinite) ||
        elasticPa <= 0 ||
        crownMassKg <= 0 ||
        crownBottomM < 0 ||
        crownTopM <= crownBottomM ||
        crownTopM > height ||
        structuralDampingRate < 0 ||
        gravity < 0 ||
        bendingTerms < 2 ||
        bendingTerms > 4 ||
        rootStiffnessNmRad != null &&
            (!rootStiffnessNmRad!.isFinite || rootStiffnessNmRad! <= 0)) {
      throw const FormatException(
          'Проверьте параметры ствола, кроны, затухания и опоры.');
    }
  }
  final StemEstimate stem;
  final double elasticPa,
      crownMassKg,
      crownBottomM,
      crownTopM,
      structuralDampingRate,
      gravity;
  final double? rootStiffnessNmRad;
  final int bendingTerms;
  double get height => stem.profile.last.heightM;
  List<int> get powers => [
        if (rootStiffnessNmRad != null) 1,
        for (var i = 2; i < 2 + bendingTerms; i++) i
      ];
  Map<String, Object?> toJson() => {
        'stem': stem.toJson(),
        'elastic_modulus_pa': elasticPa,
        'crown_mass_kg': crownMassKg,
        'crown_bottom_m': crownBottomM,
        'crown_top_m': crownTopM,
        'crown_distribution': 'uniform_along_height',
        'structural_damping_rate_s_inv': structuralDampingRate,
        'structural_damping_model': 'mass_proportional',
        'base': rootStiffnessNmRad == null ? 'fixed' : 'rotational_spring',
        'root_rotational_stiffness_nm_rad': rootStiffnessNmRad,
        'gravity_m_s2': gravity,
        'basis_powers': powers,
      };
}

class StandingTreeModel {
  StandingTreeModel(this.parameters) {
    final n = parameters.powers.length;
    mass = _matrix(n, n);
    stiffness = _matrix(n, n);
    crownDrag = _matrix(n, n);
    crownForce = List.filled(n, 0);
    final p = parameters, profile = p.stem.profile;
    final suffix = List<double>.filled(profile.length, 0);
    final segmentVolumes = p.stem.segmentVolumes;
    for (var j = profile.length - 2; j >= 0; j--) {
      suffix[j] = suffix[j + 1] + segmentVolumes[j] * p.stem.densityKgM3;
    }
    final breaks = {
      ...profile.map((s) => s.heightM),
      p.crownBottomM,
      p.crownTopM
    }.toList()
      ..sort();
    const nodes = [
      -.9602898564975363,
      -.7966664774136267,
      -.5255324099163290,
      -.1834346424956498,
      .1834346424956498,
      .5255324099163290,
      .7966664774136267,
      .9602898564975363
    ];
    const weights = [
      .1012285362903763,
      .2223810344533745,
      .3137066458778873,
      .3626837833783620,
      .3626837833783620,
      .3137066458778873,
      .2223810344533745,
      .1012285362903763
    ];
    final crownLength = p.crownTopM - p.crownBottomM;
    for (var k = 0; k < breaks.length - 1; k++) {
      final a = breaks[k], b = breaks[k + 1], half = (b - a) / 2;
      for (var g = 0; g < nodes.length; g++) {
        final z = (a + b) / 2 + half * nodes[g], w = half * weights[g];
        var segment = 0;
        while (
            segment < profile.length - 2 && z > profile[segment + 1].heightM) {
          segment++;
        }
        final s0 = profile[segment], s1 = profile[segment + 1];
        final d = s0.diameterM +
            (s1.diameterM - s0.diameterM) *
                (z - s0.heightM) /
                (s1.heightM - s0.heightM);
        final area = math.pi * d * d / 4,
            inertia = math.pi * d * d * d * d / 64;
        final inCrown = z >= p.crownBottomM && z <= p.crownTopM;
        final crownAbove =
            ((p.crownTopM - z) / crownLength).clamp(0, 1) * p.crownMassKg;
        final stemAbove = suffix[segment + 1] +
            p.stem.densityKgM3 *
                math.pi *
                (s1.heightM - z) /
                12 *
                (d * d + d * s1.diameterM + s1.diameterM * s1.diameterM);
        final axial = p.gravity * (stemAbove + crownAbove);
        final phi = shape(z),
            slope = _shapeDerivative(z, 1),
            curvature = _shapeDerivative(z, 2);
        final density = p.stem.densityKgM3 * area +
            (inCrown ? p.crownMassKg / crownLength : 0);
        for (var i = 0; i < n; i++) {
          if (inCrown) crownForce[i] += w * phi[i] / crownLength;
          for (var j = 0; j < n; j++) {
            mass[i][j] += w * density * phi[i] * phi[j];
            stiffness[i][j] += w *
                (p.elasticPa * inertia * curvature[i] * curvature[j] -
                    axial * slope[i] * slope[j]);
            if (inCrown) crownDrag[i][j] += w * phi[i] * phi[j] / crownLength;
          }
        }
      }
    }
    if (p.rootStiffnessNmRad != null) {
      stiffness[0][0] += p.rootStiffnessNmRad! / (p.height * p.height);
    }
    // A non-positive tangent stiffness is outside this standing, small-motion model.
    _PositiveSystem(mass);
    _PositiveSystem(stiffness);
  }
  final StandingTreeParameters parameters;
  late final Matrix mass, stiffness, crownDrag;
  late final List<double> crownForce;
  int get size => mass.length;
  List<double> shape(double height) => _shapeDerivative(height, 0);
  List<double> _shapeDerivative(double height, int order) {
    final h = parameters.height, s = height / h;
    return [
      for (final power in parameters.powers)
        if (power < order)
          0.0
        else
          math.pow(s, power - order).toDouble() *
              (order == 0
                  ? 1.0
                  : order == 1
                      ? power / h
                      : power * (power - 1) / (h * h)),
    ];
  }

  Matrix damping(double beta) => List.generate(
      size,
      (i) => List.generate(
          size,
          (j) =>
              parameters.structuralDampingRate * mass[i][j] +
              beta * crownDrag[i][j]));
  double staticDisplacement(double height, double forceAtTip) {
    final loads = shape(parameters.height).map((s) => s * forceAtTip).toList();
    return _dot(shape(height), _PositiveSystem(stiffness).solve(loads));
  }

  /// State acceleration for independent integration/validation.
  List<double> acceleration(
      List<double> q, List<double> v, double wind, double beta) {
    final kq = _multiply(stiffness, q), cv = _multiply(damping(beta), v);
    return _PositiveSystem(mass).solve(List.generate(
        size, (i) => beta * crownForce[i] * wind - kq[i] - cv[i]));
  }
}

class WindHistory {
  WindHistory.constant(double speed)
      : times = const [],
        speeds = [speed] {
    if (!speed.isFinite) {
      throw const FormatException('Неверная скорость ветра.');
    }
  }
  WindHistory.samples(List<double> t, List<double?> u)
      : times = List.unmodifiable(t),
        speeds = List.unmodifiable(u) {
    if (t.length < 2 ||
        t.length != u.length ||
        t.length > 30000 ||
        t.any((v) => !v.isFinite) ||
        u.any((v) => v != null && !v.isFinite)) {
      throw const FormatException('Некорректный ряд ветра.');
    }
    for (var i = 1; i < t.length; i++) {
      if (t[i] <= t[i - 1]) {
        throw const FormatException('Время ветра должно возрастать.');
      }
    }
  }
  final List<double> times;
  final List<double?> speeds;
  bool get isConstant => times.isEmpty;

  /// Dynamic wind is interpolated only inside measured data, with at most
  /// one second between readings. Missing time windows stay unavailable.
  double? at(double t) {
    if (isConstant) return speeds.first;
    if (t < times.first - 1e-8 || t > times.last + 1e-8) return null;
    if (t <= times.first) return speeds.first;
    if (t >= times.last) return speeds.last;
    var lo = 0, hi = times.length - 1;
    while (hi - lo > 1) {
      final mid = (lo + hi) ~/ 2;
      if (times[mid] <= t) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    if ((t - times[lo]).abs() < 1e-8) return speeds[lo];
    final dt = times[hi] - times[lo];
    final left = speeds[lo], right = speeds[hi];
    if (dt > 1.00000001 || left == null || right == null) return null;
    return left + (right - left) * (t - times[lo]) / dt;
  }

  bool covers(double a, double b) {
    if (isConstant) return true;
    if (at(a) == null || at(b) == null) return false;
    for (var i = 1; i < times.length; i++) {
      if (times[i - 1] >= b) break;
      if (times[i] > a &&
          (times[i] - times[i - 1] > 1.00000001 ||
              speeds[i - 1] == null ||
              speeds[i] == null)) {
        return false;
      }
    }
    return true;
  }

  Map<String, Object?> toJson() => isConstant
      ? {'method': 'constant_assumption', 'speed_x_m_s': speeds.first}
      : {
          'method': 'synchronized_samples',
          'time_s': times,
          'speed_x_m_s': speeds
        };
}

class StandingObservations {
  StandingObservations(this.times, this.heights, this.points, this.values);
  final List<double> times, heights;
  final List<int> points;
  final Matrix values; // frame by selected point, displacement from first frame
  double get duration => times.last - times.first;
  Map<String, Object> toJson() => {
        'time_s': times,
        'heights_m': heights,
        'point_ids': points,
        'displacement_x_m': values
      };
}

/// Select a common uninterrupted window of the existing calibrated tracks.
/// Manual anchors start new segments; camera gaps/large frame gaps are not bridged.
StandingObservations selectStandingObservations({
  required MetricMotion metric,
  required List<int> ids,
  required List<double> heights,
  required WindHistory wind,
  required double start,
  required double end,
}) {
  if (metric.result.contourTip && ids.contains(3)) {
    throw const FormatException('Точка силуэта непригодна для подбора β.');
  }
  final t = metric.times;
  if (ids.length < 2 ||
      ids.length > 4 ||
      ids.toSet().length != ids.length ||
      ids.length != heights.length ||
      ids.any((i) => i < 0 || i >= 4) ||
      !start.isFinite ||
      !end.isFinite ||
      start >= end) {
    throw const FormatException(
        'Выберите минимум две разные контрольные точки и интервал.');
  }
  final steps = [for (var i = 1; i < t.length; i++) t[i] - t[i - 1]]..sort();
  final gap = 2.5 * steps[steps.length ~/ 2];
  int a = 0, b = 0, run = 0;
  for (var i = 0; i <= t.length; i++) {
    final good = i < t.length &&
        t[i] >= start &&
        t[i] <= end &&
        wind.at(t[i]) != null &&
        ids.every((id) => metric.tracks[id][i].position != null);
    final broken = i > 0 &&
        i < t.length &&
        (t[i] - t[i - 1] > gap ||
            ids.any((id) => metric.tracks[id][i].manual) ||
            !wind.covers(t[i - 1], t[i]));
    if (!good || broken) {
      if (i - run > b - a) {
        a = run;
        b = i;
      }
      run = good ? i : i + 1;
    }
  }
  if (b - a < 32 || t[b - 1] - t[a] < 8) {
    throw const FormatException(
        'Нужны минимум 8 секунд и 32 общих кадра без пропусков, правок и разрывов ветра.');
  }
  final initial = ids.map((id) => metric.tracks[id][a].position!.dx).toList();
  return StandingObservations(
      t.sublist(a, b), heights, ids.map((id) => id + 1).toList(), [
    for (var i = a; i < b; i++)
      [
        for (var j = 0; j < ids.length; j++)
          metric.tracks[ids[j]][i].position!.dx - initial[j]
      ]
  ]);
}

class StandingFitInput {
  StandingFitInput(
      {required this.parameters,
      required this.observations,
      required this.wind,
      required this.betaMax,
      required this.positionErrorM});
  final StandingTreeParameters parameters;
  final StandingObservations observations;
  final WindHistory wind;
  final double betaMax, positionErrorM;
}

/// Implicit trapezoidal integration of Mq''+(alpha*M+beta*D)q'+Kq=beta*b*u.
/// The transition is affine in initial q,v. All homogeneous basis states and
/// the forced state are integrated together for a candidate beta.
class _Step {
  _Step(StandingTreeModel m, double beta, double h) {
    final n = m.size, c = m.damping(beta);
    final a = List.generate(
        n,
        (i) => List.generate(
            n,
            (j) =>
                m.mass[i][j] +
                h * .5 * c[i][j] +
                h * h * .25 * m.stiffness[i][j]));
    final sys = _PositiveSystem(a);
    qToV = _matrix(n, n);
    vToV = _matrix(n, n);
    for (var j = 0; j < n; j++) {
      final q = sys.solve(List.generate(n, (i) => -h * m.stiffness[i][j]));
      final v = sys.solve(List.generate(
          n,
          (i) =>
              m.mass[i][j] -
              h * .5 * c[i][j] -
              h * h * .25 * m.stiffness[i][j]));
      for (var i = 0; i < n; i++) {
        qToV[i][j] = q[i];
        vToV[i][j] = v[i];
      }
    }
    force = sys.solve(m.crownForce.map((x) => beta * h * x).toList());
  }
  late final Matrix qToV, vToV;
  late final List<double> force;
}

class _State {
  _State(this.q, this.v);
  List<double> q, v;
  void advance(_Step step, double h, double u, bool forced) {
    final next = List.generate(
        v.length,
        (i) =>
            _dot(step.qToV[i], q) +
            _dot(step.vToV[i], v) +
            (forced ? step.force[i] * u : 0));
    q = List.generate(q.length, (i) => q[i] + h * .5 * (v[i] + next[i]));
    v = next;
  }
}

class _Candidate {
  _Candidate(this.beta, this.trainRmse, this.validationRmse, this.initial,
      this.predictions, this.trainFrames);
  final double beta, trainRmse, validationRmse;
  final List<double> initial;
  final Matrix predictions;
  final int trainFrames;
  Map<String, Object> summary() => {
        'beta_kg_s': beta,
        'train_rmse_m': trainRmse,
        'validation_rmse_m': validationRmse
      };
}

_Candidate _evaluate(StandingTreeModel model, StandingObservations obs,
    WindHistory wind, double beta, double maxStep) {
  final n = model.size, count = 2 * n, t = obs.times;
  final shapes = obs.heights.map(model.shape).toList();
  final states = [
    for (var k = 0; k < count; k++)
      _State(List.generate(n, (i) => k == i ? 1.0 : 0.0),
          List.generate(n, (i) => k == n + i ? 1.0 : 0.0)),
    _State(List.filled(n, 0), List.filled(n, 0)),
  ];
  final rows = <List<double>>[], forcing = <double>[], measured = <double>[];
  final cache = <int, _Step>{};
  for (var i = 0; i < t.length; i++) {
    if (i > 0) {
      final span = t[i] - t[i - 1],
          sub = (span / maxStep).ceil(),
          h = span / sub;
      final key = (h * 1e10).round();
      final step = cache.putIfAbsent(key, () => _Step(model, beta, h));
      for (var j = 0; j < sub; j++) {
        final left = t[i - 1] + j * h, right = j == sub - 1 ? t[i] : left + h;
        final u0 = wind.at(left), u1 = wind.at(right);
        if (u0 == null || u1 == null) {
          throw const FormatException('Пропуск в синхронном ряде ветра.');
        }
        for (var k = 0; k < states.length; k++) {
          states[k].advance(step, h, (u0 + u1) / 2, k == count);
        }
      }
    }
    for (var j = 0; j < shapes.length; j++) {
      final shape = shapes[j];
      final row = [
        for (var k = 0; k < count; k++)
          _dot(shape, states[k].q) - (k < n ? shape[k] : 0)
      ];
      final f = _dot(shape, states.last.q);
      if (!f.isFinite || row.any((v) => !v.isFinite)) {
        throw const FormatException('Численное решение не сходится.');
      }
      rows.add(row);
      forcing.add(f);
      measured.add(obs.values[i][j]);
    }
  }
  final trainFrames = standingTrainFrames(t.length),
      trainRows = trainFrames * shapes.length;
  final rhs = List.filled(count, 0.0), normal = _matrix(count, count);
  for (var i = 0; i < trainRows; i++) {
    final row = rows[i], y = measured[i] - forcing[i];
    for (var j = 0; j < count; j++) {
      rhs[j] += row[j] * y;
      for (var k = 0; k < count; k++) {
        normal[j][k] += row[j] * row[k];
      }
    }
  }
  final initial = _PositiveSystem(normal, tolerance: 1e-9).solve(rhs);
  var train = 0.0, validation = 0.0;
  final predictions = List.generate(
      t.length,
      (i) => List.generate(shapes.length, (j) {
            final k = i * shapes.length + j,
                pred = forcing[k] + _dot(rows[k], initial);
            final residual = pred - measured[k];
            if (i < trainFrames) {
              train += residual * residual;
            } else {
              validation += residual * residual;
            }
            return pred;
          }));
  final fit = math.sqrt(train / trainRows),
      test = math.sqrt(validation / (rows.length - trainRows));
  if (!fit.isFinite || !test.isFinite) {
    throw const FormatException('Невозможно сопоставить траектории.');
  }
  return _Candidate(beta, fit, test, initial, predictions, trainFrames);
}

int standingTrainFrames(int frames) => (frames * .70).floor();

class StandingFitResult {
  /// Read the stored fit, including rejected candidates, without re-running
  /// today's optimizer or replacing the original validation trajectory.
  factory StandingFitResult.fromJson(Map data, StandingFitInput input) {
    double finite(Object? v) {
      if (v is! num || !v.isFinite) throw const FormatException();
      return v.toDouble();
    }

    double? optional(String key) =>
        data[key] == null ? null : finite(data[key]);
    List<double> numbers(Object? v) => (v as List).map(finite).toList();
    final initial = numbers(data['initial_generalized_q_v']);
    final predictions = (data['predictions_x_m'] as List).map(numbers).toList();
    final frames = data['training_frames'] as int;
    final obs = input.observations;
    final profile = (data['search_profile'] as List)
        .map((r) => <String, Object>{
              for (final key in [
                'beta_kg_s',
                'train_rmse_m',
                'validation_rmse_m'
              ])
                key: finite(r[key])
            })
        .toList();
    final problems = List<String>.from(data['warnings'] as List);
    final beta = optional('beta_kg_s'),
        candidate = finite(data['best_candidate_kg_s']);
    if (frames != standingTrainFrames(obs.times.length) ||
        initial.length != input.parameters.powers.length * 2 ||
        predictions.length != obs.times.length ||
        predictions.any((r) => r.length != obs.points.length) ||
        profile.isEmpty ||
        candidate < 0 ||
        candidate > input.betaMax ||
        (beta != null && beta != candidate) ||
        (beta == null) != problems.isNotEmpty) {
      throw const FormatException('Повреждены результаты подбора.');
    }
    return StandingFitResult._(
        beta: beta,
        best: _Candidate(candidate, finite(data['train_rmse_m']),
            finite(data['validation_rmse_m']), initial, predictions, frames),
        lower: optional('noise_profile_lower_kg_s'),
        upper: optional('noise_profile_upper_kg_s'),
        problems: problems,
        profile: profile,
        integrationRmse: optional('integration_refinement_rmse_m'),
        basisRmse: optional('basis_refinement_rmse_m'));
  }

  StandingFitResult._(
      {required this.beta,
      required _Candidate best,
      required this.lower,
      required this.upper,
      required this.problems,
      required this.profile,
      required this.integrationRmse,
      required this.basisRmse})
      : _best = best;

  /// Null means the observations do not support a sufficiently resolved
  /// conditional aerodynamic estimate with the supplied model and noise.
  final double? beta, lower, upper, integrationRmse, basisRmse;
  final _Candidate _best;
  final List<String> problems;
  final List<Map<String, Object>> profile;
  double get candidate => _best.beta;
  double get trainRmse => _best.trainRmse;
  double get validationRmse => _best.validationRmse;
  int get trainFrames => _best.trainFrames;
  Matrix get predictions => _best.predictions;
  Map<String, Object?> toJson() => {
        'beta_kg_s': beta,
        'best_candidate_kg_s': candidate,
        'conditional': true,
        'noise_profile_lower_kg_s': lower,
        'noise_profile_upper_kg_s': upper,
        'train_rmse_m': trainRmse,
        'validation_rmse_m': validationRmse,
        'training_frames': trainFrames,
        'initial_generalized_q_v': _best.initial,
        'integration_refinement_rmse_m': integrationRmse,
        'basis_refinement_rmse_m': basisRmse,
        'warnings': problems,
        'search_profile': profile,
        'predictions_x_m': predictions,
      };
}

double _rmsDifference(Matrix a, Matrix b) {
  var sum = 0.0, count = 0;
  for (var i = 0; i < a.length; i++) {
    for (var j = 0; j < a[i].length; j++) {
      final d = a[i][j] - b[i][j];
      sum += d * d;
      count++;
    }
  }
  return math.sqrt(sum / count);
}

/// Estimate initial modal state separately for every beta, then minimize the
/// training displacement residual. The final 30% of frames are held out.
StandingFitResult fitStandingBeta(StandingFitInput input) {
  final p = input.parameters, obs = input.observations, wind = input.wind;
  final upper = input.betaMax, sigma = input.positionErrorM;
  if (!upper.isFinite ||
      upper <= 0 ||
      !sigma.isFinite ||
      sigma <= 0 ||
      obs.times.length < 32 ||
      obs.duration < 8 ||
      obs.duration > 180.001 ||
      obs.values.length != obs.times.length ||
      obs.heights.length < 2 ||
      obs.heights.length > 4 ||
      obs.points.length != obs.heights.length ||
      obs.values.any(
          (r) => r.length != obs.heights.length || r.any((v) => !v.isFinite)) ||
      obs.heights.any((z) => !z.isFinite || z < 0 || z > p.height) ||
      obs.heights.where((z) => z > 0).toSet().length < 2) {
    throw const FormatException(
        'Проверьте длительность, высоты точек, диапазон β и погрешность смещения.');
  }
  if (obs.times.any((t) => !t.isFinite) ||
      !wind.covers(obs.times.first, obs.times.last)) {
    throw const FormatException(
        'Нет непрерывных синхронных данных ветра на выбранном интервале.');
  }
  for (var i = 1; i < obs.times.length; i++) {
    if (obs.times[i] <= obs.times[i - 1] ||
        obs.times[i] - obs.times[i - 1] > .6) {
      throw const FormatException('Слишком большой разрыв временных меток.');
    }
  }
  final model = StandingTreeModel(p);
  final candidates = <double, _Candidate>{};
  _Candidate? evaluate(double b) {
    if (candidates.containsKey(b)) return candidates[b];
    try {
      final c = _evaluate(model, obs, wind, b, .04);
      // Do not retain trajectories for every grid point; keep only metadata
      // and the small initial state after the objective evaluation.
      final compact = _Candidate(
          c.beta, c.trainRmse, c.validationRmse, c.initial, [], c.trainFrames);
      candidates[b] = compact;
      return compact;
    } on FormatException {
      return null;
    }
  }

  final grid = <double>{
    0,
    upper,
    for (var k = 0; k <= 24; k++)
      upper * math.pow(10, -5 + 5 * k / 24).toDouble(),
    for (var k = 1; k < 16; k++) upper * k / 16,
  }.toList()
    ..sort();
  double loss(double b) => evaluate(b)?.trainRmse ?? double.infinity;
  for (final b in grid) {
    evaluate(b);
  }
  if (candidates.isEmpty) {
    throw const FormatException(
        'Начальное состояние и β не идентифицируются по этому видео.');
  }
  var best =
      candidates.values.reduce((a, b) => a.trainRmse <= b.trainRmse ? a : b);
  final index = grid.indexOf(best.beta);
  if (index > 0 && index < grid.length - 1) {
    var a = grid[index - 1], b = grid[index + 1];
    // Golden-section refinement around the best grid minimum.
    const ratio = .6180339887498949;
    var c = b - ratio * (b - a),
        d = a + ratio * (b - a),
        fc = loss(c),
        fd = loss(d);
    for (var i = 0; i < 18; i++) {
      if (fc < fd) {
        b = d;
        d = c;
        fd = fc;
        c = b - ratio * (b - a);
        fc = loss(c);
      } else {
        a = c;
        c = d;
        fc = fd;
        d = a + ratio * (b - a);
        fd = loss(d);
      }
    }
    best =
        candidates.values.reduce((a, b) => a.trainRmse <= b.trainRmse ? a : b);
  }
  final threshold = math.sqrt(best.trainRmse * best.trainRmse + sigma * sigma);
  // Locate the connected interval with residual increase ≤ one declared
  // noise variance. This is a sensitivity interval, not a confidence level.
  var sorted = candidates.keys.toList()..sort();
  var k = sorted.indexOf(best.beta), lo = k, hi = k;
  while (lo > 0 && candidates[sorted[lo - 1]]!.trainRmse <= threshold) {
    lo--;
  }
  while (hi < sorted.length - 1 &&
      candidates[sorted[hi + 1]]!.trainRmse <= threshold) {
    hi++;
  }
  double refine(double inside, double outside) {
    for (var i = 0; i < 12; i++) {
      final mid = (inside + outside) / 2;
      if (loss(mid) <= threshold) {
        inside = mid;
      } else {
        outside = mid;
      }
    }
    return inside;
  }

  final lower = lo == 0 ? sorted[lo] : refine(sorted[lo], sorted[lo - 1]);
  final high =
      hi == sorted.length - 1 ? sorted[hi] : refine(sorted[hi], sorted[hi + 1]);
  final problems = <String>[];
  if (lo == 0 || hi == sorted.length - 1 || high - lower > best.beta * .75) {
    problems.add(
        'Изменение β слабо различимо на фоне заданной погрешности или достигает границы поиска.');
  }
  if (sorted.take(lo).any((b) => candidates[b]!.trainRmse <= threshold) ||
      sorted.skip(hi + 1).any((b) => candidates[b]!.trainRmse <= threshold)) {
    problems.add('Есть несколько сопоставимых значений β.');
  }
  final coarse = _evaluate(model, obs, wind, best.beta, .04);
  final fine = _evaluate(model, obs, wind, best.beta, .02);
  final integrationRmse = _rmsDifference(coarse.predictions, fine.predictions);
  if (integrationRmse > sigma * .5) {
    problems.add('Результат заметно зависит от шага интегрирования.');
  }
  double? basisRmse;
  try {
    final refined = StandingTreeModel(StandingTreeParameters(
        stem: p.stem,
        elasticPa: p.elasticPa,
        crownMassKg: p.crownMassKg,
        crownBottomM: p.crownBottomM,
        crownTopM: p.crownTopM,
        structuralDampingRate: p.structuralDampingRate,
        rootStiffnessNmRad: p.rootStiffnessNmRad,
        gravity: p.gravity,
        bendingTerms: p.bendingTerms < 4 ? p.bendingTerms + 1 : 3));
    final ref = _evaluate(refined, obs, wind, best.beta, .02);
    basisRmse = _rmsDifference(fine.predictions, ref.predictions);
    if (basisRmse > sigma * 2) {
      problems.add('Траектория чувствительна к числу функций изгиба.');
    }
  } on FormatException {
    problems.add('Не удалось проверить уточнённую форму изгиба.');
  }
  if (fine.trainRmse > sigma * 3 || fine.validationRmse > sigma * 3) {
    problems.add(
        'Расхождение с видео превышает допустимую погрешность на обучающем или проверочном участке.');
  }
  if (fine.predictions.expand((r) => r).any((x) => x.abs() > .10 * p.height) ||
      obs.values.expand((r) => r).any((x) => x.abs() > .10 * p.height)) {
    problems.add('Слишком большие отклонения для модели малых изгибов.');
  }
  // Check initial absolute deflections too, since the observed displacements
  // use the first frame as zero.
  final initial = fine.initial.take(model.size).toList();
  if (List.generate(21, (i) => _dot(model.shape(p.height * i / 20), initial))
      .any((x) => x.abs() > .10 * p.height)) {
    problems
        .add('Начальное отклонение выходит за область модели малых изгибов.');
  }
  final initialAtPoints =
      obs.heights.map((z) => _dot(model.shape(z), initial)).toList();
  if (fine.predictions.any((row) => row
      .asMap()
      .entries
      .any((e) => (e.value + initialAtPoints[e.key]).abs() > .10 * p.height))) {
    problems
        .add('Абсолютное отклонение выходит за область модели малых изгибов.');
  }
  sorted = candidates.keys.toList()..sort();
  return StandingFitResult._(
      beta: problems.isEmpty ? fine.beta : null,
      best: fine,
      lower: lower,
      upper: high,
      problems: problems,
      profile: sorted.map((v) => candidates[v]!.summary()).toList(),
      integrationRmse: integrationRmse,
      basisRmse: basisRmse);
}

/// Forward control run with given initial state. Returns horizontal
/// displacements relative to the first simulated position at each height.
Matrix simulateStanding(
    StandingTreeModel model,
    WindHistory wind,
    List<double> times,
    List<double> heights,
    double beta,
    List<double> q0,
    List<double> v0,
    {double maxStep = .01}) {
  final s = _State(q0.toList(), v0.toList());
  final shape = heights.map(model.shape).toList(),
      initial = shape.map((v) => _dot(v, q0)).toList();
  final result = <List<double>>[];
  final cache = <int, _Step>{};
  for (var i = 0; i < times.length; i++) {
    if (i > 0) {
      final span = times[i] - times[i - 1],
          n = (span / maxStep).ceil(),
          h = span / n;
      final step =
          cache.putIfAbsent((h * 1e10).round(), () => _Step(model, beta, h));
      for (var j = 0; j < n; j++) {
        final a = times[i - 1] + j * h, b = j == n - 1 ? times[i] : a + h;
        s.advance(step, h, (wind.at(a)! + wind.at(b)!) / 2, true);
      }
    }
    result.add([
      for (var j = 0; j < shape.length; j++) _dot(shape[j], s.q) - initial[j]
    ]);
  }
  return result;
}
