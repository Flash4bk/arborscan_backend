/// All distances are on the upright preview grid. The fitted curve describes
/// the visible stem segment only. It must not be extrapolated to the treetop.
typedef AxisPoint = ({double x, double y});
typedef SupportRow = List<AxisPoint?>;

class AxisSample {
  const AxisSample(this.stem, this.crown, this.bow, this.local, this.stemCount,
      this.crownCount, this.linear, this.quadratic);
  final double? stem, crown, bow, local, linear, quadratic;
  final int stemCount, crownCount;

  double? shiftAt(double t) =>
      linear == null || t < 0 || t > 1 ? null : t * (linear! + quadratic! * t);
}

class AxisMotion {
  AxisMotion._(this.rows, this.span, this.origin);
  final List<SupportRow> rows;
  final double span, origin;
  late final List<AxisSample> samples =
      rows.map(_measure).toList(growable: false);

  static AxisMotion? parse(Object? raw, int count, int width, int height) {
    if (raw == null || raw is List && raw.isEmpty) return null;
    if (raw is! List || raw.length != count || raw.first is! List) {
      throw const FormatException('Повреждены дополнительные метки');
    }
    final size = (raw.first as List).length;
    if (size < 9 || size > 15) throw const FormatException();
    final rows = raw.map<SupportRow>((r) {
      if (r is! List || r.length != size) throw const FormatException();
      return r.map<AxisPoint?>((p) {
        if (p == null) return null;
        if (p is! List || p.length != 2 || p[0] is! num || p[1] is! num) {
          throw const FormatException();
        }
        final x = (p[0] as num).toDouble(), y = (p[1] as num).toDouble();
        if (!x.isFinite ||
            !y.isFinite ||
            x < 0 ||
            y < 0 ||
            x >= width ||
            y >= height) {
          throw const FormatException();
        }
        return (x: x, y: y);
      }).toList(growable: false);
    }).toList(growable: false);
    final first = rows.first;
    final ids = [
      for (int i = 0; i < 9; i++)
        if (first[i] != null) i
    ];
    if (!_covered(ids)) throw const FormatException();
    final lo = ids.first, hi = ids.last;
    final step = (first[lo]!.y - first[hi]!.y) / (hi - lo);
    final origin = first[lo]!.y + lo * step;
    if (step < 4 ||
        ids.any((i) => (first[i]!.y - origin + i * step).abs() > 1.1)) {
      throw const FormatException('Проверьте высоты меток на стволе');
    }
    return AxisMotion._(rows, 8 * step, origin);
  }

  List<Object> toJson() => [
        for (final r in rows)
          [
            for (final p in r)
              if (p == null) null else [p.x, p.y]
          ]
      ];

  static bool _covered(List<int> ids) => [0, 3, 6].every(
      (start) => ids.where((i) => i >= start && i < start + 3).length >= 2);

  static double _median(List<double> a) {
    a.sort();
    return (a[(a.length - 1) ~/ 2] + a[a.length ~/ 2]) / 2;
  }

  AxisSample _measure(SupportRow row) {
    final initial = rows.first;
    final dx = <int, double>{
      for (int i = 0; i < row.length; i++)
        if (row[i] != null && initial[i] != null) i: row[i]!.x - initial[i]!.x
    };
    final ids = dx.keys.where((i) => i < 9).toList();
    final branches = dx.keys.where((i) => i >= 9).map((i) => dx[i]!).toList();
    final center = branches.length >= 3 ? _median(branches) : null;
    final local = center == null
        ? null
        : _median(branches.map((x) => (x - center).abs()).toList());
    double level(int i) => (origin - initial[i]!.y) / span;
    // Fit dx=a+b*t+c*t² after centering t and t². Reject up to three
    // inconsistent strips. Require independent support at each height.
    while (_covered(ids)) {
      final n = ids.length;
      double avg(double Function(int) f) =>
          ids.fold(0.0, (s, i) => s + f(i)) / n;
      final mt = avg(level),
          mq = avg((i) => level(i) * level(i)),
          md = avg((i) => dx[i]!);
      double t(int i) => level(i) - mt;
      double q(int i) => level(i) * level(i) - mq;
      final tt = avg((i) => t(i) * t(i)),
          qq = avg((i) => q(i) * q(i)),
          tq = avg((i) => t(i) * q(i));
      final td = avg((i) => t(i) * (dx[i]! - md)),
          qd = avg((i) => q(i) * (dx[i]! - md));
      final det = tt * qq - tq * tq;
      if (det < 1e-8) break;
      final b = (td * qq - qd * tq) / det,
          c = (qd * tt - td * tq) / det,
          a = md - b * mt - c * mq;
      double residual(int i) =>
          (dx[i]! - a - b * level(i) - c * level(i) * level(i)).abs();
      final worst = ids.reduce((i, j) => residual(i) > residual(j) ? i : j);
      if (residual(worst) > .8) {
        ids.remove(worst);
        continue;
      }
      // Midpoint minus chord cancels both camera translation and linear tilt.
      final top = a + b + c;
      return AxisSample(b + c, center == null ? null : center - top, -c / 4,
          local, ids.length, branches.length, b, c);
    }
    return AxisSample(
        null, null, null, local, ids.length, branches.length, null, null);
  }
}
