import 'dart:convert';
import 'axis_motion.dart';
import 'dart:io';
import 'dart:ui';
import 'package:path_provider/path_provider.dart';

/// Times are decoder presentation timestamps in microseconds, coordinates are
/// normalized to the upright preview, camera shifts use preview pixels.
class MotionResult {
  MotionResult(this.name, this.width, this.height, this.times, this.rows,
      this.camera, this.recoveries, this.comparison, this.anchors, this.created,
      {this.betaSetup, this.standingFit, this.contourTip = false, this.axis}) {
    if (width < 2 ||
        height < 2 ||
        times.length < 2 ||
        times.length != rows.length ||
        times.length != camera.length ||
        times.first != 0 ||
        recoveries.length != 4 ||
        comparison.isNotEmpty && comparison.length != 4 ||
        rows.first.contains(null) ||
        rows.any((r) => r.length != 4) ||
        times
            .asMap()
            .entries
            .any((e) => e.key > 0 && e.value <= times[e.key - 1])) {
      throw const FormatException('Повреждены результаты');
    }
  }
  final int width, height;
  final String name;
  final bool contourTip;
  final AxisMotion? axis;
  final DateTime created;
  final List<int> times, recoveries, comparison;
  final List<List<Offset?>> rows;
  final List<Offset?> camera;
  final Map anchors;
  final Map<String, dynamic>? betaSetup, standingFit;
  int get complete => rows.where((r) => !r.contains(null)).length;
  int get reliable => camera.skip(1).whereType<Offset>().length;
  int get returns => recoveries.reduce((a, b) => a + b);
  int get firstLost => rows.indexWhere((r) => r.contains(null));
  int get edits => anchors.entries
      .where((e) => e.key != '0')
      .fold<int>(0, (n, e) => n + (e.value as Map).length);
  Offset? delta(int i, int id, bool stabilize) {
    final pt = rows[i][id];
    final shift = stabilize ? camera[i] : Offset.zero;
    if (pt == null || shift == null) return null;
    final d = pt - rows.first[id]!;
    return Offset(d.dx * (width - 1), d.dy * (height - 1)) - shift;
  }

  Map<String, dynamic> toJson() {
    List<double>? xy(Offset? p) => p == null ? null : [p.dx, p.dy];
    return {
      'version': 1,
      'name': name,
      'width': width,
      'height': height,
      'times': times,
      'rows': rows.map((r) => r.map(xy).toList()).toList(),
      'camera': camera.map(xy).toList(),
      'recoveries': recoveries,
      'comparison': comparison,
      'anchors': anchors,
      'created': created.toIso8601String(),
      if (contourTip) 'contour': true,
      if (axis != null) 'support48': axis!.toJson(),
      if (betaSetup != null) 'beta_setup': betaSetup,
      if (standingFit != null) 'standing_fit': standingFit,
    };
  }

  factory MotionResult.fromJson(Map data) {
    if (data['version'] != 1) throw const FormatException();
    Offset? xy(dynamic p) => p == null
        ? null
        : Offset((p[0] as num).toDouble(), (p[1] as num).toDouble());
    return MotionResult(
        data['name'],
        data['width'],
        data['height'],
        (data['times'] as List).cast<int>(),
        (data['rows'] as List)
            .map((r) => (r as List).map(xy).toList())
            .toList(),
        (data['camera'] as List).map(xy).toList(),
        (data['recoveries'] as List).cast<int>(),
        (data['comparison'] as List).cast<int>(),
        data['anchors'],
        DateTime.parse(data['created']),
        contourTip: data['contour'] == true,
        axis: AxisMotion.parse(data['support48'],
            (data['times'] as List).length, data['width'], data['height']),
        standingFit: data['standing_fit'] is Map
            ? Map<String, dynamic>.from(data['standing_fit'] as Map)
            : null,
        betaSetup: data['beta_setup'] is Map
            ? Map<String, dynamic>.from(data['beta_setup'] as Map)
            : null);
  }
}

class MotionArchive {
  MotionArchive([this.directory]);
  final Directory? directory;
  Future<Directory> _folder() async =>
      directory ??
      Directory(
          '${(await getApplicationSupportDirectory()).path}/tree-results-v1');

  Future<File> save(MotionResult result) async {
    final dir = await _folder();
    await dir.create(recursive: true);
    final path = '${dir.path}/${DateTime.now().microsecondsSinceEpoch}.json';
    final tmp = File('$path.tmp');
    try {
      await tmp.writeAsString(jsonEncode(result.toJson()), flush: true);
      return await tmp.rename(path);
    } finally {
      if (await tmp.exists()) await tmp.delete();
    }
  }

  Future<List<File>> list() async {
    final dir = await _folder();
    if (!await dir.exists()) return [];
    final files = await dir
        .list(followLinks: false)
        .where((f) => f is File && f.path.endsWith('.json'))
        .cast<File>()
        .toList();
    return files..sort((a, b) => b.path.compareTo(a.path));
  }

  Future<MotionResult> read(File f) async =>
      MotionResult.fromJson(jsonDecode(await f.readAsString()));
}
