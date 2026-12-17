import 'package:flutter/services.dart';

const motionLabels = [
  'Низ ствола',
  'Середина ствола',
  'Низ кроны',
  'Верх кроны'
];

Offset _point(List xy) =>
    Offset((xy[0] as num).toDouble(), (xy[1] as num).toDouble());

class MotionTree {
  MotionTree(Map data)
      : mask = data['mask'] as Uint8List,
        points =
            (data['points'] as List).map((p) => _point(p as List)).toList();
  final Uint8List mask;
  final List<Offset> points;
}

class MotionClip {
  MotionClip(Map data)
      : folder = data['folder'] as String,
        width = data['width'] as int,
        height = data['height'] as int,
        times = (data['times'] as List).cast<int>(),
        trees =
            (data['trees'] as List).map((e) => MotionTree(e as Map)).toList(),
        modelError = data['modelError'] == true {
    if (times.length < 2 ||
        times.first != 0 ||
        width <= 0 ||
        height <= 0 ||
        trees.any((tree) => tree.points.length != 4) ||
        times
            .asMap()
            .entries
            .any((e) => e.key > 0 && times[e.key - 1] >= e.value)) {
      throw const FormatException('Некорректная последовательность кадров.');
    }
    select(trees.isEmpty ? -1 : 0);
  }

  final String folder;
  final int width, height;
  final List<int>
      times; // decoder presentation timestamps, microseconds from first frame
  final List<MotionTree> trees;
  final bool modelError;
  final _manual = <int, Map<int, Offset>>{};
  final _undo = <(int, int, Offset?)>[];
  int tree = -1;
  int frame = 0;
  int selected = 0;
  bool get canUndo => _undo.isNotEmpty;
  bool get edited => _manual.isNotEmpty;
  List<List<Offset?>>? tracks;

  void select(int id) {
    tree = id;
    frame = selected = 0;
    _manual.clear();
    _undo.clear();
    tracks = null;
  }

  Offset? at(int index, int id) =>
      _manual[index]?[id] ??
      (index == 0 && tree >= 0 ? trees[tree].points[id] : tracks?[index][id]);

  bool manual(int id) => _manual[frame]?.containsKey(id) == true;

  bool get ready => List.generate(4, (id) => at(0, id)).every((p) => p != null);

  void place(Offset point) {
    _undo.add((frame, selected, _manual[frame]?[selected]));
    (_manual[frame] ??= {})[selected] = point;
    if (frame == 0 && !ready) {
      selected =
          List.generate(4, (id) => id).firstWhere((id) => at(0, id) == null);
    }
  }

  void undo() {
    final (index, id, previous) = _undo.removeLast();
    frame = index;
    selected = id;
    if (previous == null) {
      _manual[index]!.remove(id);
      if (_manual[index]!.isEmpty) _manual.remove(index);
    } else {
      _manual[index]![id] = previous;
    }
  }

  Map<String, Map<String, List<double>>> get anchors {
    final result = <String, Map<String, List<double>>>{};
    for (final i in {0, ..._manual.keys}) {
      final row = <String, List<double>>{};
      for (int id = 0; id < 4; id++) {
        final point = i == 0 ? at(0, id) : _manual[i]?[id];
        if (point != null) row['$id'] = [point.dx, point.dy];
      }
      result['$i'] = row;
    }
    return result;
  }

  void accept(List result) {
    if (result.length != times.length) throw const FormatException();
    final rows = result.map((r) {
      if (r is! List || r.length != 4) throw const FormatException();
      return r.map<Offset?>((p) {
        if (p == null) return null;
        final pt = _point(p as List);
        if (!pt.isFinite || pt.dx < 0 || pt.dx > 1 || pt.dy < 0 || pt.dy > 1) {
          throw const FormatException();
        }
        return pt;
      }).toList();
    }).toList();
    tracks = rows;
  }

  // Only surface the start of each gap, not every frame after a loss.
  int? get nextGap {
    final rows = tracks;
    if (rows == null) return null;
    for (int k = 1; k <= times.length; k++) {
      final i = (frame + k) % times.length;
      if (i == 0) continue;
      for (int j = 0; j < 4; j++) {
        if (rows[i][j] == null && rows[i - 1][j] != null) return i;
      }
    }
    return null;
  }

  void showGap() {
    final i = nextGap;
    if (i != null) {
      frame = i;
      selected = tracks![i].indexOf(null);
    }
  }
}

class MotionService {
  static const channel = MethodChannel('arborscan/tree_motion');
  Future<Map?> choose() => channel.invokeMapMethod('choose');
  Future<List?> track(MotionClip clip) =>
      channel.invokeListMethod('track', clip.anchors);
  Future<void> cancel() => channel.invokeMethod('cancel');
  Future<void> clear() => channel.invokeMethod('clear');
}
