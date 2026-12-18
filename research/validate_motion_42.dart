import 'dart:convert';
import 'dart:io';
import '../arborscan_app/lib/motion_consensus.dart';
import '../arborscan_app/lib/motion_sensor.dart';
import '../arborscan_app/lib/oscillation.dart';

void main(List<String> args) {
  if (args.isEmpty || args.length > 2) {
    stderr.writeln(
      'Usage: dart research/validate_motion_42.dart export.csv [sensor.csv]',
    );
    exitCode = 2;
    return;
  }
  final rows = File(
    args[0],
  ).readAsLinesSync().map((l) => l.split(',')).toList();
  final header = rows.removeAt(0);
  List<double?> col(String name) =>
      rows.map((r) => double.tryParse(r[header.indexOf(name)])).toList();
  final times = col('time_s').cast<double>();
  final channels = [
    for (var p = 2; p <= 4; p++)
      for (final axis in ['x', 'y']) col('relative_p${p}_${axis}_px'),
  ];
  final a = estimateSway((
    times: times,
    channels: channels,
    start: times.first,
    end: times.last,
  ));
  final result = <String, dynamic>{
    'file': File(args.first).uri.pathSegments.last,
    'hz': a?.hz,
    'full_interval_peak': a?.full,
    'blended': a?.blended,
    'start': a?.start,
    'end': a?.end,
    'points': a?.points,
    'first_half': a?.halfA,
    'second_half': a?.halfB,
    'quality': a?.quality,
    'competitor': a?.competitor,
    'subpixel': a?.subpixel,
  };
  if (args.length > 1 && a != null) {
    final s = SensorSeries.parse(File(args[1]).readAsStringSync());
    final axis = s.bestAxis(a.start, a.end);
    final ref = analyzeOscillation(
      s.times,
      s.channels[axis],
      start: a.start,
      end: a.end,
    );
    final hz = ref == null || ref.start - a.start > .20 || a.end - ref.end > .20
        ? null
        : ref.frequency;
    result.addAll({
      'axis': s.names[axis],
      'ref': hz,
      'error_hz': hz == null ? null : (hz - a.hz).abs(),
      'error_percent': hz == null ? null : 100 * (hz - a.hz).abs() / hz,
    });
    // Sensitivity to endpoint choice, same channel, no optimizing the result.
    final checks = <Map<String, double?>>[];
    for (final (left, right) in [(0.0, .1), (.05, .05), (.1, 0.0)]) {
      final duration = times.last - times.first;
      final w = estimateSway((
        times: times,
        channels: channels,
        start: times.first + duration * left,
        end: times.last - duration * right,
      ));
      final sensor = w == null
          ? null
          : analyzeOscillation(
              s.times,
              s.channels[axis],
              start: w.start,
              end: w.end,
            );
      final aligned =
          w != null &&
          sensor != null &&
          sensor.start - w.start <= .2 &&
          w.end - sensor.end <= .2;
      checks.add({
        'trim_start': left,
        'trim_end': right,
        'hz': w?.hz,
        'ref': aligned ? sensor.frequency : null,
      });
    }
    result['sensitivity'] = checks;
  }
  print(jsonEncode(result));
}
