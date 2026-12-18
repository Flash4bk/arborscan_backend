// Run with dart research/validate_motion_41.dart <export.csv> <sensor.csv>.
// The first 25 export columns contain time and the 24 numeric trajectories.
// The trailing metadata cells may be quoted and are deliberately ignored.
import 'dart:convert';
import 'dart:io';
import '../arborscan_app/lib/oscillation.dart';
import '../arborscan_app/lib/motion_sensor.dart';

void main(List<String> arguments) {
  if (arguments.length != 2) {
    stderr.writeln(
      'Usage: dart research/validate_motion_41.dart export.csv sensor.csv',
    );
    exitCode = 2;
    return;
  }
  final lines = File(arguments[0]).readAsLinesSync();
  final headers = lines.first.split(',').take(25).toList();
  if (headers.length != 25 || headers.first != 'time_s') {
    throw const FormatException('Unexpected motion export format');
  }
  final rows = lines
      .skip(1)
      .where((line) => line.isNotEmpty)
      .map((line) => line.split(',').take(25).toList())
      .toList();
  final times = rows.map((row) => double.parse(row.first)).toList();
  final sensor = SensorSeries.parse(File(arguments[1]).readAsStringSync());
  final axis = sensor.bestAxis(times.first, times.last);
  final comparisons = <Map<String, dynamic>>[];
  for (int j = 1; j < headers.length; j++) {
    final values = rows.map((row) => double.tryParse(row[j])).toList();
    final video = analyzeOscillation(times, values);
    final accelerometer = video == null
        ? null
        : analyzeOscillation(
            sensor.times,
            sensor.channels[axis],
            start: video.start,
            end: video.end,
          );
    final aligned =
        accelerometer != null &&
        video != null &&
        accelerometer.start - video.start <= .20 &&
        video.end - accelerometer.end <= .20;
    final ref = aligned ? accelerometer.frequency : null;
    final frequency = video?.frequency;
    final error = frequency == null || ref == null
        ? null
        : (frequency - ref).abs();
    comparisons.add({
      'series': headers[j],
      'frequency_hz': frequency,
      'period_s': video?.period,
      'range_amplitude_px': video?.rangeAmplitude,
      'harmonic_amplitude_px': video?.amplitude,
      'resolution_hz': video?.resolution,
      'frames': video?.count,
      'start_s': video?.start,
      'end_s': video?.end,
      'sensor_axis': sensor.names[axis],
      'sensor_hz': ref,
      'error_hz': error,
      'error_percent': error == null ? null : error / ref! * 100,
    });
  }
  stdout.writeln(const JsonEncoder.withIndent('  ').convert(comparisons));
}
