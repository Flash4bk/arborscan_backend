import 'oscillation.dart';

/// CSV with an explicit seconds column relative to the beginning of the video.
/// One or more acceleration channels. No automatic time alignment.
class SensorSeries {
  SensorSeries(this.times, this.names, this.channels);
  final List<double> times;
  final List<String> names;
  final List<List<double?>> channels;

  factory SensorSeries.parse(String input) {
    final lines = input
        .replaceFirst('\ufeff', '')
        .split(RegExp(r'\r?\n'))
        .where((line) => line.trim().isNotEmpty)
        .toList();
    if (lines.length < 9 || lines.length > 30000) {
      throw const FormatException(
          'Недостаточно данных или слишком длинная запись.');
    }
    final header = lines.first.split(',').map((v) => v.trim()).toList();
    if (header.length < 2 || header.length > 9 || header.first != 'time_s') {
      throw const FormatException(
          'Нужны столбцы time_s,Ax,Ay,Az или time_s,acc.');
    }
    final times = <double>[];
    final data = List.generate(header.length - 1, (_) => <double?>[]);
    for (final line in lines.skip(1)) {
      final row = line.split(',');
      if (row.length != header.length) {
        throw const FormatException('Разное число столбцов.');
      }
      final time = double.tryParse(row.first.trim());
      if (time == null ||
          !time.isFinite ||
          times.isNotEmpty && time <= times.last) {
        throw const FormatException(
            'Время должно возрастать и быть указано в секундах.');
      }
      times.add(time);
      for (int j = 0; j < data.length; j++) {
        final s = row[j + 1].trim();
        final value = double.tryParse(s);
        if (s.isNotEmpty && (value == null || !value.isFinite)) {
          throw const FormatException('Некорректное ускорение.');
        }
        data[j].add(value);
      }
    }
    return SensorSeries(times, header.sublist(1), data);
  }

  /// Pick the channel with the largest band-limited peak energy, independently
  /// of the video estimate. The user can instead choose an individual axis.
  int bestAxis(double start, double end) {
    int best = 0;
    double power = -1;
    for (int i = 0; i < names.length; i++) {
      final a = analyzeOscillation(times, channels[i], start: start, end: end);
      if (a?.frequency == null) continue;
      final p = a!.powers.reduce((a, b) => a > b ? a : b);
      if (p > power) {
        best = i;
        power = p;
      }
    }
    return best;
  }
}
