import 'dart:io';
import 'dart:math' as math;
import 'package:flutter/services.dart';
import 'package:path_provider/path_provider.dart';
import 'package:pdf/pdf.dart';
import 'package:pdf/widgets.dart' as pw;
import 'motion_result.dart';

const motionFiles = MethodChannel('arborscan/report_export');
String decimal(double? value, [int digits = 4]) =>
    value == null ? '' : value.toStringAsFixed(digits);
List<double> motionTimes(MotionResult r) =>
    r.times.map((t) => t / 1e6).toList();
List<double?> motionSignal(MotionResult r, int id, bool vertical, int mode) {
  return List.generate(r.rows.length, (i) {
    final p = r.delta(i, id, mode == 1);
    if (p == null) return null;
    final base = mode == 2 ? r.delta(i, 0, false) : null;
    if (mode == 2 && base == null) return null;
    final d = base == null ? p : p - base;
    return vertical ? d.dy : d.dx;
  });
}

String motionCsv(
    MotionResult r, List<double?> selected, List<(String, String)> summary) {
  String quote(String s) => '"${s.replaceAll('"', '""')}"';
  final columns = <List<double?>>[];
  final headers = <String>['time_s'];
  for (int mode = 0; mode < 3; mode++) {
    for (int id = 0; id < 4; id++) {
      for (final vertical in [false, true]) {
        headers.add('${[
          'raw',
          'stabilized',
          'relative'
        ][mode]}_p${id + 1}_${vertical ? 'y' : 'x'}_px');
        columns.add(motionSignal(r, id, vertical, mode));
      }
    }
  }
  headers.addAll([
    'selected_px',
    ...List.generate(summary.length, (i) => 'parameter_${i + 1}')
  ]);
  final b = StringBuffer('${headers.join(',')}\r\n');
  for (int i = 0; i < r.times.length; i++) {
    b.writeln([
      decimal(r.times[i] / 1e6, 6),
      ...columns.map((c) => decimal(c[i], 7)),
      decimal(selected[i], 7),
      ...summary.map((e) => i == 0 ? quote('${e.$1} = ${e.$2}') : '')
    ].join(','));
  }
  return b.toString();
}

pw.Widget pdfPlot(List<double> t, List<List<double?>> series,
    List<PdfColor> colors, String label) {
  final values = series.expand((r) => r.whereType<double>()).toList();
  final lo = values.isEmpty ? 0.0 : math.min(0.0, values.reduce(math.min));
  final hi = values.isEmpty ? 1.0 : math.max(.000001, values.reduce(math.max));
  final span = math.max(1e-8, hi - lo);
  final duration = math.max(1e-8, t.last - t.first);
  return pw.Column(crossAxisAlignment: pw.CrossAxisAlignment.start, children: [
    pw.Text('$label   ${decimal(lo, 2)} … ${decimal(hi, 2)}',
        style: const pw.TextStyle(fontSize: 10)),
    pw.CustomPaint(
        size: const PdfPoint(480, 104),
        painter: (canvas, size) {
          final w = size.x, h = size.y;
          canvas.setStrokeColor(PdfColors.grey400);
          canvas.setLineWidth(.5);
          canvas.drawLine(0, h * (-lo) / span, w, h * (-lo) / span);
          canvas.strokePath();
          for (int j = 0; j < series.length; j++) {
            canvas.setStrokeColor(colors[j]);
            canvas.setLineWidth(.8);
            double? px, py;
            for (int i = 0; i < t.length; i++) {
              final v = series[j][i];
              if (v == null) {
                px = null;
                py = null;
                continue;
              }
              final x = w * (t[i] - t.first) / duration,
                  y = h * (v - lo) / span;
              if (px != null) {
                canvas.drawLine(px, py!, x, y);
                canvas.strokePath();
              }
              px = x;
              py = y;
            }
          }
        }),
    pw.Row(
        mainAxisAlignment: pw.MainAxisAlignment.spaceBetween,
        children: [pw.Text(decimal(t.first, 2)), pw.Text(decimal(t.last, 2))]),
  ]);
}

Future<Uint8List> motionPdf(
    MotionResult r,
    int mode,
    List<(String, String)> summary,
    List<double> frequencies,
    List<double> powers) async {
  final font =
      pw.Font.ttf(await rootBundle.load('assets/fonts/DejaVuSans.ttf'));
  final doc = pw.Document(theme: pw.ThemeData.withFont(base: font, bold: font));
  final colors = [
    PdfColors.orange800,
    PdfColors.pink700,
    PdfColors.green700,
    PdfColors.blue700
  ];
  final t = motionTimes(r);
  doc.addPage(pw.MultiPage(
      pageFormat: PdfPageFormat.a4,
      margin: const pw.EdgeInsets.all(32),
      build: (_) => [
            pw.Text('ArborScan · Динамика дерева',
                style: const pw.TextStyle(fontSize: 19)),
            pw.Text(r.name),
            pw.SizedBox(height: 8),
            for (final item in summary)
              pw.Padding(
                  padding: const pw.EdgeInsets.only(bottom: 3),
                  child: pw.Text('${item.$1} — ${item.$2}',
                      style: const pw.TextStyle(fontSize: 10))),
            pw.SizedBox(height: 8),
            pw.Wrap(spacing: 10, children: [
              for (int j = 0; j < 4; j++)
                pw.Text('Точка ${j + 1}',
                    style: pw.TextStyle(color: colors[j], fontSize: 10))
            ]),
            for (final vertical in [false, true])
              pw.Padding(
                  padding: const pw.EdgeInsets.symmetric(vertical: 6),
                  child: pdfPlot(
                      t,
                      List.generate(
                          4, (id) => motionSignal(r, id, vertical, mode)),
                      colors,
                      '${vertical ? 'Y' : 'X'}, пиксели / с')),
            if (frequencies.length > 1)
              pdfPlot(frequencies, [powers], [PdfColors.teal700],
                  'Спектр, усл. ед. / Гц'),
            pw.Text(
                'Частота оценивается по движению в кадре. Собственная частота и β относятся к модели свободного затухания. Без массы β в кг/с недоступен. Результат зависит от фона, выбранной точки и качества видео.',
                style: const pw.TextStyle(fontSize: 9))
          ]));
  return doc.save();
}

Future<String?> saveMotionFile(String extension, List<int> bytes) async {
  final dir =
      Directory('${(await getTemporaryDirectory()).path}/report-export');
  await dir.create(recursive: true);
  final name =
      'ArborScan_motion_${DateTime.now().millisecondsSinceEpoch}.$extension';
  final f = File('${dir.path}/$name');
  await f.writeAsBytes(bytes, flush: true);
  try {
    return await motionFiles
        .invokeMethod<String>('save', {'path': f.path, 'name': name});
  } finally {
    if (await f.exists()) await f.delete();
  }
}
