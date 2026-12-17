import 'package:flutter/services.dart';
import 'package:image/image.dart' as im;
import 'package:pdf/pdf.dart';
import 'package:pdf/widgets.dart' as pw;
import 'report_export_data.dart';
import 'combined_reference.dart';
import 'science_section.dart';

// Approved A “Axis and crown”; exact path from assets/icons/forest_atlas.svg.
// Kept inline for the background isolate: export never needs a network font/logo.
const _atlasMarkSvg =
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
    '<g fill="none" stroke="#fffdf7" stroke-width="5" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M20 84V39L50 13l30 26v45M34 84V47l16-15 16 15v37M50 32v52M14 58h72"/></g></svg>';

Future<Uint8List> buildReportPdfInWorker(Map<String, dynamic> args) =>
    buildReportPdf(args['data'] as ReportExportData,
        partial: args['partial'] as bool, fontData: args['font'] as ByteData);

class ReportImages {
  final Uint8List? original, annotated, contour;
  final List<String> legend;
  const ReportImages(this.original, this.annotated, this.legend, this.contour);
}

const exportLineLabels = {
  'reference': 'Эталон',
  'tree': 'Высота дерева',
  'crown': 'Ширина кроны',
  'crown_height': 'Высота живой кроны',
  'trunk': 'Края сечения ствола',
  'trunk_axis': 'Ось участка ствола',
  'outline': 'Контур эталона',
};
const exportLineColors = [
  0x0059b3,
  0xc42b26,
  0x187d3d,
  0x973ca5,
  0xaa5500,
  0x006b70,
  0x454545
];
const exportColorNames = [
  'синий',
  'красный',
  'зелёный',
  'фиолетовый',
  'коричневый',
  'бирюзовый',
  'серый'
];

ReportImages prepareReportImages(ReportExportData data,
    {bool partial = false}) {
  im.Image? decode(Uint8List? bytes) {
    if (bytes == null) return null;
    if (bytes.length > 30 * 1024 * 1024) {
      throw const FormatException('Изображение слишком велико для PDF.');
    }
    final d = im.findDecoderForData(bytes);
    final info = d?.startDecode(bytes);
    if (info == null || info.width * info.height > 25000000) {
      throw const FormatException(
          'Фото повреждено или больше 25 МП. Повторите загрузку.');
    }
    return im.bakeOrientation(d!.decodeFrame(0)!);
  }

  final original = decode(data.photo);
  if (original == null && !partial) {
    throw const FormatException(
        'Исходное фото недоступно. Повторите загрузку или явно выберите неполный PDF.');
  }
  im.Image fit(im.Image image) => image.width > 1600 || image.height > 1600
      ? im.copyResize(image,
          width: image.width >= image.height ? 1600 : null,
          height: image.height > image.width ? 1600 : null)
      : image.clone();
  final ref = data.reference;
  final legend = <String>[];
  // Use the exact selected version's mask. A model preview is uniformly fitted
  // to 1600 px by v4; a correction must match the full oriented original.
  final mask = decode(data.mask);
  final modelMask = data.modelPreviewMask;
  if (mask != null && original != null) {
    final expected = modelPreviewSize(original.width, original.height);
    final exact =
        mask.width == original.width && mask.height == original.height;
    final fitted =
        modelMask && mask.width == expected[0] && mask.height == expected[1];
    if (!exact && !fitted) {
      throw const FormatException('Размер маски не соответствует оригиналу.');
    }
    if (modelMask && mask.numChannels != 4) {
      throw const FormatException(
          'Маска модели должна содержать прозрачность.');
    }
  }
  void drawMask(im.Image target) {
    if (mask == null || data.hiddenLayers.contains('mask')) return;
    final scaled = im.copyResize(mask,
        width: target.width,
        height: target.height,
        interpolation: im.Interpolation.nearest);
    for (final p in target) {
      final m = scaled.getPixel(p.x, p.y);
      final foreground =
          modelMask ? m.a > 0 : (m.r > 127 || m.g > 127 || m.b > 127);
      if (foreground) p.setRgb(p.r * 0.55, p.g * 0.55 + 110, p.b * 0.55);
    }
  }

  im.Image? overlay;
  if (original != null && ref.isNotEmpty) {
    if (ref['coordinates'] != 'normalized_oriented_image' ||
        ref['width'] != original.width ||
        ref['height'] != original.height) {
      throw const FormatException(
          'Разметка не соответствует размерам или ориентации исходного фото. PDF не создан.');
    }
    overlay = fit(original);
    drawMask(overlay);
    if (mask != null && !data.hiddenLayers.contains('mask')) {
      legend.add(modelMask
          ? 'Зелёная область — сохранённая маска модели всего дерева; это не отдельная маска кроны.'
          : 'Зелёная область — сохранённый исправленный контур.');
    }
    var index = 0;
    for (final entry in exportLineLabels.entries) {
      final color = exportLineColors[index++];
      final points = ref[entry.key] as List? ?? [];
      if (points.isEmpty) continue;
      for (final p in points) {
        if (p is! Map ||
            p['x'] is! num ||
            p['y'] is! num ||
            !(p['x'] as num).isFinite ||
            !(p['y'] as num).isFinite ||
            p['x'] < 0 ||
            p['x'] > 1 ||
            p['y'] < 0 ||
            p['y'] > 1) {
          throw const FormatException('Точки разметки повреждены.');
        }
      }
      if (data.hiddenLayers.contains(entry.key)) continue;
      final c =
          im.ColorRgb8((color >> 16) & 255, (color >> 8) & 255, color & 255);
      int x(dynamic p) => ((p['x'] as num) * (overlay!.width - 1)).round();
      int y(dynamic p) => ((p['y'] as num) * (overlay!.height - 1)).round();
      for (var i = 1;
          i < points.length + (entry.key == 'outline' ? 1 : 0);
          i++) {
        final a = points[i - 1], b = points[i % points.length];
        im.drawLine(overlay,
            x1: x(a), y1: y(a), x2: x(b), y2: y(b), color: c, thickness: 4);
      }
      for (final p in points) {
        im.drawCircle(overlay,
            x: x(p), y: y(p), radius: 4, color: c, antialias: true);
      }
      legend.add(
          '${exportColorNames[index - 1]} — ${entry.value}; точки (нормированные, округлены): ${points.map((p) => '(${exportNumber(p['x'])}; ${exportNumber(p['y'])})').join(' → ')}');
    }
  } else {
    final a = decode(data.annotation);
    if (a != null) {
      overlay = fit(a);
      legend.add(
          'Сохранённое изображение с разметкой выбранной версии; исходные точки могут отсутствовать.');
    }
  }
  im.Image? contour;
  if (mask != null && original != null && !data.hiddenLayers.contains('mask')) {
    contour = fit(original);
    drawMask(contour);
  }
  final hiddenLabels = <String>[
    if (mask != null && data.hiddenLayers.contains('mask')) 'Контур дерева',
    for (final entry in exportLineLabels.entries)
      if (data.hiddenLayers.contains(entry.key) &&
          ref[entry.key] is List &&
          (ref[entry.key] as List).isNotEmpty)
        entry.value,
  ];
  if (hiddenLabels.isNotEmpty) {
    legend.add(
        'Скрыты на фото: ${hiddenLabels.join(', ')}. Полные измерения сохранены.');
  }
  return ReportImages(
      original == null
          ? null
          : Uint8List.fromList(im.encodeJpg(fit(original), quality: 90)),
      overlay == null ? null : Uint8List.fromList(im.encodePng(overlay)),
      legend,
      contour == null ? null : Uint8List.fromList(im.encodePng(contour)));
}

Future<Uint8List> buildReportPdf(ReportExportData data,
    {bool partial = false, DateTime? generatedAt, ByteData? fontData}) async {
  final font = pw.Font.ttf(
      fontData ?? await rootBundle.load('assets/fonts/DejaVuSans.ttf'));
  final images = prepareReportImages(data, partial: partial);
  final pdf = pw.Document(
      title: 'ArborScan — отчёт об обследовании дерева', author: 'ArborScan');
  final theme = pw.ThemeData.withFont(
      base: font, bold: font, italic: font, boldItalic: font);
  const green = PdfColor.fromInt(0xff263d2c);
  const paper = PdfColor.fromInt(0xfff5f4ea);
  const olive = PdfColor.fromInt(0xff657147);
  const accent = PdfColor.fromInt(0xffdce7b8);
  pw.Widget text(String value) => pw.Padding(
      padding: const pw.EdgeInsets.only(bottom: 5),
      child: pw.Text(exportText(value),
          style:
              const pw.TextStyle(fontSize: 10, lineSpacing: 2, color: green)));
  pw.Widget heading(String value) => pw.Header(
      level: 1,
      child: pw.Text(value,
          style: pw.TextStyle(
              fontSize: 15, color: green, fontWeight: pw.FontWeight.bold)));
  pw.Widget image(Uint8List bytes) => pw.Center(
      child: pw.SizedBox(
          height: 340,
          width: 490,
          child: pw.Image(pw.MemoryImage(bytes), fit: pw.BoxFit.contain)));
  List<pw.Widget> metricWidgets(ExportMetric metric) {
    // Keep label/value, source and a short opening explanation together.
    // An arbitrarily long saved explanation may continue on later pages,
    // without forcing an over-height unbreakable widget or discarding text.
    final explanation = metric.limitation;
    var split = explanation.length;
    if (split > 220) {
      final boundary = explanation.lastIndexOf(' ', 220);
      split = boundary > 0 ? boundary : 220;
    }
    return [
      pw.Inseparable(
          child: pw.Column(
        crossAxisAlignment: pw.CrossAxisAlignment.start,
        children: [
          pw.Table(
            border: pw.TableBorder.all(color: accent),
            columnWidths: {
              0: const pw.FlexColumnWidth(3),
              1: const pw.FlexColumnWidth(1)
            },
            children: [
              pw.TableRow(
                decoration: const pw.BoxDecoration(color: accent),
                children: [
                  pw.Padding(
                      padding: const pw.EdgeInsets.all(7),
                      child: pw.Text(metric.label)),
                  pw.Padding(
                      padding: const pw.EdgeInsets.all(7),
                      child: pw.Text(metric.display)),
                ],
              )
            ],
          ),
          text('Источник / метод: ${metric.source}'),
          text(explanation.substring(0, split)),
        ],
      )),
      if (split < explanation.length)
        text(explanation.substring(split).trimLeft()),
    ];
  }

  final s = data.snapshot;
  pdf.addPage(pw.MultiPage(
      pageTheme: pw.PageTheme(
          pageFormat: PdfPageFormat.a4,
          theme: theme,
          margin: const pw.EdgeInsets.all(36),
          buildBackground: (_) => pw.FullPage(
              ignoreMargins: true, child: pw.Container(color: paper))),
      header: (context) => context.pageNumber == 1
          ? pw.SizedBox()
          : pw.Padding(
              padding: const pw.EdgeInsets.only(bottom: 14),
              child: pw.Row(
                  mainAxisAlignment: pw.MainAxisAlignment.spaceBetween,
                  children: [
                    pw.Text('ArborScan',
                        style: const pw.TextStyle(color: green, fontSize: 12)),
                    pw.Text('Обследование дерева',
                        style: const pw.TextStyle(color: olive, fontSize: 9)),
                  ])),
      maxPages: 100,
      footer: (c) => pw.Row(
              mainAxisAlignment: pw.MainAxisAlignment.spaceBetween,
              children: [
                pw.Text('ArborScan • сохранённый результат',
                    style: const pw.TextStyle(fontSize: 8, color: olive)),
                pw.Text('${c.pageNumber} / ${c.pagesCount}',
                    style: const pw.TextStyle(fontSize: 8, color: olive)),
              ]),
      build: (_) => [
            pw.Container(
                width: double.infinity,
                padding:
                    const pw.EdgeInsets.symmetric(horizontal: 18, vertical: 16),
                margin: const pw.EdgeInsets.only(bottom: 14),
                decoration: pw.BoxDecoration(
                    color: green, borderRadius: pw.BorderRadius.circular(14)),
                child: pw.Column(
                    crossAxisAlignment: pw.CrossAxisAlignment.start,
                    children: [
                      pw.Row(children: [
                        pw.SvgImage(svg: _atlasMarkSvg, width: 30, height: 30),
                        pw.SizedBox(width: 10),
                        pw.Text('ArborScan',
                            style: const pw.TextStyle(
                                fontSize: 27, color: PdfColors.white)),
                      ]),
                      pw.SizedBox(height: 5),
                      pw.Text('Отчёт об обследовании дерева',
                          style:
                              const pw.TextStyle(fontSize: 12, color: accent)),
                    ])),
            if (partial)
              text(
                  'НЕПОЛНЫЙ ОТЧЁТ: исходное фото недоступно; экспортированы только доступные данные.'),
            text(data.local
                ? 'Локальный снимок: сохранён только на этом устройстве. Экспорт не отправляет его на сервер.'
                : 'Снимок выбранной версии отчёта из аккаунта.'),
            text('Запись: ${data.id}\nВерсия: ${data.version}'),
            text(
                'Дата обследования / анализа: ${exportText(s['captured_at'] ?? data.report['captured_at'])}\nСохранение версии: ${exportText(data.record['created_at'])}\nФормирование PDF (UTC): ${(generatedAt ?? DateTime.now()).toUtc().toIso8601String()}'),
            if (images.original != null) ...[
              pw.Column(
                  children: [heading('Исходное фото'), image(images.original!)])
            ],
            ...data.speciesLines.map(text),
            pw.NewPage(),
            heading('Измерения выбранной версии'),
            text(data.method),
            ...data.metrics.expand(metricWidgets),
            if (s.containsKey('science_result')) ...[
              heading(s['science_result'] is Map && s['science_result']['root_estimate'] != null
                  ? 'Слом сечения и вывал дерева'
                  : 'Сценарий одного сечения'),
              if (SectionScienceResult.parse(s['science_result'])
                  case final result?)
                ...result.lines.map(text)
              else
                text(
                    'Формат научного сценария не поддерживается. Его значения не интерпретированы.'),
            ],
            if (images.annotated != null) ...[
              pw.NewPage(),
              heading('Разметка выбранной версии'),
              image(images.annotated!),
              ...images.legend.map(text),
            ] else
              text(
                  'Разметка отсутствует в доступных данных этой версии; автоматически не восстановлена.'),
            if (images.contour != null) ...[
              pw.NewPage(),
              heading(data.modelPreviewMask
                  ? 'Маска модели'
                  : 'Связанная ревизия контура'),
              image(images.contour!),
              text(data.modelPreviewMask
                  ? 'Зелёное наложение: сохранённая маска модели всего дерева. Отдельные части дерева модель здесь не размечает; качество выделения требует проверки.'
                  : 'Зелёное наложение: PNG-маска ревизии ${exportText(s['correction_id'])}. Текущее решение модерации не подставляется в исторический снимок.')
            ],
            if (data.historicalValues.isNotEmpty) ...[
              heading('Исторические вычисления'),
              text(
                  'Ниже дословно воспроизведены сохранённые показатели прежнего отчёта. Их методы и точность не подтверждены; категория риска и прежний β не являются оценкой безопасности или новым расчётом. Экспорт их не пересчитывает.'),
              ...data.historicalValues.map(text),
            ],
            heading('Служебные сведения и происхождение'),
            ...data.provenance.map(text),
            heading('Сохранённые условия'),
            ...data.environment.map(text),
            for (final link in data.environmentAttributionLinks.entries)
              pw.Padding(
                  padding: const pw.EdgeInsets.only(bottom: 5),
                  child: pw.UrlLink(
                      destination: link.value,
                      child: pw.Text('${link.key}: ${link.value}',
                          style:
                              const pw.TextStyle(fontSize: 9, color: olive)))),
            heading('Границы применения'),
            text(
                'Полевая точность не подтверждена. Двумерные проекции не определяют полную пространственную геометрию.'),
            text(
                'β (кг/с): подтверждённый расчёт отсутствует. Необходимы динамический эксперимент и проверенная модель; прежние значения, если сохранены, приведены отдельно.'),
            text(
                'Этот документ не является экспертным заключением или подтверждением безопасности дерева. Экспорт не выполняет новый анализ и не обновляет внешние данные.'),
            text(
                'Сохранённый или переданный PDF является самостоятельным файлом. Выход из аккаунта не отзывает его копии.'),
          ]));
  return pdf.save();
}
