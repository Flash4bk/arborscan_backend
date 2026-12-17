import 'package:flutter/material.dart';
import 'science_section.dart';

/// A separate server scenario, never a replacement for the photo measurements.
class ScienceResultCard extends StatelessWidget {
  final dynamic result;
  const ScienceResultCard({super.key, required this.result});
  @override
  Widget build(BuildContext context) {
    final parsed = SectionScienceResult.parse(result);
    return Card(
        child: Padding(
            padding: const EdgeInsets.all(16),
            child: parsed == null
                ? const Text(
                    'Формат сохранённого научного сценария не поддерживается этой версией приложения. Значения не интерпретированы.')
                : Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                        Text('Сценарий одного сечения',
                            style: Theme.of(context).textTheme.titleLarge),
                        const SizedBox(height: 8),
                        Text('${parsed.capacityNm.toStringAsFixed(2)} Н·м',
                            style: Theme.of(context).textTheme.headlineSmall),
                        const Text(
                            'Расчётный предельный момент заданного здорового круглого сечения.'),
                        if (parsed.comparison case final comparison?)
                          Text(
                              'Сопротивление / нагрузка: ${(comparison['capacity_to_load_ratio'] as num).toStringAsPrecision(4)}'),
                        for (final summary in [
                          ...parsed.windSummaries,
                          ...parsed.thresholdLines
                        ])
                          Padding(
                            padding: const EdgeInsets.only(top: 8),
                            child: Text(summary),
                          ),
                        const SizedBox(height: 8),
                        const Text(
                            'Сценарий без полевой проверки. Безопасность дерева, вероятность повреждения и β не определены.'),
                        ExpansionTile(
                            tilePadding: EdgeInsets.zero,
                            title: const Text('Входы, источники и метод'),
                            children: [
                              for (final line in parsed.detailLines)
                                Padding(
                                    padding: const EdgeInsets.only(bottom: 8),
                                    child: SelectableText(line))
                            ]),
                      ])));
  }
}
