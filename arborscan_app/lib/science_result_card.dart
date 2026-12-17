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
                        Text(
                            parsed.raw['root_estimate'] == null
                                ? 'Сценарий одного сечения'
                                : 'Слом сечения и вывал дерева',
                            style: Theme.of(context).textTheme.titleLarge),
                        const SizedBox(height: 8),
                        if (parsed.raw['root_estimate'] != null)
                          _ConiferComparison(parsed)
                        else ...[
                          Text('${parsed.capacityNm.toStringAsFixed(2)} Н·м',
                              style: Theme.of(context).textTheme.headlineSmall),
                          const Text(
                              'Расчётный предельный момент заданного здорового круглого сечения.'),
                        ],
                        if (parsed.comparison case final comparison?)
                          Text(
                              'Сопротивление / нагрузка: ${(comparison['capacity_to_load_ratio'] as num).toStringAsPrecision(4)}'),
                        for (final summary in [
                          ...parsed.windSummaries,
                          if (parsed.raw['root_estimate'] == null)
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

class _ConiferComparison extends StatelessWidget {
  const _ConiferComparison(this.result);
  final SectionScienceResult result;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final limits = result.thresholds!;
    final stem = limits['stem_break_m_s'] as num;
    final root = limits['uprooting_m_s'] as num;
    final maxSpeed = stem > root ? stem : root;
    Widget bar(String title, num speed, num moment, Color color) {
      return Padding(
        padding: const EdgeInsets.symmetric(vertical: 8),
        child:
            Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
          Wrap(alignment: WrapAlignment.spaceBetween, spacing: 8, children: [
            Text(title, style: theme.textTheme.titleSmall),
            Text('${speed.toStringAsFixed(2)} м/с',
                style: theme.textTheme.titleMedium),
          ]),
          const SizedBox(height: 4),
          ExcludeSemantics(
              child: LinearProgressIndicator(
            minHeight: 8,
            borderRadius: BorderRadius.circular(4),
            value: speed / maxSpeed,
            color: color,
            backgroundColor: theme.colorScheme.surfaceContainerHighest,
          )),
          const SizedBox(height: 4),
          Text('Предельный момент ${(moment / 1000).toStringAsFixed(2)} кН·м'),
        ]),
      );
    }

    return Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
      Text(result.modelSummary),
      const SizedBox(height: 12),
      Text('Пороги скорости у кроны', style: theme.textTheme.titleMedium),
      bar('Слом сечения', stem, result.capacityNm, theme.colorScheme.primary),
      bar('Вывал дерева', root, result.raw['root_capacity_nm'],
          theme.colorScheme.tertiary),
      Text(result.thresholdComparison, style: theme.textTheme.titleMedium),
      const SizedBox(height: 6),
      const Text(SectionScienceResult.modelWarning),
    ]);
  }
}
