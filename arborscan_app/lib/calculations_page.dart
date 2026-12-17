import 'package:flutter/material.dart';

import 'app_theme.dart';
import 'calculation_guide.dart';
import 'report_history_service.dart';
import 'server_report_page.dart';

class CalculationsPage extends StatelessWidget {
  const CalculationsPage({
    super.key,
    required this.onStartAnalysis,
    this.reportHistory,
  });

  final VoidCallback onStartAnalysis;
  final ReportHistoryService? reportHistory;

  @override
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(title: const Text('Расчёты дерева')),
        body: AppContentList(
          padding: const EdgeInsets.all(16),
          children: [
            Text(
              'Измерения и ветровая нагрузка',
              style: Theme.of(context).textTheme.titleLarge,
            ),
            const SizedBox(height: 8),
            const Text(
              'Откройте нужную версию отчёта, чтобы посмотреть размеры дерева, '
              'погоду и почву или рассчитать нагрузку на выбранное сечение. '
              'Для сравнения слома и вывала сосны или ели откройте сценарий '
              'сечения и выберите «Критическая скорость ветра».',
            ),
            const SizedBox(height: 16),
            FilledButton.icon(
              icon: const Icon(Icons.folder_open_outlined),
              label: const Text('Выбрать отчёт'),
              onPressed: () => Navigator.of(context).push(MaterialPageRoute(
                builder: (_) => Scaffold(
                  appBar: AppBar(title: const Text('Выбор версии отчёта')),
                  body: AppContentList(
                    children: [
                      ServerHistoryPanel(
                        openCalculations: true,
                        service: reportHistory,
                      ),
                    ],
                  ),
                ),
              )),
            ),
            OutlinedButton.icon(
              onPressed: onStartAnalysis,
              icon: const Icon(Icons.add_a_photo_outlined),
              label: const Text('Начать анализ'),
            ),
            const SizedBox(height: 16),
            const CalculationGuideLink(),
          ],
        ),
      );
}
