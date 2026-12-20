import 'package:flutter/material.dart';

import 'app_theme.dart';
import 'calculation_guide.dart';
import 'report_history_service.dart';
import 'server_report_page.dart';
import 'reference_measurement_page.dart';
import 'tree_motion_tab.dart';

class CalculationsPage extends StatefulWidget {
  const CalculationsPage({
    super.key,
    required this.onStartAnalysis,
    this.reportHistory,
  });

  final VoidCallback onStartAnalysis;
  final ReportHistoryService? reportHistory;

  @override
  State<CalculationsPage> createState() => _CalculationsPageState();
}

class _CalculationsPageState extends State<CalculationsPage>
    with SingleTickerProviderStateMixin {
  late final TabController _tabs;
  int _tab = 0;
  @override
  void initState() {
    super.initState();
    _tabs = TabController(length: 2, vsync: this)
      ..addListener(() {
        if (_tabs.index != _tab) setState(() => _tab = _tabs.index);
      });
  }

  @override
  void dispose() {
    _tabs.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(
            title: const Text('Расчёты дерева'),
            bottom: TabBar(
                controller: _tabs,
                dividerColor: Colors.transparent,
                indicatorSize: TabBarIndicatorSize.tab,
                indicatorPadding:
                    const EdgeInsets.symmetric(horizontal: 4, vertical: 3),
                indicator: BoxDecoration(
                    color: Theme.of(context).colorScheme.primary,
                    borderRadius: BorderRadius.circular(14)),
                labelColor: Theme.of(context).colorScheme.onPrimary,
                unselectedLabelColor: Theme.of(context).colorScheme.onSurface,
                labelStyle: const TextStyle(fontWeight: FontWeight.w700),
                padding: const EdgeInsets.symmetric(horizontal: 8),
                isScrollable: true,
                tabAlignment: TabAlignment.start,
                tabs: const [
                  Tab(text: 'Сечение и ветер'),
                  Tab(text: 'Динамика дерева')
                ])),
        body: IndexedStack(index: _tab, children: [
          AppContentList(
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
                'Снимок с эталоном откроет карточку «Устойчивость дерева». '
                'Отметьте сечение и крону, проверьте породу и сравните пороги '
                'с порывом из отчёта. Ручной сценарий доступен отдельно.',
              ),
              const SizedBox(height: 16),
              FilledButton.icon(
                  icon: const Icon(Icons.add_a_photo_outlined),
                  label: const Text('Оценить дерево по фото'),
                  onPressed: () => Navigator.of(context).push(MaterialPageRoute(
                      builder: (_) => const ReferenceMeasurementPage()))),
              const SizedBox(height: 8),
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
                          service: widget.reportHistory,
                        ),
                      ],
                    ),
                  ),
                )),
              ),
              OutlinedButton.icon(
                onPressed: widget.onStartAnalysis,
                icon: const Icon(Icons.add_a_photo_outlined),
                label: const Text('Начать анализ'),
              ),
              const SizedBox(height: 16),
              const CalculationGuideLink(),
            ],
          ),
          TreeMotionTab(active: _tab == 1)
        ]),
      );
}
