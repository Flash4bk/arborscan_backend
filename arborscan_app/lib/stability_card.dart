import 'package:flutter/material.dart';
import 'archive_soil.dart';
import 'conifer_model.dart';
import 'photo_stability.dart';
import 'species_annotation.dart';
import 'survey_environment.dart';

String _n(num x, [int digits = 2]) =>
    x.toStringAsFixed(digits).replaceAll('.', ',');

/// Read-only local estimate. Never overwrite an immutable science result.
class StabilityCard extends StatefulWidget {
  final Map snapshot;
  final VoidCallback? suggest;
  final ValueChanged<Map<String, dynamic>>? review;
  const StabilityCard(
      {super.key, required this.snapshot, this.suggest, this.review});
  @override
  State<StabilityCard> createState() => _StabilityCardState();
}

class _StabilityCardState extends State<StabilityCard>
    with AutomaticKeepAliveClientMixin {
  @override
  bool get wantKeepAlive => true;
  String? choice;
  double drag = .35;
  @override
  void didUpdateWidget(StabilityCard old) {
    super.didUpdateWidget(old);
    if (speciesDisplayName(surveyMap(old.snapshot['report'])) !=
            speciesDisplayName(surveyMap(widget.snapshot['report'])) ||
        old.snapshot['captured_at'] != widget.snapshot['captured_at'] &&
            old.snapshot['analysis_id'] != widget.snapshot['analysis_id']) {
      choice = null;
      drag = .35;
    }
  }

  @override
  Widget build(BuildContext context) {
    super.build(context);
    final ref = photoReference(widget.snapshot);
    if (ref == null || widget.snapshot['science_result'] != null) {
      return const SizedBox.shrink();
    }
    final p =
        PhotoStability.from(ref, widget.snapshot, selected: choice, drag: drag);
    final species = p.species;
    final theme = Theme.of(context), c = theme.colorScheme, t = theme.textTheme;
    final wind = p.gust;
    final stem = p.stem, root = p.root;
    final time = DateTime.tryParse('${p.weather['data_at'] ?? ''}')?.toUtc();
    final historical = p.weather['kind'] == 'historical';
    final details = <String>[
      if (!p.usableStem)
        'Отметьте края ствола и ось сечения в «Дополнительных измерениях».',
      if (ref.crownHeightM == null) 'Отметьте низ и верх живой кроны.',
      if (p.usableStem &&
          ref.crownBaseM != null &&
          p.level! > ref.crownBaseM! + 1e-8)
        'Сечение выше основания кроны. Выберите более низкое сечение.',
      if (species == null) 'Выберите точный вид для сценария.',
    ];
    final hit = [
      if (wind != null && stem?.reached(wind) == true) 'слом',
      if (wind != null && root?.reached(wind) == true) 'вывал'
    ];
    Widget line(String title, double? moment, WindLimit? limit, IconData icon) {
      final reached = wind != null && limit?.reached(wind) == true;
      final ink = reached ? c.error : c.onSurface;
      return Container(
          key: ValueKey('limit-$title'),
          margin: const EdgeInsets.only(top: 10),
          decoration: BoxDecoration(
              border: Border.all(color: reached ? c.error : c.outlineVariant),
              borderRadius: BorderRadius.circular(14),
              color: c.surface),
          padding: const EdgeInsets.all(12),
          child:
              Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            Wrap(
                spacing: 8,
                runSpacing: 4,
                alignment: WrapAlignment.spaceBetween,
                crossAxisAlignment: WrapCrossAlignment.center,
                children: [
                  Row(mainAxisSize: MainAxisSize.min, children: [
                    Icon(icon, size: 19, color: ink),
                    const SizedBox(width: 6),
                    Text(title, style: t.titleMedium)
                  ]),
                  Text(limit == null ? 'Нет порога' : '${_n(limit.speed)} м/с',
                      style: t.titleMedium
                          ?.copyWith(color: ink, fontWeight: FontWeight.w800))
                ]),
            if (moment != null) Text('Предел  ${_n(moment / 1000)} кН·м'),
            if (limit != null && wind != null) ...[
              const SizedBox(height: 8),
              LinearProgressIndicator(
                  value: (limit.load(wind) / limit.capacity).clamp(0, 1),
                  minHeight: 6,
                  borderRadius: BorderRadius.circular(4),
                  color: reached ? c.error : c.primary,
                  backgroundColor: c.surfaceContainerHighest),
              const SizedBox(height: 6),
              Text(
                  'При порыве  ${_n(limit.load(wind) / 1000)} кН·м · ${_n(100 * limit.load(wind) / limit.capacity, 1)} % предела',
                  style: t.bodySmall),
            ],
          ]));
    }

    return Container(
        key: const ValueKey('stability49'),
        margin: const EdgeInsets.symmetric(vertical: 12),
        padding: const EdgeInsets.all(14),
        decoration: BoxDecoration(
            color: c.surfaceContainerLow,
            borderRadius: BorderRadius.circular(18),
            border: Border.all(color: c.outlineVariant)),
        child:
            Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
          Text('Устойчивость дерева', style: t.titleLarge),
          Text('Предварительный расчёт по фото',
              style: t.bodySmall?.copyWith(color: c.primary)),
          const SizedBox(height: 12),
          DropdownButtonFormField<String>(
              key: ValueKey('stability-${species ?? "unknown"}'),
              isExpanded: true,
              initialValue: species,
              decoration: const InputDecoration(labelText: 'Вид для расчёта'),
              hint: const Text('Выберите породу'),
              items: [
                for (final e in wetWood.entries)
                  DropdownMenuItem(
                      value: e.key,
                      child: Text(e.value.$1, overflow: TextOverflow.ellipsis))
              ],
              onChanged: (v) => setState(() => choice = v)),
          if (species != null)
            Text(
                choice != null
                    ? 'Выбор только для сценария'
                    : p.manual
                        ? 'Название из вашей подписи'
                        : 'По определению модели · проверьте вид',
                style: t.bodySmall),
          const SizedBox(height: 8),
          Text(
              'Высота ${_n(ref.heightM)} м  ·  Крона ${_n(ref.crownM)}${ref.crownHeightM == null ? "" : " × ${_n(ref.crownHeightM!)}"} м'),
          if (p.usableStem)
            Text(
                'Ствол Ø ${_n(p.diameter! * 100, 1)} см на высоте ${_n(p.level!)} м'),
          if (details.isNotEmpty) ...[
            const Divider(),
            for (final hint in details) Text(hint),
            if (widget.suggest != null &&
                (!p.usableStem || ref.crownHeightM == null))
              OutlinedButton.icon(
                  onPressed: widget.suggest,
                  icon: const Icon(Icons.auto_fix_high_outlined),
                  label: const Text('Предложить разметку по контуру')),
            if (widget.suggest == null &&
                (!p.usableStem || ref.crownHeightM == null))
              const Text(
                  'Дополните разметку в режиме эталона и сохраните новую версию.'),
          ],
          if (p.breakMoment != null) ...[
            const Divider(),
            Text(p.conclusion, style: t.titleMedium),
            Text(wind == null
                ? 'Порыв в отчёте отсутствует'
                : 'Порыв из отчёта  ${_n(wind)} м/с'),
            if (p.mean != null) Text('Ветер  ${_n(p.mean!)} м/с'),
            if (p.mean != null || wind != null)
              Text(
                  '${historical ? "Архив" : "Снимок погоды"} · ${p.weather["source"] ?? "источник не указан"} · ${time == null ? "время неизвестно" : "${time.toIso8601String().substring(0, 16).replaceFirst("T", " ")} UTC"}',
                  style: t.bodySmall),
            line('Слом', p.breakMoment, stem, Icons.broken_image_outlined),
            line('Вывал', p.rootMoment, root, Icons.grass_outlined),
            const SizedBox(height: 8),
            if (wind != null && p.ready)
              Text(
                  hit.isEmpty
                      ? 'Порыв ниже доступных порогов'
                      : 'Порог достигнут · ${hit.join(" и ")}',
                  style: t.titleSmall
                      ?.copyWith(color: hit.isEmpty ? c.onSurface : c.error)),
            if (p.rootProblem != null)
              Text(p.rootProblem!)
            else
              Text(
                  'Вывал · условная модель для леса. ${coniferDomain(species!, "fi_d2h")} Для городской посадки неприменима.',
                  style: t.bodySmall),
            const SizedBox(height: 8),
            Text(
                'Доля нагрузки не означает вероятность падения. Сценарий не подтверждает безопасность дерева.',
                style: t.bodySmall),
            ExpansionTile(
                tilePadding: EdgeInsets.zero,
                title: const Text('Данные и допущения'),
                children: [
                  Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        Text(
                            'Сплошной ствол без дефектов. Изгиб влажного образца ${_n(p.strength!, 0)} МПа принят условно, без поправки на сучки. Уголев, 2006, табл. 4.5.'),
                        if (p.area != null)
                          Text(
                              'Проекция кроны ${_n(p.area!)} м² · высота центра ${_n(p.center!)} м. Плотность воздуха 1,2 кг/м³.'),
                        if (p.rootMoment != null)
                          Text(
                              'Закрепление, кН·м. ${coniferFormula(species!, "fi_d2h")} Lundström и др., 2007, табл. 4.'),
                        Text('Почва · ${p.soil ?? "тип неизвестен"}'),
                        for (final r in archiveSoilRows(p.weather)) Text(r),
                        const Text(
                            'Тип и влажность почвы не подтверждают состояние корней. Условия участка проверьте на месте.'),
                        const Text(
                            'Порог относится к ветру у кроны. Ветер в погодной сводке может отличаться.'),
                        Text(
                            'Сопротивление кроны Cd · ${_n(drag)} (допущение)'),
                        Slider(
                            min: .1,
                            max: 1.2,
                            divisions: 22,
                            value: drag,
                            label: _n(drag),
                            onChanged: (v) =>
                                setState(() => drag = (100 * v).round() / 100)),
                        if (p.mean != null && p.ready)
                          Text(
                              'При обычном ветре на сечении ${_n(stem!.load(p.mean!) / 1000)} кН·м${root == null ? "" : ", у земли ${_n(root.load(p.mean!) / 1000)} кН·м"}.'),
                        if (choice != null || drag != .35)
                          TextButton(
                              onPressed: () => setState(() {
                                    choice = null;
                                    drag = .35;
                                  }),
                              child: const Text('Сбросить параметры сценария')),
                      ])
                ]),
            if (p.ready && widget.review != null)
              FilledButton.icon(
                  onPressed: () => widget.review!(p.form),
                  icon: const Icon(Icons.fact_check_outlined),
                  label: const Text('Проверить и сохранить расчёт'))
            else if (p.ready)
              const Text(
                  'Для сохранения расчёта откройте эту версию в аккаунте.'),
          ],
        ]));
  }
}
