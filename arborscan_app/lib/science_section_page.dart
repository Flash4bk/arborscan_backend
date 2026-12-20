import 'package:flutter/material.dart';
import 'app_theme.dart';
import 'conifer_model.dart';
import 'corrections_service.dart';
import 'science_section.dart';
import 'science_section_service.dart';
import 'science_result_card.dart';
import 'reference_measurement.dart';
import 'survey_environment.dart';

class ScienceSectionPage extends StatefulWidget {
  final String sourceVersionId;
  final ScienceSectionService? service;
  final Map<String, dynamic> sourceSnapshot;
  final Map<String, dynamic>? proposal;
  const ScienceSectionPage(
      {super.key,
      required this.sourceVersionId,
      this.proposal,
      this.sourceSnapshot = const {},
      this.service});
  @override
  State<ScienceSectionPage> createState() => _ScienceSectionPageState();
}

class _ScienceSectionPageState extends State<ScienceSectionPage> {
  late final _service = widget.service ?? ScienceSectionService();
  final _controllers = {
    for (final key in [
      'diameter_text',
      'mor_mpa_text',
      'diameter_source',
      'mor_source',
      'strength_definition',
      'section_height_text',
      'load_text',
      'load_source',
      'wind_drag_text',
      'root_moment_text',
      'root_dbh_cm',
      'fresh_stem_mass_kg',
      'root_measurements',
      'root_source'
    ])
      key: TextEditingController()
  };
  String _unit = 'mm';
  String? _diameterOrigin, _morOrigin, _token, _error;
  bool _assumptions = false, _loading = true, _busy = false, _invalid = false;
  bool _useReportWind = false, _critical = false, _includeRoot = false;
  String? _rootOrigin;
  bool _useRootModel = false, _rootConditions = false;
  String? _rootSpecies;
  String _rootModel = 'fi_d2h';
  bool? _available;
  bool _keptDraft = false;
  Map<String, dynamic>? _operation;
  Future<bool> _lastWrite = Future.value(true);
  bool get _locked =>
      _operation?['attempted'] == true || _operation?['saved'] == true;
  bool get _editable => !_loading && !_busy && !_invalid && !_locked;

  late final ReferenceMeasurement? _windReference = _readWindReference();
  ReferenceMeasurement? _readWindReference() {
    try {
      final ref = ReferenceMeasurement.fromJson(
          surveyMap(widget.sourceSnapshot['reference']));
      return ref.crownHeightM == null ? null : ref;
    } catch (_) {
      return null;
    }
  }

  Map<String, dynamic> get _weather =>
      surveyMap(surveyMap(widget.sourceSnapshot['environment'])['weather']);
  num? _windSpeed(String key) {
    final value = surveyMap(_weather['value'])[key];
    return value is num && value.isFinite && value >= 0 ? value : null;
  }

  String _windLabel(String key) {
    final speed = _windSpeed(key);
    return speed == null ? 'нет данных' : '$speed м/с';
  }

  String? get _windProblem {
    if (!_service.supportsWindLoad) {
      return 'Сервер пока не поддерживает расчёт по ветру.';
    }
    if (_windReference == null) {
      return 'В эталоне этой версии отметьте ширину, низ и верх живой кроны. '
          'В отчёте откройте «Изменить эталон / новая версия».';
    }
    if (!['ok', 'partial'].contains(_weather['status']) ||
        _weather['units'] != 'C_m/s_degrees_hPa_percent' ||
        (_windSpeed('wind_speed_m_s') == null &&
            _windSpeed('wind_gust_m_s') == null)) {
      return 'В этой версии нет скорости ветра. Получите условия и сохраните новую версию отчёта.';
    }
    return null;
  }

  Map<String, dynamic> get _form => {
        for (final entry in _controllers.entries)
          if (![
                'section_height_text',
                'load_text',
                'load_source',
                'wind_drag_text',
                'root_moment_text',
                'root_dbh_cm',
                'fresh_stem_mass_kg',
                'root_measurements',
                'root_source'
              ].contains(entry.key) ||
              entry.value.text.isNotEmpty)
            entry.key: entry.value.text,
        'diameter_unit': _unit,
        'diameter_origin': _diameterOrigin,
        'mor_origin': _morOrigin,
        'assumptions_confirmed': _assumptions,
        if (_useReportWind) 'use_report_wind': true,
        if (_critical) 'calculate_critical': true,
        if (_includeRoot) 'include_root': true,
        if (_useRootModel) 'use_root_model': true,
        if (_rootSpecies != null) 'root_species': _rootSpecies,
        if (_useRootModel || _rootModel != 'fi_d2h') 'root_model': _rootModel,
        if (_rootConditions) 'root_conditions': true,
        if (_rootOrigin != null) 'root_origin': _rootOrigin,
      };
  @override
  void initState() {
    super.initState();
    CorrectionsService.authChanges.addListener(_invalidate);
    for (final c in _controllers.values) {
      c.addListener(_changed);
    }
    _load();
  }

  void _invalidate() {
    if (!mounted) return;
    setState(() {
      _invalid = true;
      _operation = null;
      _error = 'Аккаунт изменился. Откройте сценарий из своего отчёта заново.';
      for (final c in _controllers.values) {
        c.clear();
      }
      _diameterOrigin = null;
      _morOrigin = null;
      _assumptions = false;
      _useReportWind = false;
      _critical = _includeRoot = false;
      _rootOrigin = null;
      _useRootModel = _rootConditions = false;
      _rootSpecies = null;
      _rootModel = 'fi_d2h';
    });
  }

  @override
  void dispose() {
    CorrectionsService.authChanges.removeListener(_invalidate);
    for (final c in _controllers.values) {
      c.dispose();
    }
    super.dispose();
  }

  Future<void> _load() async {
    try {
      _token = await CorrectionsService.currentToken();
      final draft = await _service.draft(_token!, widget.sourceVersionId);
      if (!mounted || _invalid) return;
      _operation = draft;
      _keptDraft = draft != null && widget.proposal != null;
      final form = draft == null ? widget.proposal : draft['form'];
      if (form is Map) {
        for (final entry in _controllers.entries) {
          entry.value.text = form[entry.key] is String ? form[entry.key] : '';
        }
        if (['m', 'mm'].contains(form['diameter_unit'])) {
          _unit = form['diameter_unit'];
        }
        _diameterOrigin = sectionOrigins.containsKey(form['diameter_origin'])
            ? form['diameter_origin']
            : null;
        _morOrigin = sectionOrigins.containsKey(form['mor_origin'])
            ? form['mor_origin']
            : null;
        _assumptions = form['assumptions_confirmed'] == true;
        _useReportWind = form['use_report_wind'] == true;
        _critical = form['calculate_critical'] == true;
        _includeRoot = form['include_root'] == true;
        _useRootModel = form['use_root_model'] == true;
        _rootSpecies = coniferNames.containsKey(form['root_species'])
            ? form['root_species']
            : null;
        final method = form['root_model'] ?? 'fi_d2h';
        if (!coniferModels.containsKey(method) ||
            (method == 'pl_dbh' && _rootSpecies != 'Pinus sylvestris')) {
          throw const FormatException(
              'Проверьте метод в сохранённом сценарии.');
        }
        _rootModel = method;
        _rootConditions = form['root_conditions'] == true;
        _rootOrigin = sectionOrigins.containsKey(form['root_origin'])
            ? form['root_origin']
            : null;
      }
      try {
        _available = await _service.available(_token!);
      } catch (e) {
        _error = '$e';
      }
    } catch (e) {
      _error = '$e';
    }
    if (mounted && !_invalid) setState(() => _loading = false);
  }

  void _changed() {
    if (!_editable || _token == null) return;
    _lastWrite = _persist();
  }

  Future<bool> _persist() async {
    try {
      final draft =
          await _service.saveForm(_token!, widget.sourceVersionId, _form);
      if (mounted && !_invalid) setState(() => _operation = draft);
      return true;
    } catch (e) {
      if (mounted && !_invalid) setState(() => _error = '$e');
      return false;
    }
  }

  Future<void> _calculate() async {
    if (_busy ||
        _invalid ||
        _available != true ||
        _operation?['saved'] == true) {
      return;
    }
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      if (!await _lastWrite) {
        throw const CorrectionException(
            'Черновик не записан. Повторите сохранение входов.');
      }
      final inputs = _locked
          ? Map<String, dynamic>.from(_operation!['inputs'])
          : sectionInputs(_form);
      if (!_locked) {
        if (_useReportWind || _critical) {
          if (_critical && !_service.supportsCriticalWind) {
            throw const FormatException(
                'Сервер пока не поддерживает расчёт порогов.');
          }
          if (_useReportWind && _windProblem != null) {
            throw FormatException(_windProblem!);
          }
          if (_windReference == null) {
            throw const FormatException('Сначала разметьте крону с эталоном.');
          }
          final height = inputs['section_height']['value'] as num;
          if (inputs['root_model'] case final Map model) {
            if (!_service.supportsRootModel) {
              throw const FormatException(
                  'Обновите сервер для экспериментального расчёта вывала.');
            }
            validateConifer(model, height: _windReference!.heightM);
          }
          if (height > _windReference!.crownBaseM! + 1e-8) {
            throw const FormatException(
                'Укажите сечение на уровне низа кроны или ниже.');
          }
        }
        final saved =
            await _service.saveForm(_token!, widget.sourceVersionId, _form);
        if (!mounted || _invalid) return;
        _operation = saved;
      }
      await _service.calculate(_token!, widget.sourceVersionId, inputs);
    } catch (e) {
      if (mounted && !_invalid) {
        _error = e is FormatException ? e.message : '$e';
      }
    } finally {
      if (mounted && !_invalid) {
        try {
          _operation = await _service.draft(_token!, widget.sourceVersionId);
        } catch (e) {
          _error = '$e';
        }
        if (mounted && !_invalid) setState(() => _busy = false);
      }
    }
  }

  Widget _field(String key, String label,
          {int lines = 1, bool number = false}) =>
      Padding(
          padding: const EdgeInsets.only(bottom: 12),
          child: TextField(
              key: ValueKey(key),
              controller: _controllers[key],
              enabled: _editable,
              maxLines: lines,
              keyboardType: number
                  ? const TextInputType.numberWithOptions(decimal: true)
                  : TextInputType.multiline,
              decoration: InputDecoration(labelText: label)));
  Widget _origin(String key, String? value, ValueChanged<String?> change) =>
      Padding(
          padding: const EdgeInsets.only(bottom: 12),
          child: DropdownButtonFormField<String>(
              key: ValueKey(key),
              initialValue: value,
              isExpanded: true,
              decoration:
                  const InputDecoration(labelText: 'Происхождение величины'),
              items: [
                for (final e in sectionOrigins.entries)
                  DropdownMenuItem(value: e.key, child: Text(e.value))
              ],
              onChanged: _editable
                  ? (value) {
                      setState(() => change(value));
                      _changed();
                    }
                  : null));
  Widget _coniferFields() {
    final species = _rootSpecies;
    final enabled = _editable && _service.supportsRootModel;
    return Card(
      margin: const EdgeInsets.only(bottom: 12),
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Text('Закрепление в грунте',
              style: Theme.of(context).textTheme.titleMedium),
          const SizedBox(height: 8),
          const Text(
              'Выберите вид по полевому осмотру. Эти модели лесных деревьев не проверены в Беларуси.'),
          const SizedBox(height: 8),
          Wrap(spacing: 8, runSpacing: 4, children: [
            for (final entry in coniferNames.entries)
              ChoiceChip(
                key: ValueKey(entry.key),
                selected: entry.key == species,
                label: Text(entry.value),
                onSelected: enabled
                    ? (selected) {
                        if (!selected) return;
                        setState(() {
                          _rootSpecies = entry.key;
                          if (_rootModel == 'pl_dbh') _rootModel = 'fi_d2h';
                          _rootConditions = false;
                        });
                        _changed();
                      }
                    : null,
              ),
          ]),
          if (species != null) ...[
            const SizedBox(height: 12),
            DropdownButtonFormField<String>(
              key: ValueKey('root-method-$species'),
              initialValue: _rootModel,
              isExpanded: true,
              decoration: const InputDecoration(labelText: 'Метод расчёта'),
              items: [
                for (final m in coniferModels.entries)
                  if (m.key != 'pl_dbh' || species == 'Pinus sylvestris')
                    DropdownMenuItem(
                        value: m.key,
                        child: Text(m.value, overflow: TextOverflow.ellipsis)),
              ],
              onChanged: enabled
                  ? (model) {
                      if (model == null) return;
                      setState(() {
                        _rootModel = model;
                        _rootConditions = false;
                      });
                      _changed();
                    }
                  : null,
            ),
            const SizedBox(height: 12),
            Text(coniferDomain(species, _rootModel)),
            const SizedBox(height: 6),
            Text('Момент в кН·м. ${coniferFormula(species, _rootModel)}'),
            if (_windReference case final ref?)
              Text(
                  'Высота дерева по эталону — ${ref.heightM.toStringAsFixed(2)} м.'),
            const SizedBox(height: 12),
            const Text(
                'Измерьте диаметр в коре на высоте 1,3 м от основания. Сечение для слома может быть на другой высоте.'),
            _field('root_dbh_cm', 'Диаметр на 1,3 м, см', number: true),
            if (_rootModel == 'fi_mass') ...[
              const Text(
                  'Только свежий ствол с корой, без ветвей, хвои и корней. Укажите источник массы ниже.'),
              _field('fresh_stem_mass_kg', 'Свежая масса ствола, кг',
                  number: true),
            ],
            _field('root_measurements', 'Источник обмеров и участок', lines: 2),
            CheckboxListTile(
              key: const ValueKey('root-conditions'),
              contentPadding: EdgeInsets.zero,
              value: _rootConditions,
              title: const Text(
                  'Подтверждаю вид, обмер и соответствие условиям выборки'),
              subtitle: const Text(
                  'Для леса без выявленных повреждений корней. Не применять на улице, в парке или на опушке.'),
              onChanged: enabled
                  ? (v) {
                      setState(() => _rootConditions = v == true);
                      _changed();
                    }
                  : null,
            ),
          ],
        ]),
      ),
    );
  }

  @override
  Widget build(BuildContext context) => Scaffold(
      appBar: AppBar(title: const Text('Сценарий сечения')),
      body: AppContentList(padding: const EdgeInsets.all(16), children: [
        if (_loading || _busy) const LinearProgressIndicator(),
        if (widget.proposal == null)
          const Text(
              'Введите диаметр одного сечения и эффективную прочность при изгибе (MOR). Прочность по фото не измеряется.')
        else if (!_invalid && !_loading)
          Text(_keptDraft
              ? 'Открыт прежний сценарий этой версии. Данные из предварительного расчёта не заменили сохранённые значения.'
              : 'Данные перенесены из оценки по фото. Проверьте вид, размеры, условную прочность и Cd. Если лесная модель не подходит, отключите вывал. Для сохранения подтвердите допущения ниже.'),
        const SizedBox(height: 12),
        if (_invalid)
          Text(_error!)
        else ...[
          if (_error != null)
            Padding(
                padding: const EdgeInsets.only(bottom: 12),
                child: Text(_error!, key: const ValueKey('science-error'))),
          if (_available == false)
            const Text(
                'Этот сервер пока не поддерживает сценарии сечения. Черновик можно заполнить на устройстве; анализ и прежние отчёты доступны.'),
          if (!_loading && _available == null)
            OutlinedButton(
                onPressed: _busy
                    ? null
                    : () {
                        setState(() => _loading = true);
                        _load();
                      },
                child: const Text('Проверить доступность сервера')),
          const SizedBox(height: 12),
          _field('diameter_text', 'Диаметр сечения', number: true),
          DropdownButtonFormField<String>(
              key: const ValueKey('diameter_unit'),
              initialValue: _unit,
              decoration: const InputDecoration(labelText: 'Единицы диаметра'),
              items: const [
                DropdownMenuItem(value: 'mm', child: Text('Миллиметры')),
                DropdownMenuItem(value: 'm', child: Text('Метры'))
              ],
              onChanged: _editable
                  ? (v) {
                      setState(() => _unit = v!);
                      _changed();
                    }
                  : null),
          const SizedBox(height: 12),
          _origin(
              'diameter_origin', _diameterOrigin, (v) => _diameterOrigin = v),
          _field('diameter_source', 'Как и где измерен диаметр / источник',
              lines: 2),
          _field('mor_mpa_text', 'Effective MOR, МПа', number: true),
          _origin('mor_origin', _morOrigin, (v) => _morOrigin = v),
          _field('mor_source', 'Источник effective MOR', lines: 2),
          _field('strength_definition',
              'Что означает прочность и какие поправки учтены',
              lines: 3),
          if (_service.supportsWindLoad || _useReportWind) ...[
            CheckboxListTile(
              key: const ValueKey('use-report-wind'),
              contentPadding: EdgeInsets.zero,
              title: const Text('Рассчитать нагрузку по ветру из отчёта'),
              subtitle: Text(_windProblem ??
                  'Ветер ${_windLabel('wind_speed_m_s')} · '
                      'порывы ${_windLabel('wind_gust_m_s')}'),
              value: _useReportWind,
              onChanged: _editable && (_windProblem == null || _useReportWind)
                  ? (value) {
                      setState(() => _useReportWind = value == true);
                      _changed();
                    }
                  : null,
            ),
          ],
          if (_service.supportsCriticalWind || _critical)
            CheckboxListTile(
              key: const ValueKey('critical-wind'),
              contentPadding: EdgeInsets.zero,
              title: const Text('Критическая скорость ветра'),
              subtitle: Text(!_service.supportsCriticalWind
                  ? 'Сервер пока не поддерживает пороги.'
                  : _windReference == null
                      ? 'Разметьте ширину, низ и верх кроны на фото с эталоном.'
                      : 'Слом выбранного сечения и вывал. Можно считать без погоды.'),
              value: _critical,
              onChanged: _editable &&
                      ((_service.supportsCriticalWind &&
                              _windReference != null) ||
                          _critical)
                  ? (v) {
                      setState(() => _critical = v == true);
                      _changed();
                    }
                  : null,
            ),
          if (_useReportWind || _critical) ...[
            const Text(
                'Принимаем видимую крону за проекцию поперёк ветра и считаем её открытой потоку. '
                'Плечо считаем от сечения до центра проекции. Плотность воздуха принята 1,2 кг/м³.'),
            if (_windReference?.crownBaseM case final double base)
              Text(
                  'Нижняя граница кроны около ${base.toStringAsFixed(2)} м над основанием.'),
            _field('section_height_text', 'Высота сечения над землёй, м',
                number: true),
            _field('wind_drag_text', 'Коэффициент сопротивления кроны Cd',
                number: true),
            if (_critical) ...[
              const Text(
                  'Порог относится к скорости у кроны при постоянных площади и Cd. Это условная статическая оценка без учёта раскачивания.'),
              CheckboxListTile(
                key: const ValueKey('include-root'),
                contentPadding: EdgeInsets.zero,
                value: _includeRoot,
                title: const Text('Рассчитать вывал'),
                subtitle: Text(_service.supportsRootModel
                    ? 'Введите известный момент у земли или выберите модель для сосны и ели.'
                    : 'Нужен известный момент у земли. Модели сосны и ели требуют обновления сервера.'),
                onChanged: _editable
                    ? (v) {
                        setState(() => _includeRoot = v == true);
                        _changed();
                      }
                    : null,
              ),
              if (_includeRoot && (_service.supportsRootModel || _useRootModel))
                SwitchListTile(
                  key: const ValueKey('experimental-root'),
                  contentPadding: EdgeInsets.zero,
                  title: const Text('Сосна и ель · эксперимент'),
                  subtitle: Text(_service.supportsRootModel
                      ? 'Рассчитать момент закрепления по обмерам'
                      : 'Сервер пока не поддерживает эту модель.'),
                  value: _useRootModel,
                  onChanged: _editable
                      ? (v) {
                          setState(() => _useRootModel = v);
                          _changed();
                        }
                      : null,
                ),
              if (_includeRoot && _useRootModel) _coniferFields(),
              if (_includeRoot && !_useRootModel) ...[
                _field('root_moment_text', 'Момент закрепления, Н·м',
                    number: true),
                _origin('root_origin', _rootOrigin, (v) => _rootOrigin = v),
                _field('root_source', 'Источник и условия закрепления',
                    lines: 2),
              ],
            ],
          ] else if (_service.supportsLoadComparison ||
              _controllers['load_text']!.text.isNotEmpty) ...[
            const Text('Сравнение с заданной нагрузкой (необязательно)'),
            _field('section_height_text', 'Высота сечения над землёй, м',
                number: true),
            _field('load_text', 'Изгибающий момент нагрузки, Н·м',
                number: true),
            _field('load_source', 'Источник момента нагрузки', lines: 2),
          ],
          CheckboxListTile(
              contentPadding: EdgeInsets.zero,
              value: _assumptions,
              title: const Text(
                  'Принимаю модель здорового сплошного круглого сечения без дефектов'),
              onChanged: _editable
                  ? (v) {
                      setState(() => _assumptions = v == true);
                      _changed();
                    }
                  : null),
          const Text(
              'Сценарий относится к заданному сечению и заданной нагрузке. Входы не проверены полевым экспериментом.'),
          const SizedBox(height: 12),
          if (_error != null && _useRootModel && !_busy)
            Text(_error!,
                style: TextStyle(color: Theme.of(context).colorScheme.error)),
          if (_locked &&
              _operation?['saved'] != true &&
              _operation?['validation_rejected'] != true)
            const Text(
                'Результат отправки пока не подтверждён. Входы закреплены; повторяется тот же запрос без создания второй версии.'),
          if (_operation?['validation_rejected'] == true)
            const Text(
                'Сервер отклонил входные данные (422). Версия не сохранена; исправьте входы.'),
          if (_operation?['validation_rejected'] == true)
            OutlinedButton(
                key: const ValueKey('edit-rejected-section'),
                onPressed: _busy
                    ? null
                    : () async {
                        try {
                          final draft = await _service.editRejected(
                              _token!, widget.sourceVersionId);
                          if (mounted && !_invalid) {
                            setState(() {
                              _operation = draft;
                              _error = null;
                            });
                          }
                        } catch (e) {
                          if (mounted && !_invalid) {
                            setState(() => _error = '$e');
                          }
                        }
                      },
                child: const Text('Исправить входы')),
          if (_operation?['saved'] == true) ...[
            const Text('Расчёт и новая версия подтверждены сервером.'),
            ScienceResultCard(result: _operation!['science_result']),
            FilledButton(
                onPressed: _busy
                    ? null
                    : () => Navigator.pop(
                        context, _operation!['version_id'] as String),
                child: const Text('Открыть сохранённую версию')),
          ] else
            FilledButton(
                key: const ValueKey('calculate-section'),
                onPressed: _loading ||
                        _busy ||
                        _available != true ||
                        _operation?['validation_rejected'] == true
                    ? null
                    : _calculate,
                child: Text(_locked
                    ? 'Повторить тот же запрос'
                    : 'Рассчитать и сохранить новую версию')),
          const SizedBox(height: 12),
          Text(_operation == null
              ? 'Черновик ещё не записан.'
              : 'Черновик входов хранится на этом устройстве отдельно для аккаунта. После подтверждения результат доступен в серверной истории. Удаление приложения удаляет неотправленный черновик.'),
          ExpansionTile(
              title: const Text('Исходная версия'),
              children: [SelectableText(widget.sourceVersionId)]),
        ],
      ]));
}
