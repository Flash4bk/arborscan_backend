import 'dart:convert';
import 'dart:math' as math;
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as im;
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:arborscan_app/photo_stability.dart';
import 'package:arborscan_app/stability_card.dart';
import 'package:arborscan_app/reference_preview.dart';
import 'package:arborscan_app/silhouette_lines.dart';
import 'package:arborscan_app/reference_measurement.dart';
import 'package:arborscan_app/science_section.dart';
import 'package:arborscan_app/science_section_page.dart';
import 'package:arborscan_app/science_section_service.dart';
import 'package:arborscan_app/report_history_service.dart';
import 'science_section_service_test.dart' show scienceOwner, scienceSource;

ReferenceMeasurement tree49(
    {double level = 1.3,
    double diameter = .20,
    bool stem = true,
    bool crown = true}) {
  final y = .95 - level / 20;
  return ReferenceMeasurement(
      version: 2,
      width: 600,
      height: 1000,
      lengthM: 2,
      samePlane: true,
      reference: const [Offset(.1, .95), Offset(.1, .85)],
      tree: const [Offset(.5, .95), Offset(.5, .05)],
      crown: const [Offset(.375, .2), Offset(.625, .2)],
      crownHeight: crown ? const [Offset(.5, .35), Offset(.5, .05)] : [],
      trunk: stem
          ? [Offset(.5 - diameter / 24, y), Offset(.5 + diameter / 24, y)]
          : [],
      trunkAxis: stem ? const [Offset(.5, .9), Offset(.5, .8)] : [],
      outline: const [Offset(.1, .95), Offset(.1, .85), Offset(.11, .95)]);
}

Map<String, dynamic> photo49(
        {String name = 'Pinus sylvestris',
        ReferenceMeasurement? ref,
        double? gust = 26}) =>
    {
      'reference': (ref ?? tree49()).toJson(),
      'report': {
        'species': {'scientific_name': name}
      },
      'environment': {
        'weather': {
          'source': 'Open-Meteo',
          'kind': 'historical',
          'data_at': '2026-06-16T15:00:00Z',
          'status': 'ok',
          'units': 'C_m/s_degrees_hPa_percent',
          'value': {'wind_speed_m_s': 12, 'wind_gust_m_s': gust}
        }
      }
    };
void main() {
  test('Pine static limits match independent loads at two different lever arms',
      () {
    final p = PhotoStability.from(tree49(), photo49());
    expect(p.area, closeTo(4.5 * math.pi, 1e-8));
    expect(p.stem!.capacity, closeTo(12250 * math.pi, 1e-6));
    expect(p.root!.capacity, closeTo(25920, 1e-6));
    expect(p.stem!.lever, closeTo(13.7, 1e-9));
    expect(p.root!.lever, closeTo(15, 1e-9));
    for (final limit in [p.stem!, p.root!]) {
      expect(limit.load(limit.speed), closeTo(limit.capacity, 1e-7));
      expect(limit.reached(limit.speed), isTrue);
      expect(limit.reached(limit.speed - .01), isFalse);
    }
    expect(p.stem!.reached(26), isFalse);
    expect(p.root!.reached(26), isTrue);
    expect(p.conclusion, 'Порог вывала ниже');
    expect(() => sectionInputs(p.form), throwsFormatException);
    expect(() => sectionInputs({...p.form, 'assumptions_confirmed': true}),
        throwsFormatException);
    final inputs = sectionInputs(
        {...p.form, 'assumptions_confirmed': true, 'root_conditions': true});
    expect(inputs['root_model']['species'], 'Pinus sylvestris');
    expect(inputs['diameter']['value'], closeTo(.2, 1e-10));
    expect(inputs['section_height']['value'], closeTo(1.3, 1e-10));
    expect(inputs['critical_wind']['include_report_wind'], true);
  });
  test('Spruce, range, unsuitable section, unavailable crown and no scale', () {
    final p = PhotoStability.from(tree49(), photo49(name: 'Ель европейская'));
    expect(p.strength, 43);
    for (final d in [.16, .23]) {
      expect(
          PhotoStability.from(
                  tree49(diameter: d), photo49(name: 'Ель европейская'))
              .root,
          isNotNull);
    }
    expect(
        photoReference({
          'reference': {...tree49().toJson(), 'scale_origin': null}
        }),
        isNull);
    expect(p.root!.capacity, closeTo(23760, 1e-6));
    for (final ref in [tree49(level: .2), tree49(diameter: .31)]) {
      final z = PhotoStability.from(ref, photo49());
      expect(z.root, isNull);
      expect(z.stem, isNotNull);
      expect(z.form['include_root'], false);
    }
    expect(PhotoStability.from(tree49(level: 13), photo49()).stem, isNull);
    expect(PhotoStability.from(tree49(crown: false), photo49()).stem, isNull);
    expect(PhotoStability.from(tree49(stem: false), photo49()).root, isNull);
    expect(
        photoReference({
          'reference': {...tree49().toJson(), 'same_plane': false}
        }),
        isNull);
  });
  test(
      'Manual annotation overrides prediction including unknown names. Ten priors',
      () {
    final snap = photo49();
    snap['report']['species_annotation'] = {'display_name': 'Дуб черешчатый'};
    final p = PhotoStability.from(tree49(), snap);
    expect(p.strength, 66);
    expect(p.root, isNull);
    snap['report']['species_annotation']['display_name'] = 'Сосна';
    expect(PhotoStability.from(tree49(), snap).stem, isNull);
    expect(wetWood.length, 10);
    for (final item in wetWood.entries) {
      final z = PhotoStability.from(tree49(), photo49(name: item.value.$1));
      expect(z.strength, item.value.$2);
    }
  });
  test(
      'Missing, invalid and calm wind stay distinct. Cd scales speed but not capacity',
      () {
    final snap = photo49(gust: 0);
    final a = PhotoStability.from(tree49(), snap);
    expect(a.gust, 0);
    expect(PhotoStability.from(tree49(), photo49(gust: null)).gust, isNull);
    snap['environment']['weather']['units'] = 'km/h';
    final b = PhotoStability.from(tree49(), snap, drag: .7);
    expect(b.gust, isNull);
    expect(b.mean, isNull);
    expect(b.form['use_report_wind'], false);
    expect(b.stem!.capacity, a.stem!.capacity);
    expect(b.stem!.speed, closeTo(a.stem!.speed / math.sqrt(2), 1e-8));
  });
  test('Mask proposes DBH, axis and crown base but refuses a fork or a crop',
      () {
    final ref = tree49(stem: false, crown: false);
    final mask = im.Image(width: 600, height: 1000, numChannels: 4);
    final ink = im.ColorRgba8(255, 255, 255, 255);
    im.fillRect(mask, x1: 295, x2: 304, y1: 340, y2: 950, color: ink);
    im.fillRect(mask, x1: 225, x2: 374, y1: 50, y2: 349, color: ink);
    final overlay =
        treeMaskOverlay(im.encodePng(mask), 600, 1000, binary: true)!;
    final primary = treeFromMask(overlay,
        width: 600,
        height: 1000,
        lengthM: 2,
        reference: ref.reference,
        outline: ref.outline,
        samePlane: true)!;
    expect(primary.heightM, closeTo(18, .03));
    expect(primary.crownM, closeTo(3, .03));
    expect(proposeLines(primary, overlay)!.keys,
        containsAll(['trunk', 'trunk_axis', 'crown_height']));
    expect(
        treeFromMask(overlay,
            width: 600,
            height: 1000,
            lengthM: 2,
            reference: ref.reference,
            outline: ref.outline,
            samePlane: false),
        isNull);
    final lines = proposeLines(
        ref, treeMaskOverlay(im.encodePng(mask), 600, 1000, binary: true)!)!;
    final next = ReferenceMeasurement.fromJson({
      ...ref.toJson(),
      for (final item in lines.entries)
        item.key: ReferenceMeasurement.encode(item.value)
    });
    expect(next.trunkM, closeTo(.20, .001));
    expect(next.trunkLevelM, closeTo(1.3, .001));
    expect(next.crownBaseM, closeTo(12, .12));
    expect(
        proposeLines(next,
            treeMaskOverlay(im.encodePng(mask), 600, 1000, binary: true)!),
        isNull);
    im.fillRect(mask, x1: 320, x2: 331, y1: 800, y2: 930, color: ink);
    expect(
        proposeLines(
            ref, treeMaskOverlay(im.encodePng(mask), 600, 1000, binary: true)!),
        isNull);
    expect(
        proposeLines(ref,
            im.encodePng(im.Image(width: 600, height: 1000, numChannels: 4))),
        isNull);
  });
  testWidgets(
      'Narrow layout, archived gust, review and no duplication in saved result',
      (t) async {
    t.view.physicalSize = const Size(320, 800);
    t.view.devicePixelRatio = 1;
    addTearDown(t.view.resetPhysicalSize);
    addTearDown(t.view.resetDevicePixelRatio);
    Map? form;
    Future<void> show(Map snapshot) => t.pumpWidget(MaterialApp(
        home: Scaffold(
            body: MediaQuery(
                data: const MediaQueryData(textScaler: TextScaler.linear(1.6)),
                child: SingleChildScrollView(
                    child: StabilityCard(
                        snapshot: snapshot, review: (f) => form = f))))));
    await show(photo49());
    expect(find.text('Порог достигнут · вывал'), findsOneWidget);
    expect(find.textContaining('Архив'), findsOneWidget);
    final review = find.text('Проверить и сохранить расчёт');
    await t.ensureVisible(review);
    await t.pumpAndSettle();
    await t.tap(review);
    await t.pumpAndSettle();
    expect(form!['root_species'], 'Pinus sylvestris');
    expect(t.takeException(), isNull);
    await show({...photo49(), 'science_result': {}});
    expect(find.text('Устойчивость дерева'), findsNothing);
  });
  testWidgets(
      'Review opens populated scenario without submitting, then protects an existing draft',
      (t) async {
    SharedPreferences.setMockInitialValues(
        {'arborscan_auth_token': 'first', 'arborscan_user_id': scienceOwner});
    final service = ScienceSectionService(
        history: ReportHistoryService(
            clientFactory: () => MockClient((r) async {
                  expect(r.method, 'GET');
                  return http.Response(
                      jsonEncode({
                        'science_version': 1,
                        'methods': [sectionMethodId],
                        'section_wind_load': true,
                        'critical_wind_method': criticalWindMethodId,
                        'root_model_method': 'conifer_anchorage_v1'
                      }),
                      200);
                })));
    final snap = photo49();
    final form = PhotoStability.from(tree49(), snap).form;
    Future<void> open() async {
      await t.pumpWidget(MaterialApp(
          home: ScienceSectionPage(
              key: UniqueKey(),
              service: service,
              sourceVersionId: scienceSource,
              sourceSnapshot: snap,
              proposal: form)));
      await t.runAsync(
          () => Future<void>.delayed(const Duration(milliseconds: 40)));
      await t.pumpAndSettle();
    }

    await open();
    String diameter() => t
        .widget<TextField>(find.byKey(const ValueKey('diameter_text')))
        .controller!
        .text;
    expect(double.parse(diameter()), closeTo(.2, 1e-8));
    expect(find.textContaining('Данные перенесены'), findsOneWidget);
    await t.runAsync(() => service
        .saveForm('first', scienceSource, {...form, 'diameter_text': '0.19'}));
    await open();
    expect(diameter(), '0.19');
    expect(find.textContaining('Открыт прежний сценарий'), findsOneWidget);
  });
}
