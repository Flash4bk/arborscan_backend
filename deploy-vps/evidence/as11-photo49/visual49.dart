import 'dart:ui' as ui;
import 'dart:io';
import 'dart:convert';
import 'package:arborscan_app/silhouette_lines.dart';
import 'package:arborscan_app/reference_measurement.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:arborscan_app/app_theme.dart';
import 'package:arborscan_app/stability_card.dart';
import 'package:arborscan_app/photo_stability.dart';
import 'package:arborscan_app/science_section.dart';
import 'photo_stability_test.dart' show tree49, photo49;

void main() {
  final dir = Directory(Platform.environment['AS_WORK']!);
  setUpAll(() async {
    for (final entry in {
      'Atlas': 'assets/fonts/DejaVuSans.ttf',
      'Literata': 'assets/fonts/Literata.ttf',
      'MaterialIcons': 'fonts/MaterialIcons-Regular.otf',
    }.entries) {
      final loader = FontLoader(entry.key)
        ..addFont(rootBundle.load(entry.value));
      await loader.load();
    }
  });
  testWidgets('screens', (t) async {
    t.view.physicalSize = const Size(412, 1060);
    t.view.devicePixelRatio = 1;
    addTearDown(t.view.resetPhysicalSize);
    addTearDown(t.view.resetDevicePixelRatio);
    final key = GlobalKey();
    Future<void> save(String name) async {
      await t.pumpAndSettle();
      final root =
          key.currentContext!.findRenderObject() as RenderRepaintBoundary;
      await t.runAsync(() async {
        final im = await root.toImage(pixelRatio: 1);
        final b = await im.toByteData(format: ui.ImageByteFormat.png);
        await File(
          '${dir.path}/$name.png',
        ).writeAsBytes(b!.buffer.asUint8List());
        im.dispose();
      });
    }

    Future<void> show(String name, Map snapshot, bool dark) async {
      await t.pumpWidget(
        RepaintBoundary(
          key: key,
          child: MaterialApp(
            key: UniqueKey(),
            theme: dark ? AppTheme.dark() : AppTheme.light(),
            debugShowCheckedModeBanner: false,
            home: Scaffold(
              appBar: AppBar(title: const Text("Расчёты по отчёту")),
              body: SingleChildScrollView(
                padding: const EdgeInsets.symmetric(horizontal: 16),
                child: StabilityCard(snapshot: snapshot, review: (_) {}),
              ),
            ),
          ),
        ),
      );
      await save(name);
    }

    await show("pine", photo49(), false);
    await show("spruce", photo49(name: 'Picea abies', gust: 16), true);
    await show("oak", photo49(name: 'Quercus robur', gust: null), false);
    final cases = [];
    for (final name in wetWood.keys) {
      for (final wind in [false, true]) {
        final snap = photo49(name: name);
        if (!wind) snap.remove('environment');
        final p = PhotoStability.from(tree49(), snap);
        final inputs = sectionInputs({
          ...p.form,
          'assumptions_confirmed': true,
          'root_conditions': true,
        });
        cases.add({
          'species': name,
          'inputs': inputs,
          'snapshot': snap,
          'stem': p.stem!.speed,
          'root': p.root?.speed,
          'breakMoment': p.breakMoment,
          'rootMoment': p.rootMoment,
        });
      }
    }
    File('${dir.path}/cases.json').writeAsStringSync(jsonEncode(cases));
  });
  test("Earlier magnolia masks under hypothetical scale only", () {
    final items = <String, dynamic>{};
    for (final mask in Directory(
      '${dir.path}/../release48/masks',
    ).listSync().whereType<File>().where((f) => f.path.endsWith('.png'))) {
      final raw = mask.readAsBytesSync();
      final tree = treeFromMask(
        raw,
        width: 360,
        height: 640,
        lengthM: 2,
        reference: const [Offset(.1, .8), Offset(.1, .7)],
        outline: const [Offset(.1, .8), Offset(.1, .7), Offset(.13, .7)],
        samePlane: true,
      );
      final extras = tree == null ? null : proposeLines(tree, raw);
      if (extras != null) {
        ReferenceMeasurement.fromJson({
          ...tree!.toJson(),
          for (final e in extras.entries)
            e.key: ReferenceMeasurement.encode(e.value),
        });
      }
      items[mask.uri.pathSegments.last] = {
        'tree': tree != null,
        'trunk': extras?.containsKey('trunk') ?? false,
        'crown': extras?.containsKey('crown_height') ?? false,
      };
    }
    expect(items.length, 20);
    File('${dir.path}/masks.json').writeAsStringSync(jsonEncode(items));
  });
}
