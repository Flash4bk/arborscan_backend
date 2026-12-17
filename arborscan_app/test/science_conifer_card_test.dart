import 'dart:convert';
import 'dart:io';
import 'dart:ui' as ui;
import 'package:arborscan_app/app_theme.dart';
import 'package:arborscan_app/science_result_card.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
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

  testWidgets('compared limits fit a narrow screen and scale with text',
      (tester) async {
    final result = jsonDecode(
        File('test/fixtures/conifer_wind_v1.json').readAsStringSync());
    addTearDown(() => tester.binding.setSurfaceSize(null));
    for (final scale in [1.0, 1.5]) {
      final capture = GlobalKey();
      await tester.binding.setSurfaceSize(Size(scale == 1 ? 390 : 340, 1700));
      await tester.pumpWidget(MaterialApp(
        theme: scale == 1 ? AppTheme.light() : AppTheme.dark(),
        home: Scaffold(
            body: MediaQuery(
          data: MediaQueryData(textScaler: TextScaler.linear(scale)),
          child: SingleChildScrollView(
              child: RepaintBoundary(
                  key: capture, child: ScienceResultCard(result: result))),
        )),
      ));
      await tester.pumpAndSettle();
      expect(find.text('17.25 м/с'), findsOneWidget);
      expect(find.text('14.06 м/с'), findsOneWidget);
      expect(find.textContaining('32.80 кН·м'), findsOneWidget);
      expect(tester.takeException(), isNull);
      final output = Platform.environment['ARBORSCAN_CONIFER_PNG'];
      if (output != null && scale == 1) {
        final area =
            capture.currentContext!.findRenderObject() as RenderRepaintBoundary;
        await tester.runAsync(() async {
          final image = await area.toImage(pixelRatio: 2);
          final bytes = await image.toByteData(format: ui.ImageByteFormat.png);
          await File(output).writeAsBytes(bytes!.buffer.asUint8List());
          image.dispose();
        });
      }
    }
  });
}
