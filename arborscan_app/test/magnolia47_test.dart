import 'package:arborscan_app/magnolia_samples.dart';
import 'package:arborscan_app/magnolia_samples47.dart';
import 'package:arborscan_app/wind_response_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('both versions use the same ordered minutes and wind measurements', () {
    expect(magnoliaSamples47.map((s) => (s.label, s.speed)),
        magnoliaSamples.map((s) => (s.label, s.speed)));
    expect(magnoliaSamples47.every((s) => s.frames == 480 && s.total == 480),
        isTrue);
    for (var i = 0; i < magnoliaSamples.length; i++) {
      final a = magnoliaSamples[i], b = magnoliaSamples47[i];
      if (a.frames == b.frames) {
        expect(b.referenceSd, a.referenceSd);
        expect(b.referenceRange, a.referenceRange);
      }
    }
  });

  testWidgets('switching tracker preserves minute and selected statistic',
      (t) async {
    t.view.physicalSize = const Size(375, 850);
    t.view.devicePixelRatio = 1;
    addTearDown(t.view.resetPhysicalSize);
    addTearDown(t.view.resetDevicePixelRatio);
    await t.pumpWidget(const MaterialApp(home: WindResponsePage()));
    await t.tap(find.text('Размах'));
    await t.pumpAndSettle();
    await t.tap(find.byTooltip('Следующее измерение'));
    await t.pumpAndSettle();
    for (final old in [true, false]) {
      await t.tap(find.text(old ? '46 · Участок' : '47 · Силуэт'));
      await t.pumpAndSettle();
      final sample = (old ? magnoliaSamples : magnoliaSamples47)[1];
      expect(find.text(sample.label), findsOneWidget);
      expect(find.textContaining('2 из 20'), findsOneWidget);
      expect(find.textContaining('Размах по X'), findsOneWidget);
      final rms = sample.rmse!.toStringAsFixed(2).replaceAll('.', ',');
      expect(find.textContaining('RMS  $rms'), findsOneWidget);
      expect(t.takeException(), isNull);
    }
  });
}
