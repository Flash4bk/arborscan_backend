import 'package:arborscan_app/motion_result.dart';
import 'package:arborscan_app/motion_charts.dart';
import 'dart:io';

import 'package:arborscan_app/app_theme.dart';
import 'package:arborscan_app/calculations_page.dart';
import 'package:arborscan_app/tree_motion.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;

Map<String, dynamic> clip({bool trees = true, String folder = ''}) => {
      'folder': folder,
      'times': [0, 120000, 260000],
      'width': 256,
      'height': 144,
      'trees': trees
          ? [
              {
                'mask': Uint8List.fromList(
                    img.encodePng(img.Image(width: 2, height: 2))),
                'points': [
                  [.5, .9],
                  [.5, .6],
                  [.5, .4],
                  [.5, .15]
                ]
              }
            ]
          : [],
    };
List<List<List<double>?>> result() => List.generate(
    3, (i) => List.generate(4, (j) => i == 1 && j == 2 ? null : [.5, .5, .9]));

void main() {
  MotionResult sample() {
    final c = MotionClip(clip());
    c.accept({
      'rows': result(),
      'camera': [
        [0.0, 0.0, 0.0],
        null,
        [2.0, -3.0, 6.0]
      ],
      'recoveries': [0, 0, 1, 0],
      'comparison': [1, 2, 1, 1]
    });
    return c.result('Испытание');
  }

  test(
      'graph subtracts camera translation independently and never invents data',
      () {
    final r = sample();
    expect(r.delta(1, 0, false), Offset.zero);
    expect(r.delta(1, 0, true), isNull);
    expect(r.delta(1, 2, false), isNull);
    expect(r.delta(2, 0, true), const Offset(-2, 3));
    expect(r.returns, 1);
    expect(r.reliable, 1);
    expect(r.complete, 2);
  });
  test('reopen without cache or media preserves points, gaps and timing',
      () async {
    final folder = Directory.systemTemp.createTempSync('arbor-results');
    addTearDown(() => folder.deleteSync(recursive: true));
    final a = MotionArchive(folder);
    final first = await a.save(sample());
    await a.save(sample());
    final fresh = MotionArchive(folder);
    expect((await fresh.list()).length, 2);
    final restored = await fresh.read(first);
    expect(restored.delta(2, 0, true), const Offset(-2, 3));
    expect(restored.firstLost, 1);
    expect(restored.times, [0, 120000, 260000]);
    expect(restored.anchors['0']['0'], [.5, .9]);
    expect(restored.comparison, [1, 2, 1, 1]);
  });
  testWidgets(
      'review graphs, change axis, hide correction and guard saved version',
      (tester) async {
    tester.view.physicalSize = const Size(340, 780);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    await tester.pumpWidget(MaterialApp(
        theme: AppTheme.light(), home: MotionCharts(sample(), saved: true)));
    await tester.pumpAndSettle();
    expect(find.text('Сохранить результат'), findsNothing);
    expect(find.textContaining('v39   1'), findsOneWidget);
    for (final text in ['Y вниз', 'Вычесть сдвиг камеры']) {
      final f = find.text(text);
      if (f.evaluate().isEmpty) {
        await tester.scrollUntilVisible(f, 140,
            scrollable: find.byType(Scrollable).first);
      } else {
        await tester.ensureVisible(f);
      }
      await tester.pumpAndSettle();
      await tester.tap(f);
      await tester.pumpAndSettle();
    }
    expect(tester.takeException(), isNull);
  });

  test('independent manual keyframes, undo, gap and reset', () {
    final c = MotionClip(clip());
    expect(c.ready, isTrue);
    c.accept(result());
    expect(c.nextGap, 1);
    c.showGap();
    expect(c.selected, 2);
    c.place(const Offset(.4, .1));
    expect(c.anchors['1'], {
      '2': [.4, .1]
    });
    expect(c.anchors['0']!['2'], [.5, .4]);
    c.place(const Offset(.45, .2));
    c.undo();
    expect(c.at(1, 2), const Offset(.4, .1));
    c.undo();
    expect(c.at(1, 2), isNull);
    c.select(0);
    expect(c.tracks, isNull);
    expect(c.edited, isFalse);
  });
  test('manual fallback and timestamps', () {
    final c = MotionClip(clip(trees: false));
    expect(c.ready, isFalse);
    for (int n = 0; n < 4; n++) {
      c.place(Offset(.5, .8 - n * .2));
    }
    expect(c.ready, isTrue);
    expect(c.anchors['0']!.length, 4);
    expect(
        () => MotionClip({
              ...clip(),
              'times': [0, 10, 9]
            }),
        throwsFormatException);
    expect(() => c.accept([]), throwsFormatException);
  });

  testWidgets(
      'open local clip, edit, track, recover missing point, cancel replacement',
      (tester) async {
    tester.view.physicalSize = const Size(360, 780);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    final folder = Directory.systemTemp.createTempSync('arborscan-motion');
    addTearDown(() => folder.deleteSync(recursive: true));
    for (int i = 0; i < 3; i++) {
      File('${folder.path}/$i.jpg')
          .writeAsBytesSync(img.encodeJpg(img.Image(width: 256, height: 144)));
    }
    int calls = 0;
    final binary =
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
    binary.setMockMethodCallHandler(MotionService.channel, (call) async {
      if (call.method == 'choose') return clip(folder: folder.path);
      if (call.method == 'track') {
        calls++;
        final anchors = call.arguments as Map;
        expect(anchors['0']['0'][0], closeTo(.5, .01));
        if (calls == 2) expect(anchors['1']['2'][0], closeTo(.5, .01));
        final rows = result();
        if (calls == 2) rows[1][2] = [.5, .5, 1.0];
        return rows;
      }
      return null;
    });
    addTearDown(
        () => binary.setMockMethodCallHandler(MotionService.channel, null));
    await tester.pumpWidget(MaterialApp(
        theme: AppTheme.light(),
        home: CalculationsPage(onStartAnalysis: () {})));
    Future<void> tap(Finder f) async {
      await tester.ensureVisible(f);
      await tester.pumpAndSettle();
      await tester.tap(f);
      await tester.pumpAndSettle();
    }

    await tap(find.text('Динамика дерева'));
    await tap(find.text('Выбрать видео'));
    await tap(find.text('Править точки'));
    await tap(find.byKey(const ValueKey('motion-canvas')));
    await tap(find.text('Отследить точки'));
    await tap(find.text('Найти потерянную точку'));
    expect(find.textContaining('Точка 3 ·'), findsOneWidget);
    await tap(find.byKey(const ValueKey('motion-canvas')));
    await tap(find.text('Пересчитать траектории'));
    expect(calls, 2);
    expect(find.textContaining('Все четыре точки'), findsOneWidget);
    await tap(find.byTooltip('Закрыть видео'));
    await tap(find.text('Отмена'));
    await tap(find.byTooltip('Воспроизвести'));
    await tester.pump(const Duration(seconds: 1));
    await tester.pumpAndSettle();
    expect(tester.takeException(), isNull);
  });
}
