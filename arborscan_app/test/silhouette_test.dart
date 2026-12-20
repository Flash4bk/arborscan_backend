import 'package:arborscan_app/beta_motion.dart';
import 'package:arborscan_app/motion_result.dart';
import 'package:arborscan_app/standing_tree_model.dart';
import 'package:arborscan_app/tree_motion.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  MotionClip clip({bool sky = true}) => MotionClip({
        'folder': 'fixture',
        'width': 200,
        'height': 400,
        'times': [0, 125000, 250000],
        'trees': [
          {
            'sky': sky,
            'mask': Uint8List(0),
            'points': [
              [.5, .8],
              [.5, .6],
              [.5, .4],
              [.4, .2]
            ]
          }
        ]
      });

  test(
      'jump review wraps and ignores camera shifts, missing tips and manual tracking',
      () {
    final c = clip();
    final data = <String, dynamic>{
      'contour': true,
      'rows': List.generate(
          3,
          (i) => <List<double>?>[
                for (int j = 0; j < 4; j++) [.3 + i * .12, .7]
              ]),
      'camera': [
        [0, 0],
        [24, 0],
        [24, 0]
      ]
    };
    c.accept(data);
    expect(c.tipJumpCount, 1);
    expect(c.nextTipJump, 2);
    c.frame = 2;
    expect(c.nextTipJump, 2);
    c.accept({...data, 'contour': false});
    expect(c.nextTipJump, isNull);
    data['rows'][1][3] = null;
    c.accept(data);
    expect(c.nextTipJump, isNull);
  });

  test('only the fallback follows the envelope and only without a manual tip',
      () {
    expect(clip(sky: false).useContour, isFalse);
    final c = clip();
    expect(c.useContour, isTrue);
    c.selected = 2;
    c.place(const Offset(.4, .45));
    expect(c.useContour, isTrue);
    c.selected = 3;
    c.frame = 2;
    c.place(const Offset(.42, .3));
    expect(c.useContour, isFalse);
    c.frame = 0;
    c.place(const Offset(.45, .3));
    c.undo();
    expect(c.useContour, isFalse);
    c.undo();
    expect(c.useContour, isTrue);
    c.select(-1);
    expect(c.useContour, isFalse);
  });

  test('native mode flag, historical result and beta guard agree', () async {
    final c = clip();
    final messenger =
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
    messenger.setMockMethodCallHandler(MotionService.channel, (call) async {
      expect(call.method, 'track');
      return {
        'contour': call.arguments['contour'],
        'rows': List.generate(
            3, (i) => List.generate(4, (j) => [.5, .8 - j * .15])),
      };
    });
    addTearDown(
        () => messenger.setMockMethodCallHandler(MotionService.channel, null));
    c.accept(await MotionService().track(c));
    final data = c.result('Sky').toJson();
    final r = MotionResult.fromJson(data);
    expect(r.contourTip, isTrue);
    final metric =
        MetricMotion(r, VideoScale(10, 300), CameraReference.fixedCamera);
    expect(
        () => selectStandingObservations(
            metric: metric,
            ids: [1, 3],
            heights: [3, 7],
            wind: WindHistory.constant(5),
            start: 0,
            end: 1),
        throwsA(isA<FormatException>()
            .having((e) => e.message, 'reason', contains('силуэта'))));
    expect(MotionResult.fromJson(data..remove('contour')).contourTip, isFalse);
    c.selected = 3;
    c.place(const Offset(.3, .5));
    c.accept(await MotionService().track(c));
    expect(c.result('Patch').contourTip, isFalse);
  });
}
