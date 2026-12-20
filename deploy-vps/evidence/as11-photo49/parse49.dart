import 'dart:convert';
import 'dart:io';
import 'package:image/image.dart' as im;
import 'report_export_test.dart' show fixturePhoto;
import 'package:flutter_test/flutter_test.dart';
import 'package:arborscan_app/science_section.dart';
import 'package:arborscan_app/report_export_data.dart';
import 'package:arborscan_app/report_pdf.dart';
import 'photo_stability_test.dart' show photo49;

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  test(
    'Round trip actual Python section results, with synthetic persistence identifiers',
    () async {
      final dir = Directory(Platform.environment['AS_WORK']!);
      final results =
          jsonDecode(File('${dir.path}/return49.json').readAsStringSync())
              as List;
      expect(results.length, 10);
      const old = '11111111-1111-4111-8111-111111111111';
      const id = '22222222-2222-4222-8222-222222222222';
      for (final result in results) {
        result.addAll({
          'source_version_id': old,
          'result_id': id,
          'input_verification': 'user_supplied_not_field_verified',
          for (final s in [
            'image_sha256',
            'source_payload_sha256',
            'result_sha256',
            'implementation_sha256',
          ])
            s: 'b' * 64,
        });
        final parsed = SectionScienceResult.parse(result);
        expect(parsed?.thresholds, isNotNull);
        if (result['root_estimate'] != null) {
          final snap = photo49(name: result['root_estimate']['species']);
          snap.remove('environment');
          final data = ReportExportData(
            photo: im.encodePng(
              im.copyResize(
                im.decodeImage(fixturePhoto())!,
                width: 600,
                height: 1000,
              ),
            ),
            local: true,
            record: {'analysis_id': 'test-AS18', 'version_id': id},
            snapshot: {
              'version': 1,
              'kind': 'reference',
              'science_result': result,
              ...snap,
            },
          );
          final pdf = await buildReportPdf(data);
          expect(String.fromCharCodes(pdf.take(5)), '%PDF-');
          expect(pdf.length, greaterThan(10000));
          print(
            '${result['root_estimate']['species']} PDF bytes ${pdf.length}',
          );
        }
      }
    },
  );
}
