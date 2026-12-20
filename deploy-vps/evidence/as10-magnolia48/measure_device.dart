import 'dart:convert';
import 'dart:io';
import 'axis_motion.dart';

void main(){
 final sink = File('series.csv').openWrite();
 sink.writeln('clip,control,index,stem,bow,crown,local,stem_n,crown_n,dx47,dx48,expected_dx,expected_bow,expected_crown');
 for(final f in Directory('phone').listSync().whereType<File>().where((f)=>f.path.endsWith('.jsonl'))){
  final name=f.uri.pathSegments.last.split('.').first;
  final ctrl=name.endsWith('-control');
  final data=f.readAsLinesSync().map((s)=>jsonDecode(s) as List).toList();
  final axis=AxisMotion.parse(data.map((e)=>e[3]).toList(),data.length,360,640)!;
  final init=data.first[0];
  final deltaY=(init[0][1]-init[1][1])*639;
  for(int j=0;j<data.length;j++){
    final s=axis.samples[j],row=data[j][0],g=data[j][5];
    final old=row[0]==null||row[1]==null? null:359*((row[1][0]-init[1][0])-(row[0][0]-init[0][0]));
    final delta=deltaY/axis.span;
    final truth=deltaY/g[1];
    sink.writeln([name.split('-').first,ctrl?1:0,j,s.stem,s.bow,s.crown,s.local,s.stemCount,s.crownCount,old,s.shiftAt(delta),
       if(ctrl) ...[g[3]*truth*truth,-g[3]/4,g[4]] else ...[null,null,null]
     ].map((v)=>v??'').join(','));
  }
 }
 sink.close();
}
