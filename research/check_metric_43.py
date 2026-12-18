from pathlib import Path
import math, json, csv, sys
folder=Path(sys.argv[1])
data=json.loads((folder/'control.json').read_text(encoding='utf-8'))
rows=list(csv.DictReader((folder/'control.csv').open(encoding='utf-8')))
assert len(rows)==len(data['frames'])*4
assert data['beta_kg_s'] is None
errors={'displacement_m':0.,'velocity_m_s':0.,'acceleration_m_s2':0.,'speed_m_s':0.}
csv_diff=0.; derivatives=0
for i,frame in enumerate(data['frames']):
 t=frame['time_s']
 for j,point in enumerate(frame['points']):
  k=j+1
  expected={
   'displacement_xz_m':[k*(.2*t+.05*t*t),k*(.3*t-.04*t*t)*.75],
   'velocity_xz_m_s':[k*(.2+.1*t),k*(.3-.08*t)*.75],
   'acceleration_xz_m_s2':[k*.1,-k*.08*.75]
  }
  row=rows[4*i+j];assert int(row['point'])==k and abs(float(row['time_s'])-t)<1e-10
  for key,err_key,cols in [
   ('displacement_xz_m','displacement_m',['displacement_x_m','displacement_z_m']),
   ('velocity_xz_m_s','velocity_m_s',['velocity_x_m_s','velocity_z_m_s']),
   ('acceleration_xz_m_s2','acceleration_m_s2',['acceleration_x_m_s2','acceleration_z_m_s2'])
  ]:
   v=point[key]
   if key!='displacement_xz_m' and (i<2 or i>=len(data['frames'])-2):
    assert v is None and all(row[x]=='' for x in cols)
   else:
    assert v is not None
    errors[err_key]=max(errors[err_key],*(abs(a-b) for a,b in zip(v,expected[key])))
    csv_diff=max(csv_diff,*(abs(float(row[col])-x) for col,x in zip(cols,v)))
  if point['velocity_xz_m_s'] is not None:
   derivatives+=1
   errors['speed_m_s']=max(errors['speed_m_s'],abs(float(row['speed_m_s'])-math.hypot(*expected['velocity_xz_m_s'])))
assert max(errors.values())<1e-8 and csv_diff<1e-8
stem=data['stem']; cylinder=math.pi*(.4/2)**2*10;cone=cylinder/3
assert abs(stem['volume_m3']-cylinder)<1e-12
assert abs(stem['stem_mass_kg']-cylinder*800)<1e-9
assert abs(data['validation']['cone_volume_m3']-cone)<1e-12
assert abs(data['validation']['cone_mass_kg']-cone*800)<1e-9
summary={'synthetic':True,'frames':len(data['frames']),'physical_point_observations':len(rows),'velocity_acceleration_observations':derivatives,'max_error':errors,'csv_vs_json_max_abs_error':csv_diff,'cylinder_m3':stem['volume_m3'],'cylinder_kg':stem['stem_mass_kg'],'cone_m3':data['validation']['cone_volume_m3'],'cone_kg':data['validation']['cone_mass_kg'],'scale_m_per_px':data['calibration']['m_per_px'],'example_point4_at_0_642_s':data['frames'][5]['points'][3]}
(folder/'verification.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
