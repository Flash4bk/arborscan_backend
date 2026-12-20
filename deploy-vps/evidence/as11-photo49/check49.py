import sys,json,math
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from arborscan_v4.reference_geometry import reference_geometry
from arborscan_science.section import section_capacity
cases=json.loads(Path("cases.json").read_bytes())
assert len(cases)==20
results=[]
def same(x,y):
 assert x==y or (x is not None and y is not None and math.isclose(x,y,rel_tol=1e-10)),(x,y)
for row in cases:
 snap=row['snapshot']
 ref=snap['reference']
 g=reference_geometry(ref,include_crown_base=True)
 weather=snap.get('environment',{}).get('weather')
 source={key+'_m':g[key]['value'] for key in ('crown_width','crown_height','crown_base_height','tree_height')}
 source.update(speeds_m_s={'ordinary':12 if weather else None,'gust':26 if weather else None},weather=weather)
 result=section_capacity(row['inputs'],wind_source=source)
 t=result['critical_wind']
 same(result['capacity_nm'],row['breakMoment'])
 same(result['root_capacity_nm'],row['rootMoment'])
 same(t['stem_break_m_s'],row['stem'])
 same(t['uprooting_m_s'],row['root'])
 if weather:
  same(result['wind_load']['gust']['moment_nm'],0.6*.35*math.pi*4.5*26**2*13.7)
 else:assert result['wind_load']['gust'] is None
 results.append({k:v for k,v in row.items() if k not in ('snapshot','inputs')} | {'has_wind':bool(weather),'same_as_python':True})
Path('parity.json').write_text(json.dumps(results,indent=2))
Path('return49.json').write_text(json.dumps([section_capacity(row['inputs'],wind_source={**source,'weather':None,'speeds_m_s':{'ordinary':None,'gust':None}}) for row in cases if 'environment' not in row['snapshot']]))
print('Checked', len(results),'cases',results[0],results[2])
