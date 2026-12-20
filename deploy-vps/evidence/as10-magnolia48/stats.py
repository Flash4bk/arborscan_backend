import numpy as np,json,csv
from pathlib import Path
df=np.genfromtxt('series.csv',names=True,dtype=None,encoding='utf8',delimiter=',',filling_values=np.nan)
a=df[df['control']==0]
b=df[(df['control']==1)&(df['index']!=0)]
def details(z):
 x=z[np.isfinite(z)]
 return dict(n=len(x),mae=round(float(abs(x).mean()),6),rmse=round(float((x@x/len(x))**.5),6),p95=round(float(np.percentile(abs(x),95)),6),max=round(float(abs(x).max()),6))
def analyze(v):
 return {key:details(v[key]) for key in ['stem','bow','crown','local','dx47','dx48']}
def control(v):
 pair=v[np.isfinite(v['dx47'])&np.isfinite(v['dx48'])]
 return dict(paired=len(pair),valid47=int(np.isfinite(v['dx47']).sum()),valid48=int(np.isfinite(v['dx48']).sum()),
   dx47=details(pair['dx47']-pair['expected_dx']),dx48=details(pair['dx48']-pair['expected_dx']),
   bow=details(v['bow']-v['expected_bow']),crown=details(v['crown']-v['expected_crown']))
assert len(a)==9600 and len(b)==480
r=dict(real=analyze(a),control=control(b),rigid=control(b[b['index']<=12]),flex=control(b[b['index']>12]))
print(json.dumps(r,indent=2))
Path('axis_summary.json').write_text(json.dumps(r,indent=2))
rows=list(csv.DictReader(open('comparison.csv',encoding='utf-8-sig')))
for row in rows:
 v=a[a['clip']==row['sample']];s=b[b['clip']==row['sample']]
 assert len(v)==480 and len(s)==24
 c=control(s)
 for field in ['stem','bow','crown','local']:
  row[field+'_valid']=int(np.isfinite(v[field]).sum())
  row[field+'_rms_px']=details(v[field])['rmse']
 row['median_stem_n']=np.median(v['stem_n']);row['median_crown_n']=np.median(v['crown_n'])
 row['control_n']=c['paired'];row['control_mae47']=c['dx47']['mae'];row['control_mae48']=c['dx48']['mae']
 row['control_bow_mae48']=c['bow']['mae']
with open('detail.csv','w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
