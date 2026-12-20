import numpy as np,sys,json,csv,hashlib
from pathlib import Path
from scipy.io import loadmat
src,prev=map(Path,sys.argv[1:3])
orig=loadmat(src/'direct_field_measurements.mat',simplify_cells=True)
keys=list(orig['sample_names'])
rows=[]; pooled=[];controls=[];timeline=[]
def stat(x):return round(float(x),6)
def metric(z,number):
 a=np.abs(z)
 return {k+str(number):stat(v) for k,v in zip(['mae','rmse','p95','max'],[a.mean(),np.mean(z*z)**.5,np.percentile(a,95),a.max()])}
def write(name,items):
 with open(name,'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def get(p):
 return [json.loads(x) for x in p.read_text().splitlines()]
for k in np.argsort(orig['U'],kind='stable'):
 name=keys[k]
 f=Path('phone')/(name+'.jsonl')
 if not f.exists() or not f.with_name(name+'-control.jsonl').exists():continue
 rec=get(f)
 assert len(rec)==480
 ref=json.loads((prev/'device'/(name+'.mp4.json')).read_bytes())
 t=np.array(ref['times']);idx=(np.arange(480)*15+7)//8
 assert np.max(abs(t-idx*1e6/15))<1.01
 truth=-orig['delta'][idx,k]
 x=np.array([[p[i][0]*359 if p[i] else np.nan for p in rec] for i in [1,2]])
 s24=np.array([p[3][0]*359 for p in ref['top']['rows']])
 mask=np.isfinite(x).all(axis=0)
 def center(v):return v-np.mean(v[...,mask],axis=-1,keepdims=True)
 err=center(x-truth)
 phone=center(s24-truth)
 z=err[:,mask]
 wind=float(orig['U'][k])
 pooled.append((wind,z,phone[mask]))
 count=sum(1 for p in rec if p[3])
 r=dict(sample=name,wind=stat(wind),paired=int(mask.sum()),n47=int(np.isfinite(x[0]).sum()),n48=int(np.isfinite(x[1]).sum()),**metric(z[0],47),**metric(z[1],48),mae47_phone=stat(abs(phone[mask]).mean()),axis=count,nMarkers=len(rec[0][3] or [])-9)
 rows.append(r)
 for j,p in enumerate(rec):
  timeline.append(dict(sample=name,frame=int(idx[j]+1),time_us=int(t[j]),ref=stat(center(truth)[j]),tip47=stat(center(x)[0,j]),tip48=stat(center(x)[1,j]),error47=stat(err[0,j]),error48=stat(err[1,j])))
 print(name,wind,r['mae47'],r['mae48'],r['axis'],r['nMarkers'])
def group(items):
 a=np.concatenate([x for _,x,y in items],axis=1)
 s=np.concatenate([y for _,x,y in items])
 return dict(videos=len(items),n=a.shape[1],**metric(a[0],47),**metric(a[1],48),mae47_phone=stat(abs(s).mean()),improved=sum(int(abs(x[1]).mean()<abs(x[0]).mean()) for _,x,_ in items),gain=stat(100*(1-abs(a[1]).mean()/abs(a[0]).mean())),outliers=[int(sum(abs(e)>10)) for e in a])
if len(rows)==20:
 results={k:group([t for t in pooled if t[0]>=s]) for k,s in [('all',0),('ge10',10),('ge14',14)]}
 print(results)
 write('comparison.csv',rows)
 write('frames.csv',timeline)
 Path('comparison.json').write_text(json.dumps(results,indent=2))
