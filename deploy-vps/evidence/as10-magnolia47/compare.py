"""Pair Android 46/47 by original frame, using the unmodified Stanford MAT.
Usage: python compare.py <folder containing direct_field_measurements.mat and MP4> <release46> <release47>
Each release has device/<sample>.mp4.json and sha256.json. Requires numpy, scipy.
"""
import csv, json, hashlib, sys, math
from pathlib import Path
import numpy as np
from scipy.io import loadmat

source, old, new = map(Path, sys.argv[1:4])
partial = '--partial' in sys.argv
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def rounded(v):
    return round(float(v), 6) if np.isfinite(v) else None
def save(p, rows):
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
def metrics(diff):
    a = np.abs(diff)
    return dict(mae=rounded(a.mean()),rmse=rounded(np.sqrt(np.mean(a*a))),
                p95=rounded(np.percentile(a,95)),max=rounded(a.max()),
                over5=int(sum(a>5)),over10=int(sum(a>10)))
def load(p):
    d=read(p)
    times=np.array(d['times'])
    assert len(times)==len(d['top']['rows'])==480
    idx=np.rint(times*(15/1e6)).astype(int)
    assert np.array_equal(idx,(np.arange(480)*15+7)//8)
    assert np.max(abs(times-idx*1e6/15))<1.01
    x=np.array([v[3][0]*359 if v[3] else np.nan for v in d['top']['rows']])
    assert np.all((x[np.isfinite(x)]>=0)&(x[np.isfinite(x)]<=359))
    return d,times,idx,x

mat=source/'direct_field_measurements.mat'
raw=loadmat(mat,simplify_cells=True)
keys=list(raw['sample_names'])
assert len(set(keys))==20 and raw['delta'].shape==(900,20)
videos=read(old/'sha256.json')
rows=[]; timeline=[]; blocks=[]; checksums={}
for col in np.argsort(raw['U'],kind='stable'):
    name=str(keys[col])
    filename=name+'.mp4.json'
    if partial and not (new/'device'/filename).exists():continue
    speed=float(raw['U'][col])
    mp4=source/'MP4'/(name+'.mp4')
    assert sha(mp4)==videos[name]
    if (new/'bench').exists():
        assert videos[name]==sha(new/'bench/src/main/assets/videos'/mp4.name)
    d46,t,idx,x=load(old/'device'/filename)
    d47,t2,idx2,y=load(new/'device'/filename)
    assert np.array_equal(t,t2) and np.array_equal(idx,idx2)
    assert not d46['failed'] and not d47['failed']
    assert d46['trees']==0 and d47['sky'] and d47['top']['contour']
    checksums[name]=dict(mp4=videos[name],v46=sha(old/'device'/filename),v47=sha(new/'device'/filename))
    ref=-raw['delta'][idx,col].astype(float)
    assert np.isfinite(ref).all()
    mx=np.isfinite(x);my=np.isfinite(y);common=mx&my
    assert common.sum()>=2
    def center(a):return a-a[common].mean()
    a,b,c=map(center,(x,y,ref))
    e1=(a-c)[common];e2=(b-c)[common]
    blocks.append((speed,e1,e2))
    item=dict(sample=name,wind_m_s=rounded(speed),valid46=int(mx.sum()),valid47=int(my.sum()),
              paired=int(common.sum()),complete47=sum(all(v) for v in d47['top']['rows']),
              ref_sd=rounded(c[common].std(ddof=1)))
    for version,m,e in [('46',a,e1),('47',b,e2)]:
        item.update({k+version:v for k,v in metrics(e).items()})
        item['sd'+version]=rounded(m[common].std(ddof=1))
        item['r'+version]=rounded(np.corrcoef(m[common],c[common])[0,1])
    item['mae_gain_pct']=rounded(100*(1-np.mean(abs(e2))/np.mean(abs(e1))))
    rows.append(item)
    for j in range(len(t)):
        timeline.append(dict(sample=name,time_us=int(t[j]),source_frame=int(idx[j])+1,paired=int(common[j]),
            ref_x=rounded(c[j]),x46=rounded(a[j]),x47=rounded(b[j]),
            error46=rounded(a[j]-c[j]) if common[j] else None,error47=rounded(b[j]-c[j]) if common[j] else None))
    print(name, speed, item['paired'],item['mae46'],item['mae47'],item['rmse47'],item['complete47'])
assert partial or len(blocks)==20
results={}
for title,select in [('all',lambda s:True),('lt10',lambda s:s<10),('ge10',lambda s:s>=10),('ge14',lambda s:s>=14)]:
    group=[(a,b) for s,a,b in blocks if select(s)]
    if not group:continue
    x,y=[np.concatenate(z) for z in zip(*group)]
    results[title]=dict(videos=len(group),paired=len(x),
        improved_mae=sum(bool(abs(a).mean()>abs(b).mean()) for a,b in group),
        improved_rmse=sum(bool(np.mean(a*a)>np.mean(b*b)) for a,b in group),
        v46=metrics(x),v47=metrics(y),
        mae_gain_pct=rounded(100*(1-abs(y).mean()/abs(x).mean())),
        rmse_gain_pct=rounded(100*(1-np.linalg.norm(y)/np.linalg.norm(x))))
print(json.dumps(results,ensure_ascii=False))
if not partial:
    assert read(new/'sha256.json')==videos
    assert results['all']['v46']['mae']==read(old/'summary.json')['mae_px']
    save(new/'comparison.csv',rows)
    save(new/'paired_frames.csv',timeline)
    (new/'paired.json').write_text(json.dumps(results,indent=2))
    (new/'input_hashes.json').write_text(json.dumps(dict(mat=sha(mat),samples=checksums),indent=2))
