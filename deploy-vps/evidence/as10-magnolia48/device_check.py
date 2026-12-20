from pathlib import Path
import csv,json,sys,hashlib
import numpy as np
from scipy.io import loadmat

base,source=map(Path,sys.argv[1:3])
read=lambda p: json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
raw=loadmat(source/'direct_field_measurements.mat',simplify_cells=True)
keys=list(raw['sample_names'])
checks={}
target=Path("phone")
target.mkdir(exist_ok=True)
for path in sorted(Path('device').glob('*.mp4.json')):
    name=path.name.split('.')[0]
    k=keys.index(name)
    old=base/'device'/path.name
    a,b=read(old),read(path)
    assert a['times']==b['times'] and len(b['times'])==480
    assert a['trees']==b['trees']==1 and b['sky'] and not b['failed'] and b['top']['contour']
    t=np.array(b['times'])
    idx=np.rint(t*15/1e6).astype(int)
    assert np.array_equal(idx,(np.arange(480)*15+7)//8)
    assert max(abs(t-idx*1e6/15))<1.01
    mp4=source/'MP4'/(name+'.mp4')
    assert sha(mp4)==read(base/'sha256.json')[name]
    if Path('bench').exists():assert sha(mp4)==sha(Path('bench/src/main/assets/videos')/mp4.name)
    reference=-raw['delta'][idx,k]
    def tip(z):return np.array([s[3][0]*359 for s in z['top']['rows']])
    x,y=tip(a),tip(b)
    assert len(x)==len(y)==480
    assert np.array_equal(x,y)
    assert a['top']['rows']==b['top']['rows']
    assert len(b['top']['support'])==480
    support=b['top']['support']
    assert all(9<=len(row)<=15 for row in support)
    checks[name]={'v47':sha(old),'v48':sha(path),'mp4':sha(mp4),'same_four':True,'samples':len(y),'valid_tip':int(np.isfinite(y).sum()),'mae':round(float(abs((y-y.mean())-(reference-reference.mean())).mean()),6)}
    g=b['top']['rows'][0]
    lower=g[0][1]*639
    length=min(1.65*(lower-g[1][1]*639),.85*(lower-g[2][1]*639))
    with (target/(name+'.jsonl')).open('w',encoding='utf-8') as f:
        for i,row in enumerate(b['top']['rows']):
            f.write(json.dumps([row[:3],a['top']['rows'][i][3],row[3],support[i],b['top']['camera'][i],[lower,length,0,0,0]],separators=(',',':'))+'\n')
print('same main points and times',len(checks))
if len(checks)==20:
    Path('phone_check.json').write_text(json.dumps(checks,indent=2))
    print('all clips verified')
