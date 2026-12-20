import sys,subprocess,csv,json,hashlib,io
import numpy as np
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
src,previous=map(Path,sys.argv[1:3])
ffmpeg=sys.argv[3]
Path('raw').mkdir(exist_ok=True)
def run(item):
 name,sha=item
 file=src/'MP4'/(name+'.mp4')
 assert hashlib.sha256(file.read_bytes()).hexdigest()==sha
 data=json.loads((previous/'device'/(name+'.mp4.json')).read_bytes())
 ids=np.rint(np.array(data['times'])*15e-6).astype(int)
 assert np.array_equal(ids,(np.arange(480)*15+7)//8)
 p=subprocess.Popen([ffmpeg,'-loglevel','error','-threads','2','-i',str(file),'-pix_fmt','yuv420p','-f','rawvideo','-'],stdout=subprocess.PIPE)
 n=360*640
 count=0
 with open('raw/'+name+'.bin','wb') as f:
  for i in range(900):
   buf=p.stdout.read(n*3//2)
   assert len(buf)==n*3//2
   if i not in ids:continue
   raw=np.frombuffer(buf,np.uint8).astype(np.int32)
   y=298*(raw[:n].reshape(640,360)-16)+128
   u,v=(raw[n:].reshape(2,320,180)-128).repeat(2,1).repeat(2,2)
   im=np.clip(np.stack((y+409*v,y-100*u-208*v,y+516*u),axis=2)>>8,0,255).astype('uint8')
   if not count:f.write(im.tobytes())
   def gray(pixels):
    r,g,b=pixels.astype('uint16').transpose(2,0,1)
    return ((77*r+150*g+29*b)>>8).astype('uint8').tobytes()
   jpg=io.BytesIO()
   Image.fromarray(im).save(jpg,format='JPEG',quality=90,subsampling=2)
   f.write(gray(np.asarray(Image.open(jpg))))
   f.write(gray(im))
   count+=1
  assert p.stdout.read()==b'' and p.wait()==0 and count==480
 print(name,count,flush=True)
with ThreadPoolExecutor(3) as pool:list(pool.map(run,json.loads((previous/'sha256.json').read_text()).items()))
