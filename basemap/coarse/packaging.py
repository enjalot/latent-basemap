"""A standalone request package: weights, a coordinate frame, optional router."""
import io,sys,json,time,resource
from pathlib import Path
import numpy as np
import torch
from .models import CoarseStudent

class CoarseMap:
    def __init__(self,path,device='cpu',routing='hard'):
        p=torch.load(path,map_location='cpu',weights_only=False)
        self.config=p['config'];self.frame=p['frame'];self.routing=routing;self.device=device
        self.model=CoarseStudent(self.config['width'],self.config['dimension'],self.config['mode'],device=device)
        self.model.load_state_dict(p['model']);self.model.eval();self.batch=p.get('inference_batch',256)
    @torch.no_grad()
    def place(self,x):
        x=np.asarray(x,np.float32)
        if x.ndim!=2 or x.shape[1]!=768 or not np.isfinite(x).all():raise ValueError('Finite canonical768 vectors required')
        result=np.empty((len(x),self.config['dimension']),np.float32)
        for start in range(0,len(x),self.batch):
            m=min(self.batch,len(x)-start);buf=torch.zeros((self.batch,768),device=self.device)
            buf[:m]=torch.as_tensor(np.array(x[start:start+m],copy=True),device=self.device)
            z=self.model(buf,routing=self.routing)[:m].cpu().numpy()
            result[start:start+m]=(z.astype(np.float64)*self.frame['scale']+self.frame['mean']).astype(np.float32)
        return result

def isolated_main():
    path=str(Path(sys.argv[1]).resolve());device=sys.argv[2];routing=sys.argv[3];opened=[]
    if device=='cuda':
        from basemap.run_controller import require_active_lease
        require_active_lease()
    def audit(event,args):
        if event=='open' and isinstance(args[0],str) and args[0].startswith(('/data/','/data2/')):
            opened.append(args[0])
            if str(Path(args[0]).resolve())!=path:raise RuntimeError('Unexpected request data dependency: '+args[0])
    sys.addaudithook(audit);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    x=np.load(io.BytesIO(sys.stdin.buffer.read()))['x'];tick=time.monotonic();m=CoarseMap(path,device,routing);y=m.place(x)
    if device=='cuda':torch.cuda.synchronize()
    print(json.dumps(dict(coordinates=y.tolist(),load_and_first_request_seconds=time.monotonic()-tick,opened_data_files=sorted(set(opened)),rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))
if __name__=='__main__':isolated_main()
