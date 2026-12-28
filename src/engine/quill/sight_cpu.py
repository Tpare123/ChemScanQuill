from pathlib import Path
import torch, cv2, numpy as np
root=Path(__file__).parent
from .sight.model import MolsightModel
from .sight.tokenizer import CharTokenizer
from types import SimpleNamespace

d={k.removeprefix('module.'):v for k,v in torch.load(root/'sight.pth',weights_only=True,map_location='cpu',mmap=True)['model'].items()}
args=SimpleNamespace(encoder='efficientvit',resume=True,embed_dim=512,dec_n_layer=6,dec_n_head=8,use_qknorm=True,use_swiglu=True,use_rmsnorm=True,lora=True,input_size=512,formats=['char'],max_len=320,use_checkpoint=False)
model=MolsightModel(args,CharTokenizer(str(root/'sight/vocab_chars.json')))
model.load_state_dict(d)
model.eval()
del d
@torch.inference_mode()
def predict(img):
 h,w=img.shape[:2];f=512/max(h,w)
 x=cv2.resize(img,(round(w*f),round(h*f)))
 y=(512-x.shape[0])//2;z=(512-x.shape[1])//2
 pad=np.full((512,512,3),255,np.uint8)
 pad[y:y+x.shape[0],z:z+x.shape[1]]=x
 a=cv2.cvtColor(pad,cv2.COLOR_RGB2GRAY)[:,:,None]/255.
 tensor=torch.from_numpy(((a-[.485,.456,.406])/[.229,.224,.225]).astype('float32')).permute(2,0,1).unsqueeze(0).contiguous()
 cache,hooks=model.install_kv_cache_hooks()
 try:
  pred,inter=model.generate(image=tensor,kv_cache=cache)
  return pred['smiles'][0],inter['logits'][0].softmax(-1).amax(-1).tolist()
 finally:
  for hook in hooks:hook.remove()
