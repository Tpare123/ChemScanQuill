"""CPU adapter for EdisonScientific/OCSRGlyph (Apache 2.0).
Uses existing timm 0.4 Swin stage layout, no final pooled/classification layer.
"""
from pathlib import Path
import json, re
import numpy as np
import torch
from torch import nn
from PIL import Image
import timm

class Glyph(nn.Module):
    def __init__(self, root):
        super().__init__()
        state=torch.load(root/'model.pth',map_location='cpu',weights_only=True,mmap=True)['model']
        self.tokens={i:t for t,i in json.loads((root/'vocab_chars.json').read_text(encoding='utf8')).items()}
        self.backbone=timm.create_model('swin_base_patch4_window12_384',pretrained=False,num_classes=0)
        self.backbone.norm=nn.Identity()
        self.proj=nn.Linear(1024,256)
        self.tok_embed=nn.Embedding(101,256,padding_idx=0)
        self.pos_embed=nn.Embedding(state['decoder.pos_embed.weight'].size(0),256)
        self.decoder=nn.TransformerDecoder(nn.TransformerDecoderLayer(256,8,1024,batch_first=True,norm_first=True),6)
        self.head=nn.Linear(256,101)
        mapped={}
        for key,v in state.items():
            k=key.split('.',1)[1]
            k=re.sub(r'layers_(\d+).downsample',lambda m:'layers.'+str(int(m[1])-1)+'.downsample',k)
            mapped[k.replace('layers_','layers.')]=v
        missing,extra=self.load_state_dict(mapped,strict=False)
        if extra or any(not k.endswith(('relative_position_index','attn_mask')) for k in missing):
            raise ValueError((missing[:8],extra[:8]))
        self.eval()

    @torch.inference_mode()
    def predict(self,img,limit=320):
        image=Image.fromarray(img).convert('RGB').resize((384,384),Image.Resampling.BILINEAR)
        x=torch.from_numpy(np.asarray(image,np.float32)/127.5-1).permute(2,0,1).unsqueeze(0).contiguous()
        mem=self.proj(self.backbone.layers(self.backbone.patch_embed(x)))
        limit=min(limit,self.pos_embed.num_embeddings)
        tokens=torch.ones((1,limit),dtype=torch.long)
        pos=self.pos_embed(torch.arange(limit))
        mask=torch.ones(limit,limit,dtype=torch.bool).triu(1)
        scores=[]
        for n in range(1,limit):
            y=self.tok_embed(tokens[:,:n])+pos[:n]
            logits=self.head(self.decoder(y,mem,tgt_mask=mask[:n,:n],tgt_is_causal=True)[:,-1])
            prob,idx=logits.softmax(-1).max(-1)
            scores.append(float(prob.item()))
            if idx.item()==2:
                return ''.join(self.tokens[t] for t in tokens[0,1:n].tolist()),scores
            tokens[0,n]=idx.item()
        return '',scores

