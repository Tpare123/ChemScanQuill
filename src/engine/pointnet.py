"""CPU inference adapter for MolGrapher (MIT). See grapher/LICENSE.txt."""
import torch
import torch.nn.functional as F
import cv2
import numpy as np
from pathlib import Path
from functools import lru_cache
BASE=Path(__file__).resolve().parent/'grapher'

@lru_cache(maxsize=2)
def weights(name):
    return torch.load(BASE/(name+'.pt'),map_location='cpu',weights_only=True,mmap=True)

def conv(w,x,key,stride=1,d=1):
    k=w[key+'.weight']
    return F.conv2d(x,k,w.get(key+'.bias'),stride,(k.shape[-1]//2)*d,d)
def norm(w,x,key):
    return F.batch_norm(x,*[w[key+'.'+s] for s in ('running_mean','running_var','weight','bias')])
def features(w,x,base,bottle):
    y=F.relu(norm(w,conv(w,x,base+'conv1',2),base+'bn1'))
    y=F.max_pool2d(y,3,2,1)
    for i,count in enumerate((3,4,6,3) if bottle else (2,2,2,2)):
        for j in range(count):
            key=base+f'layer{i+1}.{j}.'
            stride=2 if bottle and i in (1,2) and not j else 1
            d=1 if j else ((1,1,1,2)[i] if bottle else 2**i) if j==0 else 1
            residual=y
            if key+'downsample.0.weight' in w:
                residual=norm(w,conv(w,y,key+'downsample.0',stride),key+'downsample.1')
            for k in range(1,4 if bottle else 3):
                y=conv(w,y,key+f'conv{k}',stride if k==(2 if bottle else 1) else 1,d if not bottle or k==2 else 1)
                y=norm(w,y,key+f'bn{k}')
                if k<(3 if bottle else 2):y=F.relu(y)
            y=F.relu(y+residual)
    return y

def prepare(im,size):
    h,w=im.shape[:2]
    factor=.87*size/max(w,h)
    a,b=round(factor*w),round(factor*h)
    x=(size-a)//2;y=(size-b)//2
    g=im.min(2) if im.ndim==3 else im
    tile=np.zeros((size,size),np.float32)
    tile[y:y+b,x:x+a]=1-cv2.resize(g,(a,b),interpolation=cv2.INTER_CUBIC).astype('float32')/255.
    return torch.from_numpy(tile)[None,None].expand(1,3,-1,-1),np.array([x,y]),factor

@torch.inference_mode()
def peaks(im,size=384):
    w=weights('kd')
    x,offset,scale=prepare(im,size)
    y=features(w,x,'feature_extractor.',False)
    y=F.relu(norm(w,conv(w,y,'conv1'),'bn1'))
    heat=norm(w,conv(w,y,'conv2'),'bn2')[0,0].numpy()
    yy,xx=np.nonzero((heat>.1)&(heat==cv2.dilate(heat,np.ones((5,5),np.uint8))))
    return (np.c_[xx,yy]*4+2-offset)/scale,heat[yy,xx]
