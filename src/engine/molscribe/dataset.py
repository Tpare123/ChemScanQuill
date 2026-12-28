import cv2, numpy as np, torch
def get_transforms(n):
    def transform(image,**kw):
        gray=cv2.cvtColor(cv2.resize(image,(n,n)),cv2.COLOR_RGB2GRAY)
        a=(gray[:,:,None]/255.-[.485,.456,.406])/[.229,.224,.225]
        return {'image':torch.from_numpy(a.astype('float32')).permute(2,0,1)}
    return transform
