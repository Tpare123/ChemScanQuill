"""Resolve ink before molecular inference. Preserve unknown substituents graphically."""
import cv2
import numpy as np
import math

def colored_disks(im):
    h,s,v=cv2.cvtColor(im,cv2.COLOR_BGR2HSV).transpose(2,0,1)
    solid=((s>80)&(v>95)).astype('uint8')
    if solid.sum()<100:return []
    dist=cv2.distanceTransform(solid,cv2.DIST_L2,5)
    peaks=(dist>=6)&(dist>=cv2.dilate(dist,np.ones((7,7),'uint8')))
    yy,xx=np.nonzero(peaks)
    if len(xx)>800:return []
    res=[]
    for j in np.argsort(-dist[yy,xx]):
        x,y=int(xx[j]),int(yy[j])
        r=float(dist[y,x])
        if any((x-u)**2+(y-b)**2<(1.4*rad)**2 for u,b,rad,_ in res):continue
        if r>min(85,.16*max(im.shape[:2])):continue
        t=np.arange(48)*math.pi/24
        def sample(f):
            X=np.rint(x+r*f*np.cos(t)).astype(int)
            Y=np.rint(y+r*f*np.sin(t)).astype(int)
            return solid[Y.clip(0,len(s)-1),X.clip(0,s.shape[1]-1)]
        if sample(.84).mean()<.91 or sample(1.28).mean()>.25:continue
        # Reject printed letters, coloured hexagons and highlighted text.
        if sample(1.12).mean()>.46:continue
        radius=round(r)
        if min(x,y,s.shape[1]-x-1,s.shape[0]-y-1)<radius*.75:continue
        rgb=np.median(im[y-radius//2:y+radius//2+1,x-radius//2:x+radius//2+1],axis=(0,1))[::-1].astype(int).tolist()
        res.append((x,y,radius,rgb))
    # A single pictogram such as a lamp is not evidence for a family of
    # generic substituents. Require a second marker of comparable colour.
    return [(x,y,r,c) for x,y,r,c in res if any((x!=u or y!=b) and
            abs(r-rad)<=.42*r and np.linalg.norm(np.subtract(c,rgb))<65
            for u,b,rad,rgb in res)]

def arc(a,b,c):
    p,q,z=map(lambda v:np.asarray(v,float),(a,b,c))
    mat=2*np.stack([p-z,q-z])
    if abs(np.linalg.det(mat))<3:return
    center=np.linalg.solve(mat,[p@p-z@z,q@q-z@z])
    u=p-center;v=q-center
    sweep=math.degrees(math.atan2(u[0]*v[1]-u[1]*v[0],u@v))
    if not 12<abs(sweep)<175:return
    return dict(tail=p.tolist(),head=q.tolist(),center=center.tolist(),sweep=sweep,style='Full')

def crossed(m):
    # At a tangency the two paths share pixels. Follow the two envelopes
    # through the shared span and check both end flares independently.
    h,w=m.shape
    if w<48 or h<18 or w<1.18*h or m.mean()>.19:return
    if not m.any(0).all():return
    top=m.argmax(0);low=h-1-m[::-1].argmax(0)
    gap=low-top
    separated=np.flatnonzero(gap>.28*h)
    if len(separated)<w*.18:return
    first=int(separated[0]);last=int(separated[-1])
    if first>.33*w or last<.67*w:return
    core=np.argmin(gap[round(.28*w):round(.72*w)])+round(.28*w)
    if gap[core]>.22*h:return
    ans=[]
    for line,sign in ((top,1),(low,-1)):
        ok=(np.arange(w)>=first)&(np.arange(w)<=last)
        ok|=sign*(line-line[core])<0
        cols=np.flatnonzero(ok)
        start=int(cols.min());end=int(cols.max())
        if len(cols)<.59*w:return
        for frac in (.14,.075):
            if len(cols)<3:return
            coef=np.polyfit(cols,line[cols],2)
            fit=np.polyval(coef,np.arange(w))
            cols=cols[abs(line[cols]-fit[cols])<max(2,h*frac)]
        if len(cols)<.49*w or coef[0]*sign>=0:return
        if abs(coef[0])*w*w<.28*h:return
        pred=fit+sign*.86
        delta=np.arange(h)[:,None]-pred
        owned=m&(abs(delta)<.16*h)&(sign*delta>-h*.12)
        widths=owned.sum(0)
        pick=np.arange(start,end+1)
        if np.mean(widths[pick]>0)<.86:return
        span=max(6,int(len(pick)*.2))
        left,right=widths[pick[:span]],widths[pick[-span:]]
        if max(left.max(),right.max())<max(5,np.median(widths[pick])+2.5):return
        if min(left.max(),right.max())>.84*max(left.max(),right.max()):return
        if left.max()>right.max():start,end=end,start
        mid=(start+end)//2
        obj=arc([start,pred[start]],[end,pred[end]],[mid,pred[mid]])
        if not obj:return
        ans.append(obj)
    return ans

def split_crossings(ink):
    _,l,st,_=cv2.connectedComponentsWithStats(ink)
    found=[]
    for k,(x,y,w,h,n) in enumerate(st[1:].tolist(),1):
        if w<32 or h<18 or w>8*h or n>.19*w*h:continue
        m=l[y:y+h,x:x+w]==k
        pair=crossed(m)
        if not pair:
            branch=junction(m)
            if not branch:continue
            pair,extra=branch
            if extra is not None:found.append(('linework',(x,y,w,h),{'pixels':extra}))
        for a in pair:
            for key in ('head','tail','center'):a[key]=(np.array(a[key])+[x,y]).tolist()
            found.append(('arc',(x,y,w,h),a))
        ink[y:y+h,x:x+w][m]=0
    return found

def tags(im,ink):
    # Isolate black lettering inside a flat coloured badge before tracing
    # the incoming and outgoing electron paths.
    h,s,v=cv2.cvtColor(im,cv2.COLOR_BGR2HSV).transpose(2,0,1)
    n,l,st,_=cv2.connectedComponentsWithStats(((s>66)&(v>116)).astype('uint8'))
    result=[]
    for k,(x,y,w,b,area) in enumerate(st[1:].tolist(),1):
        if area<175 or not 1.0<=w/b<4 or area<.58*w*b or w<24:continue
        part=im[y:y+b,x:x+w]
        raw=part.max(2)
        text=(raw<146).astype('uint8')
        text[:round(.19*b)]=0;text[round(.81*b):]=0
        text[:,:round(.065*w)]=0;text[:,round(.935*w):]=0
        if text.sum()<20:continue
        a,c,d,e=cv2.boundingRect(text)
        if e>.58*b or e<.12*b or d<.38*w:continue
        strokes=cv2.connectedComponentsWithStats(text)[2][1:]
        if len(strokes)<2 or max(strokes[:,2])>.77*d:continue
        rgb=np.median(part[l[y:y+b,x:x+w]==k],axis=0)[::-1].astype(int).tolist()
        ink[y:y+b,x:x+w]=0
        patch=text[c:c+e,a:a+d]
        grey=raw[c:c+e,a:a+d].copy()
        grey[grey>190]=255
        result.append(((x,y,w,b),rgb,(x+a,y+c,d,e),patch.astype(bool),grey))
    return result

def circle_fit(p):
    # Iteratively refine a consensus circle. The largest smooth stroke can
    # share a short tangent with a second, much smaller arc.
    n=len(p)
    rng=np.random.default_rng(7)
    a,b,c=p[rng.integers(n,size=(3,108,3))[:,:,0]]
    u=b-a;v=c-a
    cross=2*(u[:,0]*v[:,1]-u[:,1]*v[:,0])
    ok=abs(cross)>.045*np.ptp(p,axis=0).max()**2
    if not ok.any():return
    uu=(u*u).sum(1);vv=(v*v).sum(1)
    centers=a[ok]+np.c_[uu*v[:,1]-vv*u[:,1],vv*u[:,0]-uu*v[:,0]][ok]/cross[ok,None]
    radii=np.linalg.norm(a[ok]-centers,axis=1)
    probe=p[::max(1,n//300)]
    diff=np.linalg.norm(probe[:,None]-centers,axis=2)-radii
    j=(abs(diff)<1.8).sum(0).argmax()
    center,r=centers[j],radii[j]
    for tol in (3,2.4,2):
        delta=np.linalg.norm(p-center,axis=1)-r
        pts=p[abs(delta)<tol]
        if len(pts)<.48*n:return
        A=np.c_[2*pts,np.ones(len(pts))]
        cx,cy,k=np.linalg.lstsq(A,(pts**2).sum(1),rcond=None)[0]
        center=np.array([cx,cy]);r=np.sqrt(max(0,k+cx*cx+cy*cy))
    if not .38*np.ptp(p,axis=0).max()<r<3.5*np.ptp(p,axis=0).max():return
    return center,r

def detect_arc(p,minor=False):
    if len(p)<38:return
    fit=circle_fit(p)
    if fit is None:return
    center,r=fit
    diff=p-center
    err=np.linalg.norm(diff,axis=1)-r
    theta=np.arctan2(diff[:,1],diff[:,0])
    t=np.sort(theta[abs(err)<2.0])
    start=t[(np.diff(t,append=t[0]+2*np.pi).argmax()+1)%len(t)]
    along=(theta-start)%(2*np.pi)
    length=along[abs(err)<2].max()
    if not .38<length<2.95 or length*r<24:return
    if not np.histogram(along[abs(err)<2],bins=24,range=(0,length))[0].all():return
    dist=along*r
    span=length*r
    near=abs(err)<min(11,max(5,span*.13))
    def flare(d):
        g=err[near&(d>=0)&(d<min(span*.32,25))]
        if len(g)<10:return False
        return min(g.max(),-g.min())>=1.62 and (abs(g)>1.7).sum()>=4
    first,last=flare(dist),flare(span-dist)
    if first==last:return
    def point(t):return (center+r*np.array([np.cos(t),np.sin(t)])).tolist()
    a,b=point(start),point(start+length)
    obj=dict(head=a if first else b,tail=b if first else a,style='Full',center=center.tolist(),sweep=float(np.degrees(-length if first else length)))
    keep=(abs(err)<2.25)|((abs(err)<9)&((dist if first else span-dist)<min(25,.26*span))&(dist<=span+1))
    if keep.sum() < (.86 if minor else .58)*len(p):return
    return obj,keep
def junction(m):
    h,w=m.shape
    if max(w,h)<70 or min(w,h)<30 or m.mean()>.105 or m.sum()>8000:return
    p=np.column_stack(np.nonzero(m))[:,::-1].astype(float)
    got=detect_arc(p)
    if not got:return
    a,k=got
    rem=m.copy()
    rem[p[k,1].astype(int),p[k,0].astype(int)]=0
    labels,l,st,_=cv2.connectedComponentsWithStats(rem.astype('uint8'))
    if labels<2:return
    j=np.argmax(st[1:,4])+1
    if st[j,4]<40:return
    branch=np.column_stack(np.nonzero(l==j))[:,::-1].astype(float)
    b=detect_arc(branch,True)
    if b is not None:
        rem[l==j]=0
        return [a,b[0]],None if rem.sum()<.03*m.sum() else rem
    if max(w,h)>105 and k.sum()>.63*len(p) and .67<st[j,4]/rem.sum():return [a],rem
