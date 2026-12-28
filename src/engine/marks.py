"""Geometric checks on isolated shafts and marks. All coordinates are image pixels."""
import numpy as np
import cv2
import math

def axial(mask,unit):
    h,w=mask.shape
    vertical=h>w
    if vertical:mask=mask.T
    h,w=mask.shape
    if w<max(21,1.45*unit) or w<3.15*h or h<3:return
    s=mask[:,int(w*.39):int(w*.61)]
    core=np.where(s.mean(axis=1)>.8)[0]
    if not len(core) or core.size>.62*h or not mask.any(0).all():return
    if max(np.diff(core),default=1)>1 or np.any(mask.sum(0)[int(w*.41):int(w*.59)]>len(core)+1):return
    center=core.mean()
    def end(a,side):
        width=a.sum(0)
        wide=np.where(width>=max(len(core)+2,len(core)*1.65))[0]
        if len(wide)<2:return
        start,stop=wide.min(),wide.max()
        if start>.34*w or stop>.41*w or stop-start<1:return
        if width[start:stop+1].mean()<len(core)+1.5:return
        if width[stop-1:stop+1].mean()<width[start:start+2].mean()*.9:return
        y,x=np.nonzero(a[:,:stop+1])
        down,up=y.max()-core[-1],core[0]-y.min()
        if min(up,down)>=1 and max(up,down)<=min(up,down)*2.55:return 'Full'
        if max(up,down)<2:return
        return 'HalfLeft' if ((up>down)==(side>0))!=vertical else 'HalfRight'
    lo,hi=end(mask[:,:round(.42*w)],-1),end(mask[:,::-1][:,:round(.42*w)],1)
    if not lo and not hi:return
    if lo and hi and not lo==hi=='Full':return
    a,b=np.array([0.,center]),np.array([w-1.,center])
    if vertical:a,b=a[::-1],b[::-1]
    if not hi:a,b=b,a
    return dict(tail=a,head=b,style=hi or lo,both=bool(hi and lo))

def shaft(mask,unit):
    h,w=mask.shape
    direct=dogleg(mask,unit) or axial(mask,unit)
    if direct:return direct
    compact=compact_arc(mask,unit)
    if compact:return compact
    if max(h,w)<max(17,1.13*unit) or min(h,w)<3:return
    y,x=np.nonzero(mask)
    if not 18<=len(x)<=35000:return
    p=np.stack([x,y],axis=1)
    center=p.mean(0)
    u=np.linalg.eigh(np.cov(p.T))[1][:,-1]
    v=np.array([-u[1],u[0]])
    dist=(p-center)@u; t0=dist.min();length=np.ptp(dist)
    if length<16:return
    t=(dist-t0)/length
    b=(p-center)@v
    if np.ptp(b)>length*.56:return
    mid=(t>=.30)&(t<=.70)
    if mid.sum()<7:return
    coef=np.polyfit(t[mid],b[mid],2)
    # Trim end flares iteratively and re-estimate the axis from the shaft.
    for trim in (.155,.13):
        err=b-np.polyval(coef,t)
        good=(t>=trim)&(t<=1-trim)&(abs(err)<max(2.,.052*length))
        if good.sum()>=12:coef=np.polyfit(t[good],b[good],2)
    if abs(coef[0])<max(3.,length*.052):
        coef=np.r_[0.,np.polyfit(t[mid],b[mid],1)]
    err=b-np.polyval(coef,t)
    thick=np.percentile(abs(err[mid]),92)+.38
    if thick>max(1.55,.046*length) or abs(err[mid]).max()>max(2.,thick*1.97):return
    if min(np.histogram(t,range=(0,1),bins=min(23,int(length/2)))[0])<1:return
    if abs(coef[0])>length*1.85:return
    # Curvature attenuates the transverse width on a tilted section.
    err/=np.hypot(1,(2*coef[0]*t+coef[1])/length)
    def tip(z):
        sel=z<.245
        if sel.sum()<4:return
        a=err[sel];along=z[sel]
        high,low=max(a),-min(a)
        peak=max(high,low)
        if peak<max(1.56,1.56*thick) or peak>.235*length:return
        if (abs(a)>max(1.3*thick,1.1)).sum()<2:return
        if np.ptp(a)<max(2.4,thick*2.22):return
        if abs(coef[0])>length*.2 and peak<3*thick and min(high,low)<1.55*thick:
            return 'HalfLeft' if low>high else 'HalfRight'
        if min(high,low)>.42*peak and min(high,low)>max(1.18*thick,1.14):return 'Full'
        if peak<max(2.,thick*1.92):return
        return 'HalfLeft' if low>high else 'HalfRight'
    lo,hi=tip(t),tip(1-t)
    if not (lo or hi):return
    if lo and hi and not lo==hi=='Full':return
    if lo and hi and length<4*unit and length<26:return
    def point(f):return center+(t0+length*f)*u+np.polyval(coef,f)*v
    start,end=point(0),point(1)
    # An extrapolated fit far outside the ink is usually a bent bond.
    if any(q[0]<-2 or q[0]>w+1 or q[1]<-2 or q[1]>h+1 for q in (start,end)):return
    if length<1.6*unit and min(w,h)<.4*length:return
    style=hi or lo
    if not hi:
        start,end=end,start
        if style!='Full':style='HalfLeft' if style=='HalfRight' else 'HalfRight'
    sag=abs(coef[0])/4
    if sag<max(1.7,.03*length):
        return dict(tail=start,head=end,style=style,both=bool(hi and lo))
    if lo and hi:return
    a=point(.5)
    ctr=np.linalg.solve(2*np.stack([start-a,end-a]),[start@start-a@a,end@end-a@a])
    d=start-ctr;e=end-ctr
    angle=math.degrees(math.atan2(d[1]*e[0]-d[0]*e[1],d@e))
    return dict(tail=start,head=end,style=style,center=ctr,sweep=angle)

from functools import lru_cache
import re

@lru_cache(maxsize=1)
def _digits():
    from pathlib import Path
    from PIL import Image,ImageDraw,ImageFont
    import os
    bank=[]
    for name in ('arial.ttf','arialbd.ttf','times.ttf','calibri.ttf'):
        try:font=ImageFont.truetype(str(Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/name),52)
        except OSError:continue
        for c in '0123456789RCHOPlNSB':
            im=Image.new('L',(90,90))
            ImageDraw.Draw(im).text((3,0),c,font=font,fill=255)
            g=np.asarray(im)
            x,y,w,h=cv2.boundingRect(g)
            bank.append((c,w/h,cv2.resize(g[y:y+h,x:x+w],(16,22),interpolation=cv2.INTER_AREA)/255))
    return bank

def digit(mask,alphabet="0123456789",limit=.27):
    h,w=mask.shape
    if h<6 or not .1<=w/h<=1.16:return ''
    scores={}
    a=cv2.resize(mask.astype('float32'),(16,22))
    for c,r,s in _digits():
        if c not in alphabet:continue
        scores[c]=min(scores.get(c,1),float(np.mean(abs(a-s)))+.21*abs(w/h-r))
    rank=sorted(scores,key=scores.get)
    if len(rank)>1 and scores[rank[0]]<limit and scores[rank[1]]-scores[rank[0]]>.012:return rank[0]
    return ''

def typeset(value,mask):
    """Use printed baseline offsets as evidence; leave inline numbers alone."""
    if not value:return []
    value=value.replace('％','%')
    value=re.sub(r'(?<=\d) +%','%',value)
    value=re.sub(r'(?<![A-Za-z])H2[0o](?![a-z0-9])','H2O',value)
    value=re.sub(r'(?<=\d)\s*0C\b',' °C',value)
    value=re.sub(r'(?<![A-Za-z])CH2C[1I]2(?!\d)','CH2Cl2',value)
    runs=[(c,0) for c in value]
    h,w=mask.shape
    if len(value)>128 or len(value)<2 or h<8:return runs
    n,lab,st,_=cv2.connectedComponentsWithStats(mask.astype('uint8'))
    boxes=sorted((int(x),int(y),int(a),int(b)) for x,y,a,b,area in st[1:] if b>=.39*h and area>=4)
    if not boxes:return runs
    H=max(b for _,_,_,b in boxes)
    if H<7:return runs
    baseline=float(np.median([y+b for x,y,a,b in boxes if b>=.82*H]))
    indexes=[i for i,c in enumerate(value) if not c.isspace()]
    for j,(x,y,a,b) in enumerate(boxes):
        if not .42*H<=b<=.87*H:continue
        if y+b>=baseline+max(1,.125*H) and y>=.25*H:face=32
        elif y+b<=baseline-.19*H and y<=.16*H:face=64
        else:continue
        predicted=digit(mask[y:y+b,x:x+a])
        ii=indexes[j] if len(indexes)==len(boxes) else None
        if ii is None:
            choices=[i for i,c in enumerate(value) if c.isascii() and c.isdigit() and c==predicted and runs[i][1]==0]
            if not choices:continue
            ii=min(choices,key=lambda i:abs((i+.5)/len(value)-(x+a/2)/w))
            if abs((ii+.5)/len(value)-(x+a/2)/w)>.135:continue
        c=value[ii]
        if face==64:
            prefix=value[:ii].rstrip('0123456789')
            if not prefix or not (prefix[-1].isalpha() or prefix[-1] in ')]'):continue
        # A small digit followed by a comma can merge into an OCR 'm'.
        if c=='m' and predicted and face==32 and ii and value[ii-1].isalpha() and len(boxes)==len(indexes):
            if any(x+a<=xx<x+a+.38*H and yy>.53*H and hh<.4*H for xx,yy,ww,hh,area in st[1:]):
                runs[ii]=(predicted,32)
                runs.insert(ii+1,(',',0))
                return runs
        if c in '0123456789' and (predicted==c or (not predicted and len(boxes)==len(indexes))):
            runs[ii]=(c,face)
        elif predicted and c in 'ZIlz' and len(indexes)==len(boxes) and ii and value[ii-1] in 'RHOCPNTS])':
            runs[ii]=(predicted,face)
    return runs

def unicode_text(runs):
    digits={32:'₀₁₂₃₄₅₆₇₈₉',64:'⁰¹²³⁴⁵⁶⁷⁸⁹'}
    return ''.join(digits[face][int(c)] if face and c in '0123456789' else c for c,face in runs)


def dogleg(mask,unit):
    # Three orthogonal segments. Check both rails and require a single flared tip.
    h,w=mask.shape
    if min(h,w)<4*unit or w<1.3*h or mask.mean()>.065:return
    rows=np.flatnonzero(mask.sum(1)>.88*w)
    if not len(rows) or np.ptp(rows)>.3*unit:return
    y=rows.mean()
    rails=[]
    for part in [mask[:,:w//2],mask[:,w//2:]]:
        col=part.sum(0)
        x=np.flatnonzero(col>=.85*col.max()).mean()+len(rails)*(w//2)
        ends=np.nonzero(part)[0]
        if ends.size==0:return
        t=int(max((ends.min(),ends.max()),key=lambda p:abs(p-y)))
        if abs(t-y)<1.3*unit or col.max()<.86*abs(t-y):return
        near=mask[max(0,int(t-unit)):int(t+unit)+1]
        yy,xx=np.nonzero(near)
        dx=xx[abs(xx-x)<unit]-x
        if not len(dx):return
        rails.append((x,t,min(max(dx),-min(dx))>.19*unit))
    if rails[0][2]==rails[1][2]:return
    if rails[0][2]:rails.reverse()
    (x,a,_),(z,b,_)=rails
    return dict(tail=np.array([x,a]),head=np.array([z,b]),via=np.array([z,y]),bend=np.array([x,y]),style='Full')


def short_label(mask,value):
    # Restrict template rescue to short, well-separated glyphs with both
    # chemical syntax and baseline evidence, or an unambiguous percent sign.
    h,w=mask.shape
    if h<10 or w>6*h or len(value)>12:return value
    n,_,st,_=cv2.connectedComponentsWithStats(mask.astype('uint8'))
    if not 3<=n<=11:return value
    boxes=sorted((int(x),int(y),int(a),int(b)) for x,y,a,b,area in st[1:] if area>3)
    if len(boxes)<2:return value
    def char(box,letters):
        x,y,a,b=box
        return digit(mask[y:y+b,x:x+a],letters,.198)
    if 4<=len(boxes)<=6:
        (x,y,a,b),(u,v,c,d),(i,j,k,l)=boxes[-3:]
        if x<u<x+a and u<i<u+c and b<.64*h and l<.64*h and d>.89*h and y<.16*h and j>.32*h:
            numbers=[char(z,'0123456789') for z in boxes[:-3] if z[3]>.75*h]
            if len(numbers)==len(boxes)-3 and all(numbers) and int(''.join(numbers))<=100:
                return ''.join(numbers)+'%'
    if not any(.4*h<=b<=.74*h and (y+b<.68*h or y>.29*h) for x,y,a,b in boxes):return value
    if any(ax+aw>bx+1 for (ax,_,aw,_),(bx,_,_,_) in zip(boxes,boxes[1:])):return value
    chars=[char(z,'0123456789RCHOPlNSB') for z in boxes]
    if all(chars):
        guess=''.join(chars)
        if re.fullmatch(r'R[0-9]{1,2}|(?:(?:Cl|[CHOPNSB])\d*){1,5}',guess):return guess
    return value


def separate(mask,unit):
    """Long arrows may touch a small label or cross another curve."""
    h,w=mask.shape
    thick=thick_tip(mask,unit)
    if thick:return thick
    if w<5*unit or h<.8*unit or h>w or mask.mean()>.115:return []
    y,x=np.nonzero(mask)
    if len(x)<w or not mask.any(0).all():return []
    lo=mask.argmax(0);hi=h-1-mask[::-1].argmax(0)
    mid=(hi+lo)/2
    f=np.linspace(0,1,w)
    def curve(line,sel):
        for tol in (.55,.32,.18):
            if sel.sum()<.34*w:return
            coef=np.polyfit(f[sel],line[sel],2)
            fit=np.polyval(coef,f)
            sel=sel&(np.abs(line-fit)<max(1.75,tol*unit))
        if sel.sum()<.32*w or np.std((fit-line)[sel])>1.2:return
        return fit
    def test(fit,first=0,last=None):
        if fit is None:return
        split_case=last is not None
        if last is None:last=w
        margin=max(1.6,min(.15*unit,3.1))
        d=abs(y-fit[x])
        keep=(d<margin)|((d<.51*unit)&((x<first+.13*(w-first))|(x>last-.13*(last-first))))
        keep&=(x>=first)&(x<last)
        m=np.zeros_like(mask)
        m[y[keep],x[keep]]=True
        if split_case:
            # Estimate the circle from shaft coordinates. Test end widening
            # independently on each side so touching shafts aren't tips.
            widths=m.sum(0)
            cols=np.arange(first,last)
            if np.mean(widths[cols]>0)<.92:return
            span=max(5,int(.14*len(cols)))
            avg=np.median(widths[cols])
            left=widths[cols[:span]];right=widths[cols[-span:]]
            if max(left)>max(right):first,last=last-1,first-1;right,left=left,right
            if max(right)<avg+3 or max(left)>avg+1.5:return
            e=np.sign(last-first)
            stop=last-e
            p=np.array([first,fit[first]])
            q=np.array([stop,fit[stop]])
            v=(first+stop)//2
            z=np.array([v,fit[v]])
            mat=2*np.stack([p-z,q-z])
            if abs(np.linalg.det(mat))<.15*w*w:return
            center=np.linalg.solve(mat,[p@p-z@z,q@q-z@z])
            r=p-center;s=q-center
            theta=np.degrees(np.arctan2(r[0]*s[1]-r[1]*s[0],r@s))
            return dict(tail=p,head=q,style='Full',center=center,sweep=theta),m
        a=shaft(m,unit)
        if a and a['style']=='Full' and not a.get('both'):
            return a,m
    # Two arcs coinciding at the middle must diverge at both ends.
    split=(hi-lo>.8*unit)
    if split[:w//3].mean()>.2 and split[-w//4:].mean()>.3 and (hi-lo)[w//3:2*w//3].min()<.35*unit:
        first=np.flatnonzero(split)[0]
        res=[]
        for line,start in ((lo,0),(hi,first)):
            last=w if start==0 else np.flatnonzero(split)[-1]+1
            fit=curve(line,(np.arange(w)>=start+3)&(np.arange(w)<last-6))
            if fit is None:break
            a=test(fit+(.5 if start==0 else -.5),start,last)
            if not a or 'center' not in a[0]:break
            res.append(a)
        if len(res)==2 and res[0][0]['sweep']*res[1][0]['sweep']<0:return res
    fit=curve(mid,(hi-lo<.31*unit)&(f>.09)&(f<.91))
    a=test(fit)
    if a and .62<a[1].sum()/len(x)<.985:
        left=mask&~a[1]
        st=cv2.connectedComponentsWithStats(left.astype('uint8'))[2][1:]
        if not len(st):return []
        rx,ry,rw,rh,area=max(st.tolist(),key=lambda item:item[-1])
        if area<.7*left.sum():return []
        if rw<1.75*unit and rh<1.8*unit and .32*unit<max(rw,rh):return [a]
    return []


def thick_tip(mask,unit):
    # A wide, filled shaft joined to a much larger colored loop.
    h,w=mask.shape
    if min(h,w)<5*unit or w<8*unit:return
    for flip,a in enumerate((mask,mask[:,::-1])):
        profiles=a[:,-int(4*unit):]
        cnt=profiles.sum(0)
        i=int(np.argmax(cnt))
        tip=cnt[i:]
        if len(tip)<.65*unit or i<1.4*unit or tip[-1]>3 or tip[0]<1.45*unit:continue
        if (np.diff(tip.astype(int))>0).any() or np.max(np.abs(tip-np.linspace(tip[0],tip[-1],len(tip))))>2:continue
        shaft=profiles[:,i-int(1.4*unit):i]
        core=np.flatnonzero(shaft.mean(1)>.9)
        if len(core)<.32*tip[0] or len(core)>.76*tip[0] or np.ptp(core)+1!=len(core):continue
        if abs(np.flatnonzero(a[:,-1]).mean()-core.mean())>2:continue
        x=w-len(tip)-1
        while x>0 and abs(int(a[:,x].sum())-len(core))<3 and a[core,x].mean()>.8:x-=1
        if x<w*.4:continue
        ink=np.zeros_like(mask)
        ink[:,x+1:]=a[:,x+1:]
        head=np.array([0 if flip else w-1,core.mean()])
        tail=np.array([w-x-2 if flip else x+1,core.mean()])
        return [(dict(head=head,tail=tail,style='Full'),ink[:,::-1] if flip else ink)]


def compact_arc(mask,unit):
    # A short, thick circular arc can have its end flare near the extreme
    # column. Fit the shaft circle without the first and last fifth.
    h,w=mask.shape
    if not (1.85*unit<=w<=5*unit and .27*w<h<.64*w and h>=10):return
    for flip,a in enumerate((mask,mask[::-1])):
        width=a.sum(0)
        if not width.all():return
        mid=np.arange(round(.18*w),round(.82*w))
        spine=(a.argmax(0)+h-1-a[::-1].argmax(0))/2
        thick=np.median(width[mid])
        if thick<2 or np.std(width[mid])>.33*thick:continue
        if spine[w//2]>.3*h or min(spine[0],spine[-1])<.61*h:continue
        right=width[-w//6:].max();left=width[:w//6].max()
        if max(left,right)<2.1*thick or min(left,right)>1.6*thick:continue
        pts=np.c_[mid,spine[mid]]
        c=np.linalg.lstsq(np.c_[2*pts,np.ones(len(pts))],np.sum(pts**2,axis=1),rcond=None)[0][:2]
        r=np.linalg.norm(pts-c,axis=1)
        if not .48*w<r.mean()<1.2*w or r.std()>.6:continue
        start,end=np.array([0.,spine[0]]),np.array([w-1.,spine[-1]])
        if max(abs(np.linalg.norm(z-c)-r.mean()) for z in [start,end])>.15*w:continue
        if flip:
            for z in (c,start,end):z[1]=h-1-z[1]
        if left>right:start,end=end,start
        p=start-c;q=end-c
        theta=np.degrees(np.arctan2(p[0]*q[1]-p[1]*q[0],p@q))
        return dict(tail=start,head=end,style='Full',center=c,sweep=theta)
