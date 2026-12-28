"""Offline layout reconstruction for reaction schemes, mechanisms and captions."""
import math,json,re,subprocess,tempfile,traceback
from pathlib import Path
from shapes import tags,colored_disks,split_crossings
from tinytext import combine
import xml.etree.ElementTree as ET
from collections import Counter
import numpy as np
import cv2
from rdkit import Chem

def get_box(mask):
    x,y,w,h=cv2.boundingRect(mask.astype('uint8'))
    return x,y,w,h

def pixels(mask):
    return np.column_stack(np.nonzero(mask))[:,::-1].astype(float)

def arrow(mask,unit):
    """Isolated straight or circular shafts, with end-localized ink."""
    h,w=mask.shape
    if max(w,h)<max(21,1.9*unit) or min(h,w)<3:return
    p=pixels(mask)
    if len(p)<12 or len(p)>100000:return
    center=p.mean(0)
    u=np.linalg.eigh(np.cov(p.T))[1][:,-1]
    v=np.array([-u[1],u[0]])
    t=(p-center)@u;s=(p-center)@v
    span=np.ptp(t)
    t0=t.min()
    t=(t-t0)/span
    mid=(t>.25)&(t<.75)
    if mid.sum()<4:return
    coeff=np.polyfit(t[mid],s[mid],1)
    offset=s-np.polyval(coeff,t)
    width=np.percentile(np.abs(offset[mid]),95)+.45
    def kind(shift):
        if len(shift)<3:return None
        left,right=max(shift),-min(shift)
        if max(left,right)<max(2.1,1.85*width):return None
        if min(left,right)>max(1.6*width,.48*max(left,right)):return 'Full'
        return 'HalfLeft' if right>left else 'HalfRight'
    if width<span*.042 and np.max(np.abs(offset[mid]))<width*1.9 and np.max(abs(offset))<span*.3:
        lo=kind(offset[t<.24]);hi=kind(offset[t>.76])
        if lo or hi:
            head=1 if hi else 0
            # Thin center line must span the gap between its two end zones.
            if not np.all(np.histogram(t,12,range=(0,1))[0]):return
            start=center+u*t0+v*np.polyval(coeff,0)
            end=center+u*(t0+span)+v*np.polyval(coeff,1)
            if head==0:start,end=end,start
            headtype=hi or lo
            if not hi and headtype!='Full':headtype='HalfLeft' if headtype=='HalfRight' else 'HalfRight'
            return dict(tail=start,head=end,style=headtype,both=bool(hi and lo))
    if min(h,w)<unit or len(p)<32:return
    # Iteratively fit a circular arc, trimming the arrowhead outliers.
    q=p.copy()
    for _ in range(3):
        z=np.linalg.lstsq(np.column_stack((2*q,np.ones(len(q)))),(q*q).sum(1),rcond=None)[0]
        c=z[:2];r=math.sqrt(max(.01,z[2]+c@c))
        radial=np.linalg.norm(p-c,axis=1)-r
        q=p[np.abs(radial)<=np.percentile(abs(radial),84)]
    if r<unit*.82 or r>max(h,w)*2:return
    theta=np.arctan2(p[:,1]-c[1],p[:,0]-c[0])%(2*np.pi)
    order=np.sort(theta)
    gap=np.diff(np.r_[order,order[0]+2*np.pi]).argmax()
    begin=order[(gap+1)%len(order)]
    phi=(theta-begin+1e-8)%(2*np.pi)
    extent=phi.max()
    if not .87<extent<5.1:return
    f=phi/extent
    mid=(f>.23)&(f<.77)
    if mid.sum()<8 or not np.all(np.histogram(f,12,range=(0,1))[0]):return
    width=np.percentile(abs(radial[mid]),94)+.35
    if width>r*.12 or np.max(abs(radial[mid]))>.2*r:return
    # Subtract local curvature, including noncircular printed arcs.
    def tip(g):
        grid=np.linspace(0,.36,25)
        pts=[]
        for a,b in zip(grid,grid[1:]):
            part=radial[(g>=a)&(g<b)]
            if len(part):pts.append(((a+b)/2,np.median(part),np.ptp(part)))
        if len(pts)<14:return
        bins=np.array(pts)
        if np.max(bins[:12,2])<max(4.5,2*np.median(bins[13:,2])):return
        shaft=bins[bins[:,0]>.134]
        trend=np.polyfit(shaft[:,0],shaft[:,1],2)
        region=g<.128
        delta=radial[region]-np.polyval(trend,g[region])
        return kind(delta)
    lo=tip(f);hi=tip(1-f)
    if bool(lo)==bool(hi):return
    def xy(angle):return c+r*np.array([math.cos(angle),math.sin(angle)])
    first,last=xy(begin),xy(begin+extent)
    style=hi or lo
    # For an increasing screen angle, the outside of the arc is on the left.
    if hi and style!='Full':style='HalfLeft' if style=='HalfRight' else 'HalfRight'
    return dict(tail=first if hi else last,head=last if hi else first,style=style,
                center=c,sweep=math.degrees(extent)*(-1 if hi else 1))

def elbow(mask,unit):
    if min(mask.shape)<2.2*unit or np.mean(mask)>.085:return
    contours=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    if len(contours)!=1:return
    pts=cv2.approxPolyDP(contours[0],max(1.5,.11*unit),True)[:,0,:].astype(float)
    if not 5<=len(pts)<=13:return
    a,b=np.unravel_index(np.linalg.norm(pts[None]-pts[:,None],axis=-1).argmax(),(len(pts),len(pts)))
    u,v=pts[a],pts[b]
    def project(p,start,end):
        delta=end-start
        norm=max(.1,np.linalg.norm(delta))
        return (p-start)@delta/norm**2, (p-start)@np.array([delta[1],-delta[0]])/norm
    mid=pts[np.abs(project(pts,u,v)[1]).argmax()]
    for start,tip in ((u,v),(v,u)):
        if min(np.linalg.norm(mid-start),np.linalg.norm(mid-tip))<unit*2:continue
        p=pixels(mask)
        t,z=project(p,start,mid);s,r=project(p,mid,tip)
        good=((t>=-.04)&(t<1.04)&(abs(z)<.22*unit))|((s>=-.05)&(s<1.04)&(abs(r)<.22*unit))
        if good.mean()<.89 or ((~good)&(s<.72)).sum()>6:continue
        end=r[(s>.76)&(s<.99)]
        if len(end) and min(end)<-.19*unit and max(end)>.19*unit:
            return dict(tail=start,head=tip,via=mid,style='Full')

from planes import isolate,read_short,layers,split_regions,label_runs
from marks import separate,shaft,typeset,unicode_text,short_label

def classify(binary):
    count,lab,stats,centers=cv2.connectedComponentsWithStats(binary)
    if count>8500:raise ValueError('图面过密，请按反应步骤裁剪')
    heights=[h for x,y,w,h,n in stats[1:] if 5<=h<max(18,binary.shape[0]*.17) and .2*h<w<1.55*h and .09*w*h<n<.91*w*h]
    unit=float(np.median(heights)) if len(heights)>=4 else float(np.clip(max(binary.shape)/42,8,36))
    unit=max(7.,unit)
    objects=[];rest=binary.copy();dots=[]
    # Group dashed table rules before considering individual minus signs.
    rows={}
    for k,(x,y,w,h,n) in enumerate(stats[1:].tolist(),1):
        if w>=max(4,1.65*h) and w<=1.1*unit and n>.73*w*h:
            rows.setdefault(round((y+h/2)/max(2,.18*unit)),[]).append((x,k))
    for row in rows.values():
        if len(row)<6:continue
        row.sort()
        steps=np.diff([x for x,k in row]);step=np.median(steps)
        if step>2.2*unit:continue
        for run in np.split(np.arange(len(row)),np.flatnonzero(abs(steps-step)>.28*step)+1):
            if len(run)<6:continue
            for i in run:
                k=row[i][1];x,y,w,h=stats[k,:4].tolist()
                objects.append(('divider',(x,y,w,h),{}))
                rest[y:y+h,x:x+w][lab[y:y+h,x:x+w]==k]=0
    for k in range(1,count):
        x,y,w,h,n=map(int,stats[k]);box=(x,y,w,h)
        if n<=1:rest[y:y+h,x:x+w][lab[y:y+h,x:x+w]==k]=0;continue
        mask=(lab[y:y+h,x:x+w]==k)
        if not rest[y:y+h,x:x+w][mask].any():continue
        typ=None;data={}
        # A plus has uninterrupted central axes and four empty corners.
        if .72<w/h<1.38 and min(w,h)>=5 and max(w,h)<2.5*unit:
            horizontal=mask.sum(1);vertical=mask.sum(0)
            if (horizontal.max()>=.9*w and vertical.max()>=.9*h and
                abs(np.argmax(horizontal)-(h-1)/2)<.24*h and abs(np.argmax(vertical)-(w-1)/2)<.24*w and n<.67*w*h):
                typ='Plus'
                if n>.60*w*h:typ=None
            # Characters like e or B have interior bars too; a circled
            # charge must have a separate sign inside a nearly round ring.
            if min(w,h)>9 and abs(w-h)<.18*h and n<.52*w*h:
                mid=(binary[y:y+h,x:x+w] & ~mask)[h//4:h-h//4,w//4:w-w//4]
                if mid.sum() and not mask[round(.29*h):h-round(.29*h),round(.29*w):w-round(.29*w)].any() and mid.sum(1).max()>=.56*mid.shape[1]:
                    typ='CirclePlus' if mid.sum(0).max()>.55*mid.shape[0] else 'CircleMinus'
                    rest[y:y+h,x:x+w]=0
        if not rest[y:y+h,x:x+w][mask].any() and typ is None:continue
        if not typ and w>=max(4,1.65*h) and w<=unit*1.05 and n>.73*w*h:
            # Exclude horizontal strokes within words and atom labels.
            pad=max(1,round(.18*unit))
            if not binary[max(0,y-pad):y,x:x+w].any() and not binary[y+h:y+h+pad,x:x+w].any():
                if not (binary[y:y+h,max(0,x-2):x].any() or binary[y:y+h,x+w:x+w+2].any()):
                    # Suppress rows of aligned separator dashes.
                    neighborhood=binary[y:y+h,max(0,x-int(unit*2)):x+w+int(unit*2)]
                    below=binary[y+h+pad:y+h+int(unit*.85),x:x+w]
                    if neighborhood.sum()<=n*2.6 or (w>=.48*unit and below.sum()>.62*n):typ='Minus'
        if typ in ('Minus','Plus'):
            # Midline dashes and crossed letters inside a word belong to OCR.
            gap=max(2,round((.27 if typ=='Minus' else .18)*unit))
            band=binary[max(0,y-int(unit*.7)):y+h+int(unit*.7),max(0,x-gap):x+w+gap]
            local=x-max(0,x-gap)
            side=np.hstack((band[:,:local],band[:,local+w:]))
            height=np.flatnonzero(side.any(1))
            if len(height) and np.ptp(height)>.65*unit and side[min(y,int(unit*.7)):min(y,int(unit*.7))+h].any():
                if typ=='Minus' and h<.31*unit and np.ptp(height)>h*2:typ=None
                elif typ=='Plus' and h>.76*unit:typ=None
        if not typ and max(w,h)<=max(8,unit*.58) and .62<w/h<1.65 and n>.60*w*h:
            # Degree signs, percent loops and zeros are hollow.
            if mask[h//3:h-h//3,w//3:w-w//3].mean()>.74 and (.65<=w/h<=1.42 or h<=3):
                dots.append(k);continue
        if not typ and max(w,h)>=1.13*unit:
            a=shaft(mask,unit) or (arrow(mask,unit) if min(w,h)>.35*max(w,h) else None) or elbow(mask,unit)
            if not a and w>=5*unit:
                # Keep residual label ink available for OCR.
                parts=separate(mask,unit)
                for part,stroke in parts:
                    for key in ('head','tail','center'):
                        if key in part:part[key]=(part[key]+[x,y]).tolist()
                    px,py,pw,ph=get_box(stroke)
                    objects.append(('arc' if 'center' in part else 'arrow',(x+px,y+py,pw,ph),part))
                    rest[y:y+h,x:x+w][stroke]=0
                if parts:continue
            if a:
                # A radical dot sometimes touches the tip by a single diagonal pixel.
                if 'center' in a and a['style']!='Full':
                    _,_,parts,_=cv2.connectedComponentsWithStats(mask.astype('uint8'),connectivity=4)
                    for dx,dy,d,e,area in parts[1:].tolist():
                        if 3<=min(d,e) and max(d,e)<=.64*unit and abs(d-e)<=1 and .64*d*e<=area<.96*d*e:
                            if np.linalg.norm(np.array([dx+d/2,dy+e/2])-a['head'])<.8*unit:
                                objects.append(('Electron',(x+dx,y+dy,d,e),{}))
                                break
                for key in ('head','tail','center','via','bend'):
                    if key in a:a[key]=(a[key]+[x,y]).tolist()
                data=a;typ='arc' if 'center' in a else 'arrow'
        if typ:
            objects.append((typ,box,data))
            rest[y:y+h,x:x+w][mask]=0
    # Distinguish electron pairs from punctuation; leave dots over letters
    # and decimal points in text lines for the OCR engine.
    used=set()
    # A regularly spaced row of points is a printed divider, not lone pairs.
    # Preserve the ink as lines so the molecule model cannot absorb the row.
    if len(dots)>512:raise ValueError('点阵过密，请单独裁出反应式或机理图')
    for axis in (0,1):
        for k in dots:
            if k in used:continue
            row=sorted((centers[j,axis],j) for j in dots if j not in used and
                       abs(centers[j,1-axis]-centers[k,1-axis])<1.6 and .42<stats[j,4]/stats[k,4]<2.4)
            if len(row)<7:continue
            steps=np.diff([z for z,j in row])
            step=np.median(steps)
            if step<2 or step>2*unit:continue
            runs=np.split(np.arange(len(row)),np.flatnonzero(abs(steps-step)>.32*step)+1)
            for run in runs:
                if len(run)<7:continue
                for i in run:
                    j=row[i][1];used.add(j)
                    x,y,w,h=stats[j,:4].tolist()
                    objects.append(('divider',(x,y,w,h),{}))
                    rest[y:y+h,x:x+w][lab[y:y+h,x:x+w]==j]=0
    dots=[k for k in dots if k not in used]
    if len(dots)>120:raise ValueError('点阵过密，请单独裁出反应式或机理图')
    for k in dots:
        if k in used:continue
        x,y,w,h,n=map(int,stats[k]);cx,cy=centers[k]
        near=[(np.linalg.norm(centers[j]-centers[k]),j) for j in dots if j!=k and j not in used and .56<stats[j,4]/n<1.8]
        dist,j=min(near,default=(1e9,None))
        pair=dist<=max(4.6*w,.68*unit)
        if pair:
            # Suppress accidental pairs spanning whole letters and large diagonal gaps.
            dx,dy=abs(centers[k]-centers[j])
            if min(dx,dy)>.68*max(w,h) and max(dx,dy)>1.7*max(w,h):continue
        group=[k,j] if pair else [k]
        if not pair:
            if min(w,h)<3 or max(w,h)>max(8,.58*unit):continue
            zone=rest[max(0,y-int(unit*.8)):y+h+int(unit*.8),max(0,x-int(unit*.7)):x+w+int(unit*.7)]
            if zone.sum()>n*1.5 or max(w,h)>.58*unit:
                if n<max(10,.048*unit*unit) or w*h<.063*unit*unit:continue
                if max(w,h)>.6*unit and not (min(w,h)>=5 and n>=.68*w*h):continue
                if n<.61*w*h or n>.98*w*h:continue
        if pair:
            left,right=sorted((int(centers[j,0]),int(cx)))
            top,bottom=sorted((int(centers[j,1]),int(cy)))
            pad=round(unit*.45)
            if rest[max(0,top-pad):bottom+pad+1,max(0,left-pad):right+pad+1].sum()>n*2.8 and bottom-top<=right-left:continue
        used.update(group)
        x0,y0=stats[group,:2].min(axis=0)
        x1,y1=(stats[group,:2]+stats[group,2:4]).max(axis=0)
        objects.append(('LonePair' if pair else 'Electron',tuple(map(int,(x0,y0,x1-x0,y1-y0))),{}))
        roi=rest[y0:y1,x0:x1];roi[np.isin(lab[y0:y1,x0:x1],group)]=0
    return objects,rest,unit

def zones(rest,unit):
    # Join neighboring letters horizontally before fitting molecular panels.
    hx=max(3,round(unit*1.27));hy=max(2,round(unit*.48))
    dilated=cv2.dilate(rest,cv2.getStructuringElement(cv2.MORPH_RECT,(hx,hy)))
    n,l,stats,_=cv2.connectedComponentsWithStats(dilated)
    for i in range(1,n):
        x,y,w,h,_=stats[i]
        roi=(l[y:y+h,x:x+w]==i)&(rest[y:y+h,x:x+w]!=0)
        if roi.sum()<3:continue
        p,q,u,v=get_box(roi)
        patch=roi[q:q+v,p:p+u]
        if v>=unit*1.9 and u>v*1.4:
            st=cv2.connectedComponentsWithStats(patch.astype('uint8'))[2][1:]
            if len(st)>3 and st[:,3].max()<1.62*unit:
                gaps=np.where(patch.sum(1)==0)[0]
                if len(gaps):
                    for row in np.split(np.arange(v),gaps+1):
                        if not len(row) or not patch[row].any():continue
                        a,b,c,d=get_box(patch[row])
                        yield tuple(map(int,(x+p+a,y+q+b+row[0],c,d))),patch[row][b:b+d,a:a+c]
                    continue
        yield tuple(map(int,(x+p,y+q,u,v))),patch

def ocr(images,tmp):
    if not images:return [],''
    paths=[]
    for i,crop in enumerate(images):
        scale=min(5,48/crop.shape[0],2140/crop.shape[1])
        gray=cv2.resize(crop,(max(1,round(crop.shape[1]*scale)),max(1,round(crop.shape[0]*scale))),interpolation=cv2.INTER_CUBIC)
        gray=cv2.copyMakeBorder(gray,18,18,18,18,cv2.BORDER_CONSTANT,value=255)
        path=tmp/f'line{i}.png'
        cv2.imencode('.png',gray)[1].tofile(path)
        paths.append(str(path))
    exe=Path(__file__).with_name('QuillText.exe')
    result=[]
    try:
        for i in range(0,len(paths),32):
            p=subprocess.run([str(exe),*paths[i:i+32]],capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW,timeout=35,check=True)
            result.extend(p.stdout.decode('utf8').splitlines())
        if len(result)!=len(paths):raise ValueError('OCR line count')
        return result,''
    except Exception:
        return ['']*len(images),'Windows OCR 不可用，请检查语言包'

class Sheet:
    def __init__(self,width,height,unit):
        self.scale=min(2.5,12/unit,1320/width,1700/height)
        self.i=10
        self.doc=ET.Element('CDXML',BondLength='20',LabelFont='3',CaptionFont='4',LabelSize='10',CaptionSize='10')
        ft=ET.SubElement(self.doc,'fonttable',id='1')
        for i,name in enumerate(('Arial','Arial','Microsoft YaHei'),2):
            ET.SubElement(ft,'font',id=str(i),charset='utf-8',name=name)
        ct=ET.SubElement(self.doc,'colortable')
        for v in ('1','0'):ET.SubElement(ct,'color',r=v,g=v,b=v)
        w,h=math.ceil(width*self.scale+60),math.ceil(height*self.scale+60)
        self.page=ET.SubElement(self.doc,'page',id='5',BoundingBox=f'0 0 {w} {h}',WidthPages=str(math.ceil(w/520)),HeightPages=str(math.ceil(h/700)))
        self.segments=0
    def new(self):
        self.i+=1
        return str(self.i)
    def pt(self,x,y):
        return f'{30+x*self.scale:.3f} {30+y*self.scale:.3f}'
    def add_arrow(self,a):
        head,tail=a['head'],a['tail']
        if 'bend' in a:
            ET.SubElement(self.page,'graphic',id=self.new(),GraphicType='Line',
                          BoundingBox=self.pt(*a['bend'])+' '+self.pt(*tail))
            tail=a['bend']
        if 'via' in a:
            ET.SubElement(self.page,'graphic',id=self.new(),GraphicType='Line',
                          BoundingBox=self.pt(*a['via'])+' '+self.pt(*tail))
            tail=a['via']
        opts=dict(BoundingBox=self.pt(*head)+' '+self.pt(*tail),Head3D=self.pt(*head)+' 0',Tail3D=self.pt(*tail)+' 0',
             ArrowheadHead=a['style'],ArrowheadType='Solid',HeadSize='750',
             ArrowheadCenterSize='600',ArrowheadWidth='230',FillType='None',
             ArrowheadTail='Full' if a.get('both') else 'None')
        if 'center' in a:
            c=np.array(a['center']);r=np.linalg.norm(c-head)
            opts.update(Center3D=self.pt(*c)+' 0',AngularSize=f"{a['sweep']:.2f}",
              MajorAxisEnd3D=self.pt(*(c+[r,0]))+' 0',MinorAxisEnd3D=self.pt(*(c+[0,r]))+' 0')
        if a.get('rgb'):
            ct=self.doc.find('colortable')
            opts['color']=str(len(ct)+2)
            ET.SubElement(ct,'color',**{k:f'{v/255:.5f}' for k,v in zip('rgb',a['rgb'])})
        if 'stroke' in a:
            opts['LineWidth']=f"{max(.7,min(8,a['stroke']*self.scale*.35)):.2f}"
        ET.SubElement(self.page,'arrow',id=self.new(),**opts)
    def symbol(self,kind,box):
        x,y,w,h=box
        ET.SubElement(self.page,'graphic',id=self.new(),GraphicType='Symbol',SymbolType=kind,
                      BoundingBox=self.pt(x,y)+' '+self.pt(x+w,y+h))
    def text(self,value,box,runs):
        x,y,w,h=box
        size=np.clip(min(1.27*h,1.9*w/max(1,len(value)))*self.scale,4,28)
        node=ET.SubElement(self.page,'t',id=self.new(),p=self.pt(x,y+h*.91),Justification='Left')
        from itertools import groupby
        for face,letters in groupby(runs,key=lambda item:item[1]):
            ET.SubElement(node,'s',font='4',size=f'{size:.2f}',face=str(face)).text=''.join(c for c,_ in letters)
    def trace(self,mask,box):
        # Keep uncertain shapes moveable as one group. They carry no bond data.
        x,y,w,h=box
        group=ET.SubElement(self.page,'group',id=self.new())
        contours,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            pts=cv2.approxPolyDP(c,max(.6,.45/self.scale),True)[:,0,:]+[x,y]
            if len(pts)<2:
                if len(pts):self.symbol('Electron',(*pts[0],1,1))
                continue
            for a,b in zip(pts,np.roll(pts,-1,axis=0)):
                self.segments+=1
                if self.segments>12000:raise ValueError('待复核轮廓过多，请分区截图')
                ET.SubElement(group,'graphic',id=self.new(),GraphicType='Line',LineWidth='0.55',
                              BoundingBox=self.pt(*b)+' '+self.pt(*a))
                if len(pts)==2:break
    def molecule(self,m,box,export,tmp):
        src=tmp/'part.cdxml'
        if export([m],src):raise ValueError('回读差异')
        doc=ET.parse(src)
        parts=doc.findall('./page/fragment')
        if not parts:raise ValueError('无结构')
        elements=[el for f in parts for el in f.iter()]
        ids={el.get('id'):self.new() for el in elements if el.get('id')}
        nodes=[el for el in elements if el.tag=='n' and el.get('p')]
        xy=np.array([list(map(float,n.get('p').split())) for n in nodes])
        x,y,w,h=box
        span=np.ptp(xy,axis=0)
        factor=min(w/max(1,span[0]),h/max(1,span[1]),1.85/self.scale)
        if factor*self.scale<.31:raise ValueError('结构过密')
        offset=np.array([x+w/2,y+h/2])-factor*(xy.max(0)+xy.min(0))/2
        for el in elements:
            if el.get('id'):el.set('id',ids[el.get('id')])
            for k in ('B','E','BondOrdering','Attachments','ConnectionOrder','CrossingBonds'):
                if el.get(k):el.set(k,' '.join(ids.get(i,i) for i in el.get(k).split()))
            if el.get('p'):
                p=np.array(list(map(float,el.get('p').split())))
                el.set('p',self.pt(*(offset+p*factor)))
            if el.tag=='s':el.set('size',str(round(max(5,min(13,10*factor*self.scale)),2)))
            el.attrib.pop('BoundingBox',None)
        # Test final geometry and ID substitutions before committing a fragment.
        test=ET.Element('CDXML');pg=ET.SubElement(test,'page')
        pg.extend(parts)
        back=Chem.MolsFromCDXML(ET.tostring(test,encoding='unicode'))
        if sorted(s for x in back for s in Chem.MolToSmiles(Chem.RemoveHs(x)).split('.'))!=sorted(Chem.MolToSmiles(Chem.RemoveHs(m)).split('.')):
            raise ValueError('排版后手性或结构变化')
        self.page.extend(parts)
        return [part.get('id') for part in parts]

def run(job,cfg,model,recognize,export):
    for i in range(cfg['count']):
        print(i,flush=True)
        try:
            with tempfile.TemporaryDirectory(dir=job) as work:
                note=process(job,i,Path(cfg['out']),Path(work),model,recognize,export,cfg.get('_vision'))
        except Exception as exc:
            traceback.print_exc()
            note='失败 '+str(exc)[:90]
        (job/f'{i}.txt').write_text(note,encoding='utf8')

def process(job,i,out,tmp,model,recognize,export,ai=None):
    frame=cv2.imdecode(np.fromfile(job/f'{i}.png',dtype=np.uint8),1)
    if frame is None:raise ValueError('无法读取图片')
    if np.median(frame)<90:frame=255-frame
    if max(frame.shape)>3200:
        scale=3200/max(frame.shape)
        frame=cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    gray=frame.min(axis=2)
    ink=(gray<190).astype('uint8')
    if ink.sum()<12 or ink.mean()>.58:raise ValueError('请选用清晰的浅底图')
    assist=None;options={}
    if ai is not None:
        from fusion import Review,suggestion
        assist=Review(ai,job,i,frame,'scheme',export)
    import layout,network
    early=[];metals=[];anchors=[];layout_note='';dimers=[]
    import bridges,arcfix
    if min(ink.shape)>=90 and max(ink.shape)>=260:
        try:
            work=ink.copy()
            dimers=bridges.locate(frame,work)
            if dimers:ink=work
        except Exception as exc:
            layout_note=' 桥联检测回退 '+type(exc).__name__
    if min(ink.shape)>=70 and max(ink.shape)>=260 and ink.sum()>=550:
        try:
            work=ink.copy()
            early,metals,anchors=layout.separate(frame,work)
            ink=work
        except Exception as exc:
            layout_note+=' 区域检测回退 '+type(exc).__name__
    import detail,links
    panel_parts=links.forks(ink)+links.twin_arcs(ink)+layout.split_panels(ink)
    panel_parts.extend(network.slim_arrows(ink))
    badges=tags(frame,ink)
    frames,ink=isolate(ink)
    disks=colored_disks(frame)
    frames.extend(split_crossings(ink))
    hooks=layers(frame,ink)
    if hooks:
        ink=ink.copy()
        for (x,y,w,h),curve,m in hooks:
            # Suppress the colored antialiased edge without erasing intersecting black bonds.
            roi=frame[y:y+h,x:x+w]
            sat=roi.max(2).astype(int)-roi.min(2)
            stroke=cv2.dilate(m.astype('uint8'),np.ones((3,3),'uint8'))>0
            ink[y:y+h,x:x+w][stroke&(sat>27)]=0
    objects,rest,unit=classify(ink)
    # After detaching an arrow crossing a bracket, keep both arms of the bracket.
    for idx,(kind,box,d) in enumerate(objects):
        if kind!='arrow' or d.get('style')=='Full':continue
        x,y,w,h=box
        if h<=4*w or h<30:continue
        if any(k=='arrow' and abs(b[0]-x-w)<4 and y<b[1]<y+h for k,b,_ in frames):
            objects[idx]=('linework',box,dict(pixels=ink[y:y+h,x:x+w].astype(bool)))
    brackets=network.trim_brackets(objects,anchors,ink)
    objects.extend(frames+panel_parts)
    for box,curve,_ in hooks:
        objects.append(('arc' if 'center' in curve else 'arrow',box,curve))
    # Separate colored curved arrows that touch black atom labels. Only
    # remove accepted strokes from the residual passed to the structure model.
    sat=(frame.max(2).astype(int)-frame.min(2)>65)&(ink>0)
    if sat.any() and sat.sum()<.52*ink.sum():
        count,lab,boxes,_=cv2.connectedComponentsWithStats(sat.astype('uint8'))
        for k in range(1,count):
            x,y,a,b,n=boxes[k].tolist()
            if max(a,b)<1.4*unit or min(a,b)<.44*unit or n<24:continue
            mask=lab[y:y+b,x:x+a]==k
            if rest[y:y+b,x:x+a][mask].mean()<.85:continue
            curve=shaft(mask,unit)
            if not curve or 'center' not in curve or abs(curve['sweep'])<25:continue
            for key in ('head','tail','center'):curve[key]=(curve[key]+[x,y]).tolist()
            objects.append(('arc',(x,y,a,b),curve))
            rest[y:y+b,x:x+a][mask]=0
    # Paired parallel shafts often have a one-pixel fringe on the flat side.
    halves=[v for k,_,v in objects if k=='arrow' and v['style']!='Full']
    for k,_,v in objects:
        if k!='arrow' or v['style']!='Full' or v.get('both') or 'via' in v:continue
        for other in halves:
            if max(np.linalg.norm(np.subtract(v[p],other[q])) for p,q in [('head','tail'),('tail','head')])<.66*unit:
                v['style']=other['style']
                break
    h,w=gray.shape
    sheet=Sheet(w,h,unit)
    entries=[];preview=frame.copy()
    def record(kind,box,**details):
        entries.append(dict(kind=kind,box=box,**details))
        x,y,a,b=box
        color={'molecule':(130,144,0),'outline':(0,116,241),'text':(194,90,39)}.get(kind,(163,54,148))
        cv2.rectangle(preview,(x-2,y-2),(x+a+1,y+b+1),color,max(1,round(unit/15)))
    objects=arcfix.repair(objects,frame)
    for dimer in dimers:bridges.render(sheet,record,dimer)
    for item in metals:layout.draw_complex(sheet,record,item)
    for (x,y,a,b),rgb,_,_,_ in badges:
        ct=sheet.doc.find('colortable')
        color=str(len(ct)+2)
        ET.SubElement(ct,'color',**{k:f'{v/255:.5f}' for k,v in zip('rgb',rgb)})
        ET.SubElement(sheet.page,'graphic',id=sheet.new(),GraphicType='Rectangle',
                      RectangleType='RoundEdge Filled',color=color,BoundingBox=sheet.pt(x,y)+' '+sheet.pt(x+a,y+b))
        record('highlight',(x,y,a,b),id=str(sheet.i),rgb=rgb)
    for x,y,r,rgb in disks:
        ct=sheet.doc.find('colortable')
        color=str(len(ct)+2)
        ET.SubElement(ct,'color',**{k:f'{v/255:.5f}' for k,v in zip('rgb',rgb)})
        ET.SubElement(sheet.page,'graphic',id=sheet.new(),GraphicType='Oval',OvalType='Circle Filled',
                      color=color,BoundingBox=sheet.pt(x+r,y)+' '+sheet.pt(x,y),
                      Center3D=sheet.pt(x,y)+' 0',MajorAxisEnd3D=sheet.pt(x+r,y)+' 0',
                      MinorAxisEnd3D=sheet.pt(x,y-r)+' 0')
        record('placeholder',(x-r,y-r,r*2,r*2),id=str(sheet.i),rgb=rgb,review=True)
    for typ,box,data in objects:
        if typ=='Electron':
            x,y,a,b=box
            # A baseline separator in a salt can look like a radical. Only
            # convert after finding an independent short halide label.
            salt=rest[max(0,y-int(unit)):int(y+unit),x+a:int(x+a+unit*4)]
            if salt.size:
                tx,ty,tw,th=cv2.boundingRect(salt)
                if 0<tx<unit*.52 and 1.28*unit<tw<3*unit and .76*unit<th<1.35*unit:
                    label=rest[max(0,y-int(unit))+ty:max(0,y-int(unit))+ty+th,x+a+tx:x+a+tx+tw]
                    if read_short(label) in ('HBr','HCl'):
                        size=max(6,round(unit))
                        pos=(x,y-size//2,a,size)
                        sheet.text('·',pos,[('·',0)])
                        record('text',box,value='·',raw='',id=str(sheet.i))
                        typ=None
            if typ is None:continue
        if typ in ('arrow','arc'):sheet.add_arrow(data)
        elif typ=='linework':
            sheet.trace(data['pixels'],box)
            record('outline',box,reason='括号、边框或引线')
            continue
        elif typ=='frame':
            x,y,a,b=box
            ET.SubElement(sheet.page,'graphic',id=sheet.new(),GraphicType='Rectangle',
                          BoundingBox=sheet.pt(x,y)+' '+sheet.pt(x+a,y+b))
        elif typ=='divider':
            x,y,a,b=box
            p,q=((x+a/2,y),(x+a/2,y+b)) if a<=b else ((x,y+b/2),(x+a,y+b/2))
            ET.SubElement(sheet.page,'graphic',id=sheet.new(),GraphicType='Line',
                          BoundingBox=sheet.pt(*p)+' '+sheet.pt(*q),LineWidth=f'{min(a,b)*sheet.scale:.2f}')
        else:sheet.symbol(typ,box)
        record(typ,box,id=str(sheet.i),**data)
    alternate={}
    texts=[(b,m,g) for _,_,b,m,g in badges]
    for box,mask in split_regions(zones(rest,unit),unit):
        x,y,a,b=box
        raw=frame[y:y+b,x:x+a].copy()
        hits=[(u,v,r) for u,v,r,_ in disks if x<=u<x+a and y<=v<y+b and mask[v-y,u-x]]
        if hits:
            # Do not infer a chemical identity from a generic colour marker.
            residue=mask.astype('uint8')
            for u,v,r in hits:cv2.circle(residue,(u-x,v-y),r+1,0,-1)
            if residue.any():
                sheet.trace(residue,box);record('outline',box,reason='含彩色占位基团，保留连接轮廓')
            continue
        if hooks and max(a,b)<unit*3 and any(
                x+a>=sx and x<=sx+sw and y+b>=sy and y<=sy+sh for (sx,sy,sw,sh),_,_ in hooks):
            # Tiny markers superposed on coloured arrows are not oxygen labels.
            sheet.trace(mask,box);record('outline',box,reason='彩色箭头邻近标记')
            continue
        original=raw.min(2)
        raw[~mask]=255
        if a>unit*5 and b<=.21*unit and mask.mean()>.68:
            ET.SubElement(sheet.page,'graphic',id=sheet.new(),GraphicType='Line',
                          BoundingBox=sheet.pt(x,y+b/2)+' '+sheet.pt(x+a,y+b/2))
            record('divider',box,id=str(sheet.i))
            continue
        if len(hooks)>=3 and max(a,b)>min(frame.shape[:2])*.42 and mask.mean()<.22:
            sheet.trace(mask,box);record('outline',box,reason='密集鱼钩图中的残余线条')
            continue
        if b>=unit*2.18 and a>2.4*unit:
            components=cv2.connectedComponentsWithStats(mask.astype('uint8'))[2][1:]
            if (len(components)>18 and np.median(components[:,3])<=1.4*unit and
                    components[:,3].max()<1.9*unit):
                # Multiple rows of a table are not one molecule.
                blank=np.flatnonzero(~mask.any(1))
                if len(blank):
                    for rows in np.split(np.arange(b),blank+1):
                        if len(rows)<3 or not mask[rows].any():continue
                        dx,dy,c,d=get_box(mask[rows])
                        dy+=int(rows[0])
                        texts.append(((x+dx,y+dy,c,d),mask[dy:dy+d,dx:dx+c],raw[dy:dy+d,dx:dx+c].min(2)))
                    continue
        if b>=unit*2.18 and a>unit*1.6 and max(a,b)>unit*2.4:
            try:
                crop=cv2.copyMakeBorder(raw[:,:,::-1],5,5,5,5,cv2.BORDER_CONSTANT,value=(255,)*3)
                capture=network.Capture(model)
                choices=[]
                mol,_,note=recognize(capture,crop,False,choices) if assist else recognize(capture,crop,False)
                # Aryl variables Ar, Ar1 and Ar2 can arrive as bonded argon
                # ions from OCSR. Do not invent identities for their suffixes.
                if any(atom.GetAtomicNum()==18 and atom.GetDegree() for atom in mol.GetAtoms()):
                    raise ValueError('Ar 可能为芳基占位符，未按氩原子输出，请核对')
                if any(atom.GetAtomicNum()>103 for atom in mol.GetAtoms()):
                    raise ValueError('超重元素可能来自缩写误读，请复核')
                if mol.GetNumHeavyAtoms()<3 or len(Chem.GetMolFrags(mol))!=1:
                    raise ValueError('片段不完整')
                centers=list(layout.metal_labels(anchors,box,mask))
                for _,metal,_ in centers:
                    if not any(a.GetSymbol()==metal for a in mol.GetAtoms()):
                        raise ValueError('结构结果与金属标签不符')
                if any(a.GetAtomicNum()==0 for a in mol.GetAtoms()):
                    named=layout.nickname_graph(sheet,mol,box)
                    if named:
                        record('genericStructure',box,id=named[0],labels=named[1],review=True,note=note)
                        continue
                ids=sheet.molecule(mol,box,export,tmp)
                record('molecule',box,ids=ids,smiles=Chem.MolToSmiles(mol),note=note)
                if assist:
                    try:options[id(entries[-1])]=(suggestion(mol,choices,box),mol,[el for el in sheet.page if el.get('id') in ids])
                    except Exception:pass
                continue
            except Exception as error:
                if model is not None:
                    try:
                        data=network.validate(crop,capture.first,list(layout.metal_labels(anchors,box,mask)),box)
                        if not data and brackets:
                            extra=network.bracket_graph(crop,capture.first,list(layout.metal_labels(anchors,box,mask)),box,brackets)
                            if extra:
                                data,stubs=extra
                                network.render_stubs(sheet,stubs,box)
                        if data:
                            record('graphCandidate',box,**network.write(sheet,data))
                            continue
                    except (ValueError,RuntimeError,TypeError,IndexError,KeyError,AttributeError,OSError,ImportError,cv2.error) as detail:
                        layout_note=' 图结构复核不可用 '+type(detail).__name__
                mask=mask.copy()
                local=False
                if anchors:
                    import fragments
                    try:local=fragments.recover(sheet,record,frame,box,mask,anchors)
                    except (RuntimeError,ValueError,KeyError,OSError,ImportError,cv2.error):pass
                for rect,metal,score in ([] if local else layout.metal_labels(anchors,box,mask)):
                    u,v,ww,hh=rect
                    layout.isolated_center(sheet,record,rect,metal,score)
                    mask[v-y:v-y+hh,u-x:u-x+ww]=0
                if mask.any():
                    start=len(sheet.page)
                    sheet.trace(mask,box)
                    record('outline',box,reason=str(error)[:70])
                    if assist and not local and not anchors and not metals:
                        options[id(entries[-1])]=(suggestion(None,[],box),None,list(sheet.page)[start:])
                continue
        # Preserve anti-aliasing when no neighbouring symbols intrude.
        isolated=not np.any((original<180)&~mask)
        if not isolated and b<=13 and a>=b*1.7:
            # Anti-aliasing is essential for distinguishing 6/e and 0/O.
            # Do not allow a nearby bond to dominate the alternative crop.
            if np.count_nonzero((original<180)&~mask)<=.18*mask.sum():
                alternate[len(texts)]=original
        texts.append((box,mask,original if isolated else raw.min(2)))
    labels,warning=ocr([r[2] for r in texts],tmp)
    readings,fallback=combine([r[2] for r in texts],labels,alternate)
    warning=(warning+' '+fallback+layout_note).strip()
    for box,mask,crop,value,confidence in early:
        texts.append((box,mask,crop))
        readings.append((value,dict(engine='PP-OCRv5',detector='PP-OCRv6',neural=value,neuralScore=confidence,review=confidence<.94)))
    for (value,meta),(box,mask,_) in zip(readings,texts):
        value=''.join(c for c in value.strip() if c.isprintable())
        raw_text=value
        if not value:value=read_short(mask) or single_glyph(mask)
        if re.fullmatch(r'(?:Pd|Ni|Fe|Cu|Ir|Pt|Ru|Co)(?:[Il1]{1,3}|O|0)',value):
            st=cv2.connectedComponentsWithStats(mask.astype('uint8'))[2][1:]
            raised=[q for q in st if q[1]+q[3]<.77*mask.shape[0] and q[0]>.48*mask.shape[1]]
            if len(raised)==len(value)-2:
                value=value[:2]+('0' if value[2:] in ('O','0') else 'I'*len(raised))
                meta['oxidation']=True
        value=re.sub(r'(?<=\d)\s*[*º°]\s*C\b',' °C',value)
        value=re.sub(r'(?<=\d)(?=equiv\b|mol%)',' ',value)
        value=re.sub(r'(?<=\bwith)(?=\d)',' ',value)
        value=re.sub(r'(?<=[a-z]\))(?=[A-Z])',' ',value)
        value=re.sub(r'(?<![A-Za-z])H2[0O](?![A-Za-z0-9])','H2O',value)
        if re.fullmatch(r'(?:P|B|Al|Fe|Si|Ti|Sn|Zn)C[I1][234]',value):
            # Uppercase I and lowercase l can be identical in sans serif.
            value=value[:-2]+'l'+value[-1]
            meta['review']=True
        if re.match(r'^Cul(?=\s*\(\s*\d+(?:\.\d+)?\s*mol\s*%)',value,re.I) and value.startswith('Cul'):
            value='CuI'+value[3:]
            meta['review']=True
        if 'MCI(' in value and 'M =' in ' '.join(v for v,m in readings) and '[' in value:
            value=value.replace('MCI(','MCl(')
            meta['review']=True
        if re.search(r'(?<![a-zA-Z])Ag2[0O](?!\d)',value):
            value=re.sub(r'(?<![a-zA-Z])Ag20(?!\d)','Ag2O',value)
            meta['review']=True
        if re.search(r'\bHCI\b(?=,|\s+in\s|\s*\()',value):
            value=re.sub(r'\bHCI\b','HCl',value)
            meta['review']=True
        # Lowercase ell and capital I are visually identical in some fonts.
        # Keep raw OCR and require review for ambiguous chloride formulae.
        value,changed=re.subn(r'(?<![A-Za-z])((?:Li|Cs|Na|K|In|Al|Sn|Mg|Zn|Cu|Fe|Ca|CO|SO|SO2)C)[I1](?=\d?\b|\))',r'\1l',value)
        if changed:meta['review']=True
        runs=label_runs(value,mask,typeset,short_label)
        if value=='*' or re.fullmatch(r'\[\d+(?:\.\d+){1,4}\]',value):
            runs=[(c,0) for c in value]
        if runs:
            # Ligand numbers follow L on the baseline. Common stoichiometric
            # groups are subscripted when enclosed by a full formula token.
            if meta.get('oxidation'):runs=[(c,0 if j<2 else 64) for j,c in enumerate(value)]
            final=''.join(c for c,_ in runs)
            for token in re.finditer(r'(?<![A-Za-z])(?:L[0-9]+|(?:Pd|Ni|Cu|Zn|Fe|Rh)\((?:dba|OAc|OTf|acac|COD|PPh3)\)\d|(?:K|Na)2S2O8|\[(?:[A-Z][a-z]?\d*)+\]\d*|B\(OH\)\d|\((?:OMe|TFA|Me|Ph|CH3)\)\d|TBAPF6|KHF2|Ag2O|NaBH4|Zn\(OAc\)2|Rh2\(esp\)2|Pd2dba3|(?:C|N|B|S|P|K|Na|H|Li|Cl|Br|F|O|Cu|Fe|Pd|Zn){1,3}\d(?:Cl|F|O|H|N|C|S)\d?|NH2|NO2|CF3|PF6|BF4|PPh[23]|H2O|PCl3|PBr3|Me3N|K3PO4)(?![A-Za-z])',final):
                for k in range(token.start(),token.end()):
                    if final[k].isdigit():runs[k]=(final[k],0 if final[token.start()]=='L' else 32)
            if re.fullmatch(r'R\d—(?:R\d|X|Y)',value):
                runs=[(c,64 if c.isdigit() else 0) for c in value]
            for suffix in re.finditer(r'H2O(?![a-zA-Z])',final):
                if suffix.start()==0 or final[suffix.start()-1] in '/: ,·' or final[:suffix.start()].islower():
                    runs[suffix.start()+1]=('2',32)
            # A multiplier immediately after a bracketed complex is a subscript.
            for q in re.finditer(r'\[[A-Za-z][A-Za-z0-9()]{1,25}\](\d{1,2})(?=\[|\s|$)',final):
                for k in range(q.start(1),q.end(1)):runs[k]=(final[k],32)
            for k in range(1,len(runs)-1):
                if runs[k-1][0]=='H' and runs[k][0]=='2' and runs[k+1][0]=='N':runs[k]=('2',32)
            if len(runs)==len(value):
                for token in re.finditer(r'(?<![A-Za-z])(?:\((?:COCl|CH3|PPh3)\)\d|(?:In|Al|Sn|Mg|Zn|Cu|Fe|Ca|SO2|SO)Cl\d|(?:P(?:Et|Ph|R)|(?:Me|Et|Ph)|NaN)\d)(?![A-Za-z])',value):
                    for k in range(token.start(),token.end()):
                        if value[k].isdigit():runs[k]=(value[k],32)
            runs=detail.runs_for(value,runs,mask)
            sheet.text(''.join(c for c,_ in runs),box,runs)
            record('text',box,value=unicode_text(runs),raw=raw_text,id=str(sheet.i),**meta)
        else:
            sheet.trace(mask,box);record('outline',box,reason='文字待核对')
    if not entries:raise ValueError('未找到可识别的图形')
    # Back-to-front draw order puts the editable markers above strokes.
    if disks:
        ids={e['id'] for e in entries if e['kind']=='placeholder'}
        for el in list(sheet.page):
            if el.get('id') in ids:
                sheet.page.remove(el);sheet.page.append(el)
    entries.sort(key=lambda e:(e['box'][1],e['box'][0]))
    if assist:
        try:assist.apply_scheme(frame,entries,sheet,tmp,options)
        except Exception:assist.error='反应图初稿无法提交'
    count=Counter(e['kind'] for e in entries)
    prefix=out/f'ChemScanQuill-{i+1:03}'
    dative=network.dative_marks(sheet,frame,entries)
    relation=link_step(sheet,entries) if not any("branch" in e or "bend" in e for e in entries) else None
    crossingCount=network.crossings(sheet.page.findall('fragment'))
    steps=network.multistep(sheet,entries)
    links.branch_targets(entries)
    if not relation:links.link(sheet,entries,steps)
    doc=ET.tostring(sheet.doc,encoding='utf-8',xml_declaration=True)
    ET.fromstring(doc)
    prefix.with_suffix('.cdxml').write_bytes(doc)
    prefix.with_suffix('.json').write_text(json.dumps(dict(width=w,height=h,objects=entries,step=relation,steps=steps,crossingCount=crossingCount,dativeBonds=dative),ensure_ascii=False,indent=2),encoding='utf8')
    # Keep a separate annotated source for manual verification.
    encoded=cv2.imencode('.png',preview)[1]
    encoded.tofile(prefix.with_suffix('.review.png'))
    text='\n'.join(e['value'] for e in entries if e['kind']=='text')
    prefix.with_suffix('.txt').write_text(text,encoding='utf-8-sig')
    encoded.tofile(job/f'{i}.out.png')
    arrows=count['arrow']+count['arc']
    symbols=len(entries)-count['placeholder']-count['highlight']-arrows-count['text']-count['outline']-count['molecule']-count['divider']-count['frame']
    symbols-=count['genericStructure']+count['metalLabel']+count['coordination']
    symbols-=count['graphCandidate']
    if assist:
        warning=assist.finish(out,[(prefix.with_suffix('.cdxml'),None,None)])+' '+warning
    if count['graphCandidate']:warning+=f" 候选连接图 {count['graphCandidate']}，需核对配位与键型"
    if dative:warning+=f" 推定配位键 {len(dative)}，请核对"
    if steps:warning+=f" 推定步骤 {len(steps)}，请核对"
    if count['genericStructure']:warning+=f" 通用基团结构 {count['genericStructure']}，请核对标签与键"
    if count['metalLabel']:warning+=f" 独立金属标记 {count['metalLabel']}，未连接配体"
    if count['coordination']:warning+=" 金属配位仅局部恢复，请核对"
    if any(o.get('reason','').startswith('Ar ') for o in entries):warning+=" Ar 占位符待核对"
    if count['placeholder']:warning+=f" 占位图形 {count['placeholder']}，请核对"
    if any(e.get('review') for e in entries if e['kind']=='text'):warning+=" 文字待核对"
    return (f"复核 · 分子 {count['molecule']}　箭头 {arrows}　符号 {symbols}　文字 {count['text']}　轮廓 {count['outline']}　"+warning).strip()

def single_glyph(mask):
    """Short labels such as O, N, C or compound numbers often evade line OCR."""
    from PIL import Image,ImageFont,ImageDraw
    import os
    h,w=mask.shape
    if h<9 or not .24<=w/h<=1.13:return ''
    if not hasattr(single_glyph,'cache'):
        cache=[]
        for family in ('arial.ttf','arialbd.ttf','times.ttf'):
            try:font=ImageFont.truetype(str(Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/family),60)
            except OSError:continue
            for letter in 'CONHPSBFIK0123456789':
                im=Image.new('L',(110,100))
                ImageDraw.Draw(im).text((5,3),letter,fill=255,font=font)
                g=np.array(im)
                x,y,a,b=get_box(g>100)
                cache.append((letter,a/b,cv2.resize(g[y:y+b,x:x+a],(24,28),interpolation=cv2.INTER_AREA)/255))
        single_glyph.cache=cache
    v=cv2.resize(mask.astype(np.float32),(24,28))
    dist={}
    for letter,ratio,g in single_glyph.cache:
        score=np.mean(abs(g-v))+.35*abs(w/h-ratio)
        dist[letter]=min(dist.get(letter,1),score)
    ranked=sorted(dist,key=dist.get)
    if len(ranked)>1 and dist[ranked[0]]<.205 and dist[ranked[1]]-dist[ranked[0]]>.024:return ranked[0]
    return ''

def link_step(sheet,entries):
    arrows=[e for e in entries if e['kind'] in ('arrow','arc')]
    if len(arrows)!=1 or arrows[0]['kind']!='arrow':return
    a=arrows[0]
    if a.get('both') or 'via' in a or a['style']!='Full':return
    start,end=map(np.array,[a['tail'],a['head']])
    length=np.linalg.norm(end-start)
    if length<1:return
    u=(end-start)/length
    v=np.array([-u[1],u[0]])
    sides=[[],[]];above=[];below=[]
    for e in entries:
        x,y,w,h=e['box']
        p=np.array([x+w/2,y+h/2])-start
        along,across=p@u,p@v
        if e['kind'] in ('genericStructure','graphCandidate'):return
        if e['kind']=='molecule':
            if 0<along<length or abs(across)>max(w,h)*.7+length*.3:return
            sides[int(along>=length)].extend(e['ids'])
        elif e['kind']=='text' and -.05*length<=along<=length*1.05 and abs(across)<.65*length:
            (above if across<0 else below).append(e['id'])
        elif e['kind']=='outline' and max(w,h)>.25*length:return
    if not all(sides):return
    attrs=dict(ReactionStepReactants=' '.join(sides[0]),ReactionStepProducts=' '.join(sides[1]),ReactionStepArrows=a['id'])
    if above:attrs['ReactionStepObjectsAboveArrow']=' '.join(above)
    if below:attrs['ReactionStepObjectsBelowArrow']=' '.join(below)
    ET.SubElement(ET.SubElement(sheet.page,'scheme',id=sheet.new()),'step',id=sheet.new(),**attrs)
    return attrs
