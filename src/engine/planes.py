"""Independent colour planes, curved shaft fitting and label geometry."""
import cv2
import numpy as np
import math
import re

def wide_hook(mask):
    # Work in the principal coordinate frame of the connected coloured stroke.
    p=np.column_stack(np.nonzero(mask))[:,::-1].astype(float)
    u=np.linalg.eigh(np.cov(p.T))[1][:,-1]
    v=np.array([-u[1],u[0]])
    t=p@u
    offset=t.min()
    length=np.ptp(t)
    if length<40:return
    t=(t-offset)/length
    g=p@v
    ix=np.minimum((20*t).astype(int),19)
    bins=[g[ix==j] for j in range(20)]
    if min(map(len,bins))<3:return
    low,high=np.array([(b.min(),b.max()) for b in bins]).T
    width=high-low
    core=np.median(width[6:14])
    if not .055*length<core<.21*length or np.ptp(width[6:14])>.39*core:return
    tip=int(width.argmax())
    if 5<=tip<=14 or width[tip]<1.43*core:return
    if max(width[:5] if tip>=15 else width[15:])>1.42*core:return
    if width[0 if tip<5 else 19]>.78*width[tip]:return
    f=(np.arange(20)+.5)/20
    use=(f>.29) if tip<5 else (f<.71)
    y=(high+low)/2
    poly=np.polyfit(f[use],y[use],2)
    if np.std(y[use]-np.polyval(poly,f[use]))>.11*core:return
    if abs(poly[0])>1.3*length:return
    centerline=np.polyval(poly,f[tip])
    wings=[high[tip]-centerline,centerline-low[tip]]
    if max(wings)<1.3*min(wings):return
    left=(wings[0]>wings[1])==(tip<5)
    def point(z):return (offset+length*z)*u+np.polyval(poly,z)*v
    a,b,c=point(0),point(1),point(.5)
    if tip<5:a,b=b,a
    if abs(poly[0])<.04*length:
        return dict(head=b,tail=a,style='HalfLeft' if left else 'HalfRight',stroke=float(core))
    origin=np.linalg.solve(2*np.stack([a-c,b-c]),[a@a-c@c,b@b-c@c])
    r=a-origin;s=b-origin
    theta=math.degrees(math.atan2(r[0]*s[1]-r[1]*s[0],r@s))
    return dict(head=b,tail=a,center=origin,sweep=theta,style='HalfLeft' if left else 'HalfRight',stroke=float(core))

def layers(frame,ink):
    h,s,v=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV).transpose(2,0,1)
    valid=(s>78)&(v>75)&(ink>0)
    if valid.sum()<250:return []
    labels=((h.astype(int)+9)%180)//18
    found=[]
    for tone,count in enumerate(np.bincount(labels[valid])):
        if count<240:continue
        n,l,st,_=cv2.connectedComponentsWithStats(((labels==tone)&valid).astype('uint8'))
        for i,(x,y,w,height,area) in enumerate(st[1:].tolist(),1):
            if min(w,height)<12 or area<200 or not .07<area/(w*height)<.63:continue
            local=l[y:y+height,x:x+w]==i
            curve=wide_hook(local)
            if curve is None:continue
            for key in ('head','tail','center'):
                if key in curve:curve[key]=(curve[key]+[x,y]).tolist()
            curve['rgb']=np.median(frame[y:y+height,x:x+w][local],axis=0)[::-1].astype(int).tolist()
            found.append(((x,y,w,height),curve,local))
    return found

def split_regions(regions,unit):
    """Split detached salts, brackets and neighboring captions before molecular inference."""
    for box,mask in regions:
        x,y,w,h=box
        if w<2*unit or h<1.5*unit:
            yield box,mask
            continue
        _,lab,st,_=cv2.connectedComponentsWithStats(mask.astype('uint8'))
        # Outer square brackets and equality glyphs can attach to a structure
        # through dilation, but are not bonds.
        skip=[]
        for k,(a,b,c,d,n) in enumerate(st[1:].tolist(),1):
            if d>3.6*unit and c<.68*unit and (a<.25*w or a+c>.75*w):
                sl=lab[b:b+d,a:a+c]==k
                if sl.sum(0).max()>.9*d and min(sl[:2].sum(),sl[-2:].sum())>=.78*c:skip.append(k)
        m=mask.copy()
        for k in skip:
            a,b,c,d,n=st[k].tolist()
            yield (x+a,y+b,c,d),lab[b:b+d,a:a+c]==k
            m[lab==k]=False
        gaps=np.flatnonzero(~m.any(0))
        cuts=[]
        for run in np.split(gaps,np.where(np.diff(gaps)!=1)[0]+1):
            if len(run)<.53*unit:continue
            p,q=int(run[0]),int(run[-1]+1)
            if p<unit or w-q<unit:continue
            spans=[cv2.boundingRect(a.astype('uint8'))[3] for a in [m[:,:p],m[:,q:]]]
            if max(spans)>2.15*unit and (min(spans)<1.84*unit or len(run)>.86*unit):cuts.append(q)
        for a,b in zip([0]+cuts,cuts+[w]):
            part=m[:,a:b]
            if not part.any():continue
            u,v,c,d=cv2.boundingRect(part.astype('uint8'))
            yield (x+a+u,y+v,c,d),part[v:v+d,u:u+c]

def label_runs(raw,mask,typeset,short_label):
    result=short_label(mask,raw)
    result=re.sub(r'(?<![A-Za-z0-9])((?:Na|K|Li)?H?C)0([23])\b',r'\1O\2',result)
    result=re.sub(r'(?<![a-zA-Z0-9])0(Me|Et|Ph)\b',r'O\1',result)
    result=re.sub(r'(?<![a-zA-Z])([A-Z][a-z]?\d*)C0([23])\b',r'\1CO\2',result)
    result=re.sub(r'(?<!\w)0([23])(?=,|\s|$)',r'O\1',result) if 'LED' in result else result
    runs=typeset(result,mask)
    if not runs:return []
    # Only style stoichiometric digits in an unambiguous formula token.
    # Keep numeric identifiers, temperatures, ratios and leading multipliers upright.
    token=''.join(c for c,_ in runs)
    for t in re.finditer(r'(?<![\w.])(?:[A-Z][a-z]?|\(|\)|\d){2,}(?!\w)',token):
        s=t.group()
        if not re.fullmatch(r'(?:KHCO3|LiHCO3|TBAPF6|NH4Cl|Na2SO4|Na2SO3|Na2S2O3|K2SO4|CaCO3|ZnCl2|AlCl3|FeCl3|FeCl2|CuCl2|CuBr2|H2O|D2O|O2|N2|H2|CO2|SO2|C[DFH]3|C[DFH]2Cl2|(?:Cs|Na|K|Li)2CO3|NaHCO3|(?:Na|Li)BH4|MgSO4|H2SO4|HClO4|H2O2|PPh3|Pd\(PPh3\)4|CH3CN|K3PO4|CaCl2|Et3N|CH3OH|Ag2O|B\(C6F5\)3)',s):continue
        for k in range(t.start()+1,t.end()):
            if token[k].isdigit() and runs[k][1]!=64:runs[k]=(token[k],32)
    # Charge signs must have superscript evidence and an adjacent chemical symbol.
    if token[-1] in '+-−' and len(token)>1 and re.fullmatch(r'(?:[A-Z][a-z]?\d*)+[+−-]',token):
        st=cv2.connectedComponentsWithStats(mask.astype('uint8'))[2][1:]
        if len(st)>1:
            x,y,w,h,area=max(st.tolist(),key=lambda r:r[0]+r[2])
            if y+h<.67*mask.shape[0] and w>=3:runs[-1]=(token[-1],64)
    return runs

from functools import lru_cache

# Match short formulas that line OCR frequently rejects when adjacent glyphs
# touch. Require both similar proportions and a separated best match.
@lru_cache(maxsize=1)
def formula_bank():
    from PIL import Image,ImageFont,ImageDraw
    import os
    from pathlib import Path
    entries=[]
    for face in ('arial.ttf','arialbd.ttf','times.ttf'):
        try:
            fonts=[ImageFont.truetype(str(Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/face),p) for p in (44,31)]
        except OSError:continue
        for formula in ('H2O D2O H2 O2 N2 CO2 SO2 HBr HCl NaCl KCl Cs2CO3 K2CO3 Na2CO3 Li2CO3 NaHCO3 NaOH KOH MeOH EtOH THF DMSO DMF K3PO4 H2SO4 H2O2 CH2Cl2 Et3N PPh3 CH3CN R1 R2 R3 R4 R5 R6 R7 R8 R9').split():
            img=Image.new('L',(310,90))
            draw=ImageDraw.Draw(img)
            x=1
            for ch in formula:
                font=fonts[int(ch.isdigit())]
                y=54+((-16 if formula[0]=='R' else 10) if ch.isdigit() else 0)
                draw.text((x,y),ch,font=font,fill=255,anchor='ls')
                x+=font.getlength(ch)
            patch=np.array(img.crop(img.getbbox()))
            entries.append((formula,patch.shape[1]/patch.shape[0],cv2.resize(patch,(96,36),interpolation=cv2.INTER_AREA).astype(np.float32)/255))
    return entries

def read_short(mask):
    from marks import digit
    h,w=mask.shape
    if h<8 or w>6*h:return ''
    st=cv2.connectedComponentsWithStats(mask.astype('uint8'))[2][1:]
    if 2<=len(st)<=3 and all(b>=.88*h and a<.86*h for x,y,a,b,n in st):
        nums=[digit(mask[y:y+b,x:x+a],'0123456789RCHOPlNSB',.19) for x,y,a,b,n in sorted(st.tolist())]
        if all(nums) and ''.join(nums).isdigit():return ''.join(nums)
    if w<.87*h or len(st)<2:return ''
    sample=cv2.resize(mask.astype('float32'),(96,36),interpolation=cv2.INTER_AREA)
    scores={}
    for text,ratio,ref in formula_bank():
        diff=abs(math.log(w/h/ratio))
        if diff>.22:continue
        score=float(abs(sample-ref).mean()+.28*diff)
        scores[text]=min(score,scores.get(text,1))
    rank=sorted(scores,key=scores.get)
    if rank and scores[rank[0]]<.23 and (len(rank)==1 or scores[rank[1]]-scores[rank[0]]>.024):
        return rank[0]
    return ''

def isolate(binary):
    """Remove only the connected strokes of closed frames and straight rules.
    A frame can enclose a whole drawing. Erasing its bounding box loses the panel.
    """
    ink=binary.copy()
    items=[]
    n,l,st,_=cv2.connectedComponentsWithStats(ink)
    for k,(x,y,w,h,area) in enumerate(st[1:].tolist(),1):
        if max(w,h)<36:continue
        m=l[y:y+h,x:x+w]==k
        turn=elbow_short(m)
        if turn:
            for key in ('tail','head','via'):turn[key]=[turn[key][0]+x,turn[key][1]+y]
            ink[y:y+h,x:x+w][m]=0
            items.append(('arrow',(x,y,w,h),turn))
            continue
        cap=callout(m)
        if cap:
            (a,b,c,d),arrows=cap
            # Keep the border and incoming strokes as a movable outline.
            residue=m.copy()
            for arrow in arrows:
                if len(arrows)==2:
                    before=arrow['head'][1]<b
                    rows=slice(None,b) if before else slice(b+d,None)
                    cols=slice(w//2,None) if arrow['head'][0]>w/2 else slice(None,w//2)
                    residue[rows,cols]=0
                else:residue[:,a+c:]=0
                for key in ('head','tail','center'):
                    if key in arrow:arrow[key]=(np.asarray(arrow[key])+[x,y]).tolist()
                points=np.array([arrow['head'],arrow['tail']])
                bounds=tuple(np.r_[points.min(0),np.ptp(points,axis=0)+1].astype(int).tolist())
                items.append(('arc' if 'center' in arrow else 'arrow',bounds,arrow))
            items.append(('linework',(x,y,w,h),dict(pixels=residue)))
            ink[y:y+h,x:x+w][m]=0
            continue
        if bracket(m):
            ink[y:y+h,x:x+w][m]=0
            items.append(('linework',(x,y,w,h),dict(pixels=m)))
            continue
        if min(w,h)>25 and area<.22*w*h:
            edge=(m[:3].any(0).mean(),m[-3:].any(0).mean(),m[:,:3].any(1).mean(),m[:,-3:].any(1).mean())
            if min(edge)>.9 and m[5:-5,5:-5].sum()<=.015*area:
                ink[y:y+h,x:x+w][m]=0
                items.append(('frame',(x,y,w,h),{}))
                continue
        if w>.55*binary.shape[1] and w>45*h and area>.82*w*h:
            items.append(('divider',(x,y,w,h),{}))
            ink[y:y+h,x:x+w][m]=0
            continue
        # A vertical bracket intersecting a shaft or text descending onto a line.
        if w<34 or h<3:continue
        rows=m.sum(1)
        if max(rows)<max(.52*w,32):continue
        core=np.flatnonzero(rows>=.95*max(rows))
        if np.ptp(core)>max(3,.08*h):continue
        if len(core)>.46*h:continue
        cy=int(round(core.mean()))
        xs=np.flatnonzero(m[cy])
        if not len(xs) or np.diff(xs).max(initial=0)>2:continue
        for side in (1,-1):
            tip=int(xs[-1] if side==1 else xs[0])
            if side==1 and tip!=w-1 or side==-1 and tip!=0:continue
            span=min(22,int(.4*len(xs)))
            bar=m[:,tip-np.arange(span)*side]
            heights=bar.sum(0)
            r=int(heights.argmax())
            if r<2 or r>=span-1 or heights[r]<len(core)+2 or heights[r]>span*1.35:continue
            if heights[0]>len(core)+1 or heights[-1]>len(core)+1:continue
            if np.count_nonzero(heights>len(core))<3:continue
            ends=np.flatnonzero(bar[:,r])
            if ends[-1]-ends[0]+1>heights[r]+1:continue
            if min(cy-ends[0],ends[-1]-cy)<1:continue
            if max(cy-ends[0],ends[-1]-cy)>2.8*min(cy-ends[0],ends[-1]-cy):continue
            if min(heights[r+1:],default=100)>len(core)+1:continue
            # Leave free arrows to the main classifier.
            if h<=heights[r]+1 and rows.max()>.95*w:continue
            tail=int(xs[0] if side==1 else xs[-1])
            vertical=m.sum(0)
            crosses=np.where(vertical>.72*h)[0]
            if len(crosses) and h>2*heights[r]:
                if (crosses.max()-crosses.min())>.15*w:continue
                tail=int(crosses.max()+1 if side==1 else crosses.min()-1)
            elif h>w*.28:continue
            if (tip-tail)*side<24:continue
            select=np.zeros_like(m)
            select[core,min(tail,tip):max(tail,tip)+1]=True
            select[:,tip-np.arange(r+2)*side]=True
            ink[y:y+h,x:x+w][select&m]=0
            items.append(('arrow',(min(tail,tip)+x,y+int(ends[0]),abs(tip-tail)+1,int(ends[-1]-ends[0])+1),
                          dict(head=[tip+x,cy+y],tail=[tail+x,cy+y],style='Full')))
            break
    return items,ink

def bracket(m):
    h,w=m.shape
    if h<28 or w<4 or h<4*w:return False
    spine=m.sum(0)
    if spine.max()<.94*h:return False
    left=np.argmax(spine)<w/2
    core=m[h//6:-h//6]
    if (core[:,w//2:] if left else core[:,:w//2]).any():return False
    return min(m[:3].any(0).sum(),m[-3:].any(0).sum())>.72*w

def elbow_short(m):
    h,w=m.shape
    if w<2*h or h<17 or m.mean()>.15:return
    rows=m.sum(1);cols=m.sum(0)
    i=int(rows.argmax());j=int(cols.argmax())
    if rows[i]<.9*w or cols[j]<.9*h or min(i,h-1-i)>2 or min(j,w-1-j)>.16*w:return
    down=i<h/2
    widths=(rows[::-1] if down else rows)[:h//2]
    k=int(widths.argmax())
    if k<2 or widths[k]<5 or widths[0]>.61*widths[k]:return
    xs=np.where((m[::-1] if down else m)[k])[0]
    if min(j-xs[0],xs[-1]-j)<1:return
    return dict(tail=[w-1 if j<w/2 else 0,i],via=[j,i],head=[j,h-1 if down else 0],style='Full')

def callout(m):
    # A rounded caption box can physically join two opposing flow arrows.
    h,w=m.shape
    if not (w>=48 and h>=23 and m.mean()<.23):return
    rows=np.where(m.sum(1)>.44*w)[0]
    if not len(rows):return
    top,bottom=map(int,(rows.min(),rows.max()))
    height=bottom-top+1
    if not 16<height<w*.7:return
    mid=m[top+height//3:bottom-height//3+1]
    columns=np.where(mid.mean(0)>.72)[0]
    if len(columns)<2:return
    a,b=int(columns[0]),int(columns[-1])
    if len(columns)>3 and b>.85*w:
        gap=int(np.diff(columns).argmax())
        if columns[gap+1]-columns[gap]>1.4*height:
            a,b=int(columns[gap]),int(columns[gap+1])
    if b-a<1.45*height or mid[:,a+5:b-4].any():return
    if min(m[top:top+4,a:b].any(0).mean(),m[bottom-3:bottom+1,a:b].any(0).mean())<.76:return
    arrows=[]
    if top>16 and h-bottom>16:
        for forward,part in [(False,m[:top]),(True,m[bottom+1:][::-1])]:
            r=part.shape[0]
            # Find the filled arrowhead by comparing the two extreme branches.
            outer=part[:max(7,r//3)]
            halves=[outer[:,:w//2],outer[:,w//2:]]
            masses=[int(v.sum()) for v in halves]
            if min(masses)<4 or max(masses)<1.34*min(masses):return
            side=int(masses[1]>masses[0])
            half=halves[side]
            if half.sum(1).max()<5:return
            def pos(i):
                z=np.where(part[i])[0]
                z=z[(z>=w/2)==bool(side)]
                return float(z.mean()) if len(z) else None
            pts=[(i,pos(i)) for i in range(r)]
            pts=[(i,j) for i,j in pts if j is not None]
            if len(pts)<.72*r:return
            u,v=zip(*pts)
            coef=np.polyfit(u,v,2)
            if np.std(np.polyval(coef,u)-v)>2.2:return
            def point(i):return np.array([float(np.polyval(coef,i)),float(h-1-i if forward else i)])
            head=point(u[0]);tail=point(r-1);z=point(r*.5)
            data=dict(head=head,tail=tail,style='Full')
            mat=2*np.stack([head-z,tail-z])
            if abs(np.linalg.det(mat))>r*r*.08:
                c=np.linalg.solve(mat,[head@head-z@z,tail@tail-z@z])
                p=tail-c;q=head-c
                data.update(center=c,sweep=math.degrees(math.atan2(p[0]*q[1]-p[1]*q[0],p@q)))
            arrows.append(data)
    elif a>w*.1 and b<w*.85:
        right=m[:,b+1:]
        cy=right.sum(1).argmax()
        if right[cy].mean()<.85 or right.sum(0).max()<6:return
        arrows=[dict(head=[w-1,int(cy)],tail=[b,int(cy)],style='Full')]
    else:return
    return (a,top,b-a+1,height),arrows
