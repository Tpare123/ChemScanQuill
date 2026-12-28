"""Independent text-region proposal pass. Only remove confirmed ink."""
import cv2, numpy as np,re,sys
from functools import lru_cache
from tinytext import BASE,read
@lru_cache(maxsize=1)
def detector():
    if str(BASE) not in sys.path:sys.path.insert(0,str(BASE))
    import onnxruntime as ort
    opt=ort.SessionOptions();opt.intra_op_num_threads=2
    opt.inter_op_num_threads=1;opt.enable_cpu_mem_arena=False;opt.enable_mem_pattern=False
    return ort.InferenceSession(str(BASE/'det6.onnx'),opt,providers=['CPUExecutionProvider'])

def detect(net,im):
 h,w=im.shape[:2]
 ratio=min(3.25,1280/max(h,w))
 new=[max(32,round(s*ratio/32)*32) for s in (w,h)]
 x=cv2.resize(im,tuple(new),interpolation=cv2.INTER_CUBIC)
 x=(x.astype('float32')/255-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
 y=net.run(None,{net.get_inputs()[0].name:x.transpose(2,0,1)[None]})[0][0,0]
 l,cc,stats,_=cv2.connectedComponentsWithStats((y>.3).astype('uint8'))
 boxes=[]
 for k,(a,b,c,d,n) in enumerate(stats[1:],1):
  if n<12 or y[b:b+d,a:a+c][cc[b:b+d,a:a+c]==k].mean()<.43:continue
  boxes.append([round(float(p)) for p in (a*w/y.shape[1],b*h/y.shape[0],c*w/y.shape[1],d*h/y.shape[0])])
 return boxes

def regions(frame,ink):
    det=detect(detector(),frame)
    H,W=ink.shape
    _,l,st,centers=cv2.connectedComponentsWithStats(ink)
    groups=[]
    for x,y,w,h in det:
        if h<2 or w<3:continue
        ids=np.unique(l[y:y+h,x:x+w])
        keep=set()
        for k in ids:
            if not k:continue
            u,v,a,b,n=st[k].tolist()
            if min(2.65*h,84)<b or a>max(w*1.4,2*h) or n<2:continue
            if v+b<y+.12*h or v>y+.94*h:continue
            keep.add(int(k))
        if not keep:continue
        for g in list(groups):
            if g & keep:keep.update(g);groups.remove(g)
        groups.append(keep)
    def rect(g):
        s=st[list(g)]
        x,y=s[:,:2].min(0);u,v=(s[:,:2]+s[:,2:4]).max(0)
        return tuple(map(int,(x,y,u-x,v-y)))
    # The detector sometimes gives separate boxes for the two letters of a metal.
    for g in list(groups):
        if g not in groups:continue
        x,y,w,h=rect(g)
        if w>1.15*h:continue
        for m in list(groups):
            if g is m:continue
            a,b,c,d=rect(m)
            if c>1.1*d or a<x+w-1 or a-x-w>.4*h or abs(y+h-b-d)>.28*h or not .56*h<=d<=1.2*h:continue
            g.update(m);groups.remove(m);break
    crops=[]
    for g in groups:
        x,y,w,h=rect(g)
        # Recover low detached punctuation within a detected line.
        for k in np.unique(l[y:y+h,x:x+w]):
            if not k or k in g:continue
            a,b,c,d,n=st[k]
            if x<=a and a+c<=x+w and y<=b and b+d<=y+h:g.add(int(k))
        crops.append(frame[y:y+h,x:x+w].min(2))
    vals=read(crops,BASE/'en5.onnx')
    return [(rect(g),v,s,g) for g,(v,s) in zip(groups,vals)],l

from xml.etree import ElementTree as ET
METAL={'Pd':46,'Pt':78,'Ni':28,'Ir':77,'Ru':44,'Rh':45,'Au':79,'Fe':26,'Cu':29,'Co':27}
DONOR={'P':15,'N':7,'O':8,'S':16,'Cl':17,'Br':35}
def center(box):
    x,y,w,h=box
    return np.array([x+w/2,y+h/2])

def coordination(frame,ink,l,rows):
    # Accept two independently read element labels only with evidence for
    # a coloured straight stroke joining both. Preserve other ink as linework.
    for box,name,conf,ids in rows:
        if name not in METAL or conf<.98:continue
        x,y,w,h=box
        if h<10:continue
        u=center(box)
        for label,atom,score,other in rows:
            if atom not in DONOR or score<.97 or not .75*h<label[3]<1.3*h:continue
            v=center(label);L=np.linalg.norm(v-u)
            if not 1.9*h<L<11*h:continue
            axis=(v-u)/L
            sat=frame.max(2)-frame.min(2)
            sy,sx=np.nonzero(sat>54)
            dx=sx-u[0];dy=sy-u[1]
            d=dx*axis[0]+dy*axis[1];off=abs(dx*axis[1]-dy*axis[0])
            use=(d>.54*h)&(d<L-.39*h)&(off<max(.17*h,2))
            if use.sum()<L*.5:continue
            along=d[use]
            if min(along)>1.35*h or max(along)<L-1.13*h:continue
            if len(np.unique(along.round()))<.61*L:continue
            if np.percentile(off[use],90)>.14*h:continue
            rgb=np.median(frame[sy[use],sx[use]],axis=0)
            if (np.linalg.norm(frame[sy[use],sx[use]]-rgb,axis=1)<108).mean()<.63:continue
            # Grow a connected neighbourhood without swallowing other panels.
            dil=cv2.dilate(ink,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(h|1,h|1)))
            _,groups,stats,_=cv2.connectedComponentsWithStats(dil)
            key=groups[round(u[1]),round(u[0])]
            if not key or key!=groups[round(v[1]),round(v[0])]:continue
            mask=(groups==key)&(ink>0)
            a,b,c,e=cv2.boundingRect(mask.astype('uint8'))
            if c>25*h or e>25*h or mask.sum()>26000:continue
            mask[np.isin(l,list(ids|other))]=False
            mask[sy[use],sx[use]]=False
            ink[groups==key]=0
            return [(box,name,label,atom,rgb[::-1].astype(int).tolist(),(a,b,c,e),
                     mask[b:b+e,a:a+c],frame[b:b+e,a:a+c])]
    return []

def color(sheet,rgb):
    ct=sheet.doc.find('colortable')
    i=str(len(ct)+2)
    ET.SubElement(ct,'color',**{k:f'{v/255:.5f}' for k,v in zip('rgb',rgb)})
    return i

def draw_complex(sheet,record,item):
    box,name,label,atom,rgb,roi,m,frame=item
    x,y,w,h=roi
    bright=frame.max(2)-frame.min(2)
    colored=m&(bright>46)
    for mask in (m&~colored,colored):
        if not mask.any():continue
        sheet.trace(mask,roi)
        if mask is colored:
            col=color(sheet,np.median(frame[mask],axis=0)[::-1])
            for part in sheet.page[-1].iter('graphic'):part.set('color',col)
    record('outline',roi,reason='配体与未确定的连接按图形保留')
    frag=ET.SubElement(sheet.page,'fragment',id=sheet.new())
    def node(sym,num,rect):
        n=ET.SubElement(frag,'n',id=sheet.new(),p=sheet.pt(*center(rect)),Element=str(num))
        t=ET.SubElement(n,'t',id=sheet.new(),Justification='Center',LabelAlignment='Auto')
        ET.SubElement(t,'s',font='3',size=f'{1.3*rect[3]*sheet.scale:.2f}',face='0').text=sym
        return n.get('id')
    a=node(name,METAL[name],box);b=node(atom,DONOR[atom],label)
    edge=ET.SubElement(frag,'b',id=sheet.new(),B=a,E=b,Order='1',color=color(sheet,rgb))
    record('coordination',roi,id=frag.get('id'),metal=name,donor=atom,atomBoxes=[box,label],
           bond=edge.get('id'),rgb=rgb,review=True,reason='仅按可见单线恢复局部连接，请核对键型、价态与配体')

def separate(frame,ink):
    # Keep unrelated small symbols and short labels with the molecular graph.
    rows,l=regions(frame,ink)
    from detail import improve
    rows=improve(rows,l,frame)
    metals=coordination(frame,ink,l,rows)
    chosen=[]
    for box,val,score,g in rows:
        x,y,w,h=box
        pair=r_pair(l,box,g,val)
        if not val or h<4 or (score<.87 and not pair):continue
        if '(' in val and val.count('(')!=val.count(')'):continue
        if pair:val=pair
        stars=val=='*' and score>=.985 and w<=1.5*h and min(w,h)>=4
        index=bool(re.fullmatch(r'\[\d+(?:\.\d+){1,4}\]',val))
        caption=bool(re.search(r'%|°|equiv|mol\b|\bwith\s*\d+|^\w\)|\d\s*(?:min|h|mg|g|mL|mmol)\b',val,re.I))
        if (re.search(r'=\s*(?:Cl|Br|H|F|Me|OMe|NO2|CF3)\b',val) and len(val)>=5 and w>=3*h):caption=True
        if re.search(r'\d:\d',val) and score>.94:caption=True
        charge=re.fullmatch(r'(Fe|Ni|Cu|Co|Ru|Sm)\d\+(?:\(OH\))?L[nm]?',val)
        if not (charge or pair or stars or index or (caption and w>=2.15*h) or
                (h<=11 and w>=3.25*h and score>=.93 and re.search(r'[,=()/ ]',val))):continue
        mask=np.isin(l[y:y+h,x:x+w],list(g))
        part=ink[y:y+h,x:x+w]
        if part[mask].mean()<.97:continue
        if not stars and len(g)<3:continue
        if not stars and np.any((part>0)&~mask):continue
        chosen.append((box,mask,frame[y:y+h,x:x+w].min(2),val,score))
        part[mask]=0
    variable=any(re.match(r'^M\s*=\s*[A-Z][a-z]',v) for b,v,s,g in rows)
    return chosen,metals,[o for o in rows if (o[1] in METAL or variable and o[1]=='M') and o[2]>=.985]

def split_panels(ink):
    # Multi-panel plates frequently connect reaction arrows, frames and
    # dividers into one component. Split only with repeated long axes.
    H,W=ink.shape
    if min(H,W)<200:return []
    def axes(vertical):
        size=max(27,round((H if vertical else W)*.05))|1
        m=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((size,1) if vertical else (1,size),np.uint8))
        return cv2.connectedComponentsWithStats(m)[2][1:,:4].tolist()
    vs=axes(True)
    if len(vs)<3 or max(b[3] for b in vs)<.57*H:return []
    hs=axes(False)
    if len(hs)<6:return []
    items=[]
    for x,y,w,h in hs:
        if h>3 or w<28 or w>.42*W:continue
        r=max(4,h+3);a=max(0,y-r);b=min(H,y+h+r)
        mask=ink[a:b,x:x+w]
        widths=mask.sum(0)
        end=max(7,min(12,w//4))
        if np.percentile(widths[end:-end],20)>2:continue
        def tip(arr):
            return arr[0]<=2 and arr.max()>=3 and arr.max()<=7 and (arr>=3).sum()>=2 and arr[-2:].min()<=2
        left,right=tip(widths[:end]),tip(widths[:-end-1:-1])
        if left==right:continue
        pos=x if left else x+w-1
        m=mask[:,:end] if left else mask[:,-end:]
        if not m[:y-a].sum() or not m[y-a+h:].sum():continue
        if np.any(m[0]) or np.any(m[-1]):continue
        cy=y+(h-1)/2
        other=x+w-1 if left else x
        obj=dict(head=[pos,cy],tail=[other,cy],style='Full')
        items.append(('arrow',(x,a,w,b-a),obj))
        ink[y:y+h,x:x+w]=0
        m[:]=0
    for x,y,w,h in vs+hs:
        if min(w,h)>4 or (h<H*.48 and w<W*.38):continue
        ink[y:y+h,x:x+w]=0
        items.append(('divider',(x,y,w,h),{}))
    return items

def r_pair(l,box,ids,value):
    # The thin horizontal bond is often removed by OCR or read as a dash.
    x,y,w,h=box
    if h<12 or not value.startswith('R') or not 3<w/h<6:return
    parts=sorted(cv2.boundingRect((l[y:y+h,x:x+w]==k).astype('uint8')) for k in ids)
    if len(parts) not in (4,5):return
    first,num,bond,last,*extra=parts
    if bond[2]<1.35*h or bond[3]>.21*h or first[3]<.7*h or last[3]<.7*h:return
    def exponent(z):
        if z[1]+z[3]>.67*h or not .4*h<=z[3]<=.66*h:return
        if z[2]<.52*z[3]:return '1'
    if exponent(num)!='1':return
    right=''.join(c for c in value if c.isalnum())[2:]
    if extra and right=='R2' and extra[0][1]+extra[0][3]<.7*h:return 'R1—R2'
    if not extra and right in ('X','Y','Cl','Br'):return 'R1—'+right

def nickname_graph(sheet,mol,box):
    """Export a connected 2D graph containing explicit terminal group names.
    Fail closed on stereo, ambiguous aliases, radicals and unsupported orders.
    """
    from rdkit import Chem
    m=Chem.Mol(mol)
    if not m.GetNumConformers() or len(Chem.GetMolFrags(m))!=1:return
    if any(b.GetStereo()!=Chem.BondStereo.STEREONONE or b.GetBondDir()!=Chem.BondDir.NONE for b in m.GetBonds()):return
    labels={}
    for atom in m.GetAtoms():
        if atom.GetChiralTag()!=Chem.ChiralType.CHI_UNSPECIFIED:return
        if atom.GetNumRadicalElectrons() or atom.GetIsotope() or atom.GetAtomicNum()==1:return
        if not atom.GetAtomicNum():
            label=Chem.GetAtomAlias(atom)
            if not label and atom.HasProp('dummyLabel'):label=atom.GetProp('dummyLabel')
            if not label or atom.GetDegree()!=1:return
            if not re.fullmatch(r"(?:R(?:[0-9]{1,2}|['′]{1,3}|[a-z])?|[XYZ]|Ar\d?|Het|Hal|EWG|EDG|PG|LG|Bpin|Mes|PMP|Ph|Boc|Bn|Ts|Ac|Tf|TBS|TMS)",label):return
            labels[atom.GetIdx()]=label
    if not labels:return
    Chem.Kekulize(m,clearAromaticFlags=True)
    if any(b.GetBondTypeAsDouble() not in (1,2,3) for b in m.GetBonds()):return
    x,y,w,h=box
    coords=m.GetConformer().GetPositions()[:,:2]*[1,-1]
    if not np.isfinite(coords).all():return
    span=np.ptp(coords,axis=0)
    scale=min(w/max(.1,span[0]),h/max(.1,span[1]))
    pts=(coords-(coords.min(0)+coords.max(0))/2)*scale+[x+w/2,y+h/2]
    bonds=[(b.GetBeginAtomIdx(),b.GetEndAtomIdx(),int(b.GetBondTypeAsDouble())) for b in m.GetBonds()]
    distances=np.array([np.linalg.norm(pts[a]-pts[b]) for a,b,k in bonds])*sheet.scale
    if distances.min()<3 or distances.max()>3.3*np.median(distances):return
    size=float(np.clip(np.median(distances)*.43,5,14))
    frag=ET.Element('fragment',id=sheet.new())
    ids=[]
    for i,atom in enumerate(m.GetAtoms()):
        nid=sheet.new();ids.append(nid)
        n=ET.SubElement(frag,'n',id=nid,p=sheet.pt(*pts[i]))
        if i in labels:
            n.attrib.update(NodeType='GenericNickname',GenericNickname=labels[i])
            t=ET.SubElement(n,'t',id=sheet.new(),Justification='Center')
            ET.SubElement(t,'s',font='3',size=f'{size:.2f}',face='0').text=labels[i]
        else:
            n.set('Element',str(atom.GetAtomicNum()))
            if atom.GetFormalCharge():n.set('Charge',str(atom.GetFormalCharge()))
            if atom.GetAtomicNum()!=6:n.set('NumHydrogens',str(atom.GetTotalNumHs()))
    for a,b,k in bonds:
        ET.SubElement(frag,'b',id=sheet.new(),B=ids[a],E=ids[b],Order=str(k))
    sheet.page.append(frag)
    return frag.get('id'),list(labels.values())

def metal_labels(rows,box,mask):
    x,y,w,h=box
    for rect,v,s,ids in rows:
        a,b,c,d=rect
        if v not in METAL or s<.985 or not (x<=a and y<=b and a+c<=x+w and b+d<=y+h):continue
        if (len(ids)!=2 and not (len(ids)==1 and s>=.997 and d>=9)) or c<d or c>2.4*d or d<7:continue
        part=mask[b-y:b-y+d,a-x:a-x+c]
        if part.sum()<.18*d*c:continue
        yield rect,v,s
def isolated_center(sheet,record,rect,name,score):
    frag=ET.SubElement(sheet.page,'fragment',id=sheet.new())
    n=ET.SubElement(frag,'n',id=sheet.new(),p=sheet.pt(*center(rect)),Element=str(METAL[name]),NumHydrogens='0')
    t=ET.SubElement(n,'t',id=sheet.new(),Justification='Center')
    ET.SubElement(t,'s',font='3',size=f'{1.3*rect[3]*sheet.scale:.2f}',face='0').text=name
    record('metalLabel',rect,metal=name,id=n.get('id'),review=True,neuralScore=score,
           reason='独立金属标记，尚未连接配体，请核对')
