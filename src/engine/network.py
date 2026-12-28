"""Recover incomplete scheme fragments from point and sequence predictions."""
import cv2, numpy as np, re
from xml.etree import ElementTree as ET
from layout import METAL,center
from rdkit import Chem

class Capture:
    def __init__(self,model):
        self.model=model
        self.first=None
    def predict_image(self,*a,**kw):
        r=self.model.predict_image(*a,**kw)
        if self.first is None:self.first=r
        return r
    def __getattr__(self,name):return getattr(self.model,name)

def cross(p,q,r,s):
    # Interior intersections only. A junction is an explicit shared node.
    u=q-p;v=s-r;d=r-p
    det=u[0]*v[1]-u[1]*v[0]
    if abs(det)<1.e-5:return False
    t=(d[0]*v[1]-d[1]*v[0])/det
    h=(d[0]*u[1]-d[1]*u[0])/det
    return .1<t<.9 and .1<h<.9

def crossings(parts):
    n=0
    for f in parts:
        nodes={a.get('id'):np.fromstring(a.get('p'),sep=' ')[:2] for a in f.findall('n') if a.get('p')}
        edges=[b for b in f.findall('b') if b.get('B') in nodes and b.get('E') in nodes and b.get('id')]
        if len(edges)>200:continue
        for j,b in enumerate(edges):
            if b.get('CrossingBonds'):continue
            back=[]
            for a in edges[:j]:
                if cross(*(nodes[e.get(k)] for e in (b,a) for k in ('B','E'))):
                    back.append(a.get('id'))
            if back:
                b.set('CrossingBonds',' '.join(back));n+=len(back)
    return n

def validate(im,raw,anchors,box):
    if not raw or not 3<=len(raw['atoms'])<=90:return
    atoms=raw['atoms']
    names=[str(a['atom_symbol']).strip('[]') for a in atoms]
    if not anchors and not any(re.fullmatch(r"R[0-9']*|X|Y|Ar[0-9]*|Mes|Bpin|Boc|Bn|BuO|OBu|tBu|PPh[23]|PMP|LG|OTf|Ph|Ac",a) for a in names):return
    if any(a.get('confidence',0)<.23 for a in atoms):return
    h,w=im.shape[:2]
    pts=np.array([[a['x']*(w-1),a['y']*(h-1)] for a in atoms])
    bonds=[]
    for b in raw['bonds']:
        i,j=map(int,b['endpoint_atoms'])
        order={'single':1,'double':2,'triple':3}.get(b['bond_type'])
        if not order or i==j or min(i,j)<0 or max(i,j)>=len(atoms):return
        bonds.append((i,j,order))
    if len(bonds)<len(atoms)-1:return
    deg=np.zeros(len(atoms),int)
    val=deg.copy()
    links=[set() for i in atoms]
    for i,j,o in bonds:
        if j in links[i]:return
        deg[i]+=1;deg[j]+=1;val[i]+=o;val[j]+=o
        links[i].add(j);links[j].add(i)
    reached={0}
    for _ in atoms:reached.update([j for i in reached for j in links[i]])
    if len(reached)!=len(atoms):return
    dist=np.array([np.linalg.norm(pts[i]-pts[j]) for i,j,o in bonds])
    L=float(np.median(dist))
    if L<7 or dist.min()<.38*L or dist.max()>2.25*L:return
    from pointnet import peaks
    points,scores=peaks(im,384)
    # An isolated thin raised numeral next to Ar is a substituent index.
    # Never infer an index from an apparent formal charge alone.
    ar_ids=[i for i,n in enumerate(names) if n in ('Ar','Ar+','Ar+1','Ar1') and deg[i]==1]
    confirmed=set()
    if ar_ids:
        cc=cv2.connectedComponentsWithStats((im.min(2)<190).astype('uint8'))[2][1:]
        for i in ar_ids:
            for x,y,a,b,_ in cc.tolist():
                u,v=pts[i]
                if not (.22*L<x-u<.65*L and .14*L<v-y<.55*L and .27*L<b<.50*L and a<.54*b):continue
                if not any(abs(xx-u)<.46*L and yy>=y+1 and yy+d>y+b and .43*L<d<.8*L
                           for xx,yy,c,d,_ in cc.tolist()):continue
                names[i]='Ar1'
                confirmed.add(i)
                break
    strong=scores>.32
    for i in confirmed:
        strong|=(scores>.12)&(np.linalg.norm(points-pts[i],axis=1)<.24*L)
    good=points[strong]
    if not len(good):return
    # Some decoders normalize to extremal nuclei, not to the padded raster.
    if len(good)==len(pts) and np.ptp(pts,axis=0).min()>L:
        ratio=np.ptp(good,axis=0)/np.ptp(pts,axis=0)
        if np.all((ratio>.64)&(ratio<1.28)):
            candidate=(pts-pts.min(0))*ratio+good.min(0)
            err=lambda q:np.linalg.norm(q[:,None]-good,axis=2).min(1)
            if err(candidate).max()<.27*L and err(candidate).mean()<.64*err(pts).mean():
                pts=candidate
    D=np.linalg.norm(pts[:,None]-good,axis=2)
    match=D.argmin(1)
    agree=D.min(1)<max(3.4,.36*L)
    ratio=agree.mean()
    if ratio<.89 or len(set(match[agree]))!=agree.sum() or len(good)>len(pts)*1.24:return
    origin=np.array(box[:2])-5
    for rect,name,confidence in anchors:
        pos=center(rect)-origin
        j=np.linalg.norm(pts-pos,axis=1).argmin()
        if np.linalg.norm(pts[j]-pos)>.48*L or not agree[j]:return
        if names[j]!=name and names[j] not in METAL:return
        names[j]=name
    if sum(a in METAL for a in names)!=len(anchors):return
    for i,n in enumerate(names):
        if n in METAL:
            if not 1<=deg[i]<=6:return
        elif n in ('C','N','O','P','S','B','F','I','Br','Cl','Si'):
            if n=='C' and val[i]>4 or n in ('F','I','Cl','Br') and val[i]>1 or n=='O' and val[i]>2:return
            if n=='N' and val[i]>3 and not (val[i]==4 and any(names[k] in METAL for k in links[i])):return
        elif deg[i]>1 or not re.fullmatch(r"R[0-9']*|X|Y|Ar[0-9]*|Mes|Bpin|Boc|Bn|BuO|OBu|tBu|PPh[23]|PMP|LG|OTf|Ph|Ac|Me|OMe|CN|NC|NH2|OH|Tf|CF3|NO2|CO2Me|OEt|Et",n):return
    return pts+origin,names,bonds,L,float(ratio)

def write(sheet,data):
    pts,names,bonds,L,support=data
    f=ET.Element('fragment',id=sheet.new())
    ids=[]
    size=f'{np.clip(.52*L*sheet.scale,5,17):.2f}'
    aliases=[]
    for pos,name in zip(pts,names):
        nid=sheet.new();ids.append(nid)
        node=ET.SubElement(f,'n',id=nid,p=sheet.pt(*pos))
        if name in METAL or name in ('C','N','O','P','S','B','F','I','Br','Cl','Si'):
            node.set('Element',str(Chem.GetPeriodicTable().GetAtomicNumber(name)))
            if name in METAL:node.set('NumHydrogens','0')
        else:
            node.attrib.update(NodeType='GenericNickname',GenericNickname=name)
            aliases.append(name)
        if name!='C':
            t=ET.SubElement(node,'t',id=sheet.new(),Justification='Center')
            if re.fullmatch(r'(?:Ar|R)\d+',name):
                parts=re.split(r'(\d+)',name)
                for value,face in zip(parts,('0','64')):
                    ET.SubElement(t,'s',font='3',size=size,face=face).text=value
            else:ET.SubElement(t,'s',font='3',size=size,face='0').text=name
    for a,b,order in bonds:
        ET.SubElement(f,'b',id=sheet.new(),B=ids[a],E=ids[b],Order=str(order))
    sheet.page.append(f)
    return dict(id=f.get('id'),review=True,labels=aliases,metal=[n for n in names if n in METAL],
                atoms=len(names),bonds=len(bonds),pointAgreement=round(support,3),
                note='原子位置经 MolGrapher 比对，基团、键型和配位关系需复核')

def multistep(sheet,entries):
    arrows=[o for o in entries if o['kind']=='arrow' and o.get('style')=='Full' and not o.get('both') and 'via' not in o and 'branch' not in o and 'bend' not in o]
    if len(arrows)<2:return []
    structures=[o for o in entries if o['kind'] in ('molecule','genericStructure','graphCandidate')]
    def nearest(p,u):
        options=[]
        for o in structures:
            x,y,w,h=o['box']
            delta=np.array([x+w/2,y+h/2])-p
            extent=np.array([w,h])/2
            along=u@delta
            if along<0 or along-abs(u)@extent>max(1.4*max(w,h),40):continue
            v=np.array([-u[1],u[0]])
            perp=abs(v@delta)
            if perp>abs(v)@extent+.12*max(w,h):continue
            gap=np.linalg.norm(np.maximum(abs(delta)-extent,0))
            options.append((gap+.25*perp,o))
        options.sort(key=lambda t:t[0])
        if not options or (len(options)>1 and options[1][0]-options[0][0]<6):return
        return options[0][1]
    def group(p,u):
        # A centred plus between two structures can align with the
        # shaft more closely than either reactant (stacked layout).
        if abs(u[0])>.98:
            pairs=[]
            for mark in entries:
                if mark['kind']!='Plus':continue
                x,y,w,h=mark['box']
                m=np.array([x+w/2,y+h/2])
                if abs(m[1]-p[1])>max(4,h) or (m-p)@u<2*w:continue
                pair=[]
                for sign in (-1,1):
                    obj=nearest(m,np.array([0,sign]))
                    if obj is None:break
                    a,b,c,d=obj['box']
                    if not a<m[0]<a+c or (a+c/2-p[0])*u[0]<c/2:break
                    gap=sign*(b+d/2-m[1])-d/2
                    if not .4*h<=gap<=max(3*h,.5*d) or abs(m[0]-p[0])>1.6*c:break
                    pair.append(obj)
                if len(pair)==2:pairs.append(pair)
            if len(pairs)==1:
                direct=nearest(p,u)
                if direct is None or direct in pairs[0]:return pairs[0]
        obj=nearest(p,u)
        return [obj] if obj else []
    def ids(items):
        return ' '.join(i for obj in items for i in (obj.get('ids') or [obj['id']]))
    scheme=None;links=[]
    for a in arrows:
        p=np.array(a['tail'],float);q=np.array(a['head'],float)
        length=np.linalg.norm(q-p)
        if length<26:continue
        u=(q-p)/length
        left,right=group(p,-u),group(q,u)
        if not left or not right or any(obj in right for obj in left):continue
        
        attrs=dict(ReactionStepReactants=ids(left),ReactionStepProducts=ids(right),ReactionStepArrows=a['id'])
        if any(l['ReactionStepReactants']==ids(left) and l['ReactionStepProducts']==ids(right) for l in links):continue
        if scheme is None:scheme=ET.SubElement(sheet.page,'scheme',id=sheet.new())
        ET.SubElement(scheme,'step',id=sheet.new(),**attrs)
        links.append(attrs)
    return links

def slim_arrows(ink):
    """Separate a long shaft touching another stroke, with a tapered head."""
    result=[]
    for vertical in (False,True):
        view=ink.T if vertical else ink
        if min(view.shape)<100:continue
        span=max(60,int(view.shape[1]*.12))|1
        rows=cv2.morphologyEx(view,cv2.MORPH_OPEN,np.ones((1,span),'uint8'))
        for x,y,w,h in cv2.connectedComponentsWithStats(rows)[2][1:,:4].tolist():
            if h>3 or y<8 or y+h+8>len(view):continue
            band=view[y-7:y+h+7,x:x+w]
            if np.median(band.sum(0))>h+1:continue
            if band[:,20:-20].sum()<(w-40)*h+6:continue
            def tip(m):
                a=m.sum(0);j=int(a[:16].argmax())
                return (5<=j<=15 and a[j]>=max(5,h+3) and a[j]<12 and a[0]<=h+1 and
                        a[j+2:].max()<=h+1 and (np.diff(a[:j+1].astype(int))>=0).mean()>.82
                        and m[:7,j].sum() and m[7+h:,j].sum())
            left,right=bool(tip(band[:,:19])),bool(tip(band[:,:-20:-1]))
            if left==right:continue
            cy=y+(h-1)/2
            head=x if left else x+w-1
            tail=x+w-1 if left else x
            coord=lambda i: [cy,i] if vertical else [i,cy]
            box=(y-7,x,h+14,w) if vertical else (x,y-7,w,h+14)
            result.append(('arrow',box,dict(head=coord(head),tail=coord(tail),style='Full')))
            overlap=(band[:7].any(0)&band[7+h:].any(0)).astype('uint8')
            overlap=cv2.dilate(overlap[None],np.ones((1,3),'uint8'))[0]
            band[7:7+h,:]*=overlap
            if left:band[:,:17]=0
            else:band[:,-17:]=0
    return result

def dative_marks(sheet,frame,entries):
    """Only change a metal bond if a narrow ink shaft ends at its acceptor."""
    done=[]
    for row in entries:
        if row['kind'] not in ('genericStructure','graphCandidate'):continue
        f=sheet.page.find("./fragment[@id='%s']"%row['id'])
        if f is None:continue
        nodes={a.get('id'):a for a in f.findall('n')}
        for b in f.findall('b'):
            a,c=b.get('B'),b.get('E')
            if b.get('Order')!='1':continue
            if nodes[a].get('Element') in ('46','79','78','28','77','44','45','29'):a,c=c,a
            if nodes[c].get('Element') not in ('46','79','78','28','77','44','45','29'):continue
            def pos(i):return (np.fromstring(nodes[i].get('p'),sep=' ')[:2]-30)/sheet.scale
            start,end=pos(a),pos(c)
            delta=end-start
            if abs(delta[1])<22 or abs(delta[0])>.22*abs(delta[1]):continue
            x,y,w,h=row['box']
            # Examine the ink in the original image, not the normalized bond layout.
            im=frame[y:y+h,x:x+w].min(2)<160
            dx=int(round((start[0]+end[0])/2-x))
            direction=1 if delta[1]>0 else -1
            if dx<10 or dx+10>=w:continue
            band=im[:,dx-10:dx+11][::direction]
            mid=(start[1]+end[1])/2-y
            mid=mid if direction==1 else h-1-mid
            for j in range(max(10,round(mid)-14),min(h-16,round(mid)+14)):
                top=band[j-9:j]
                line=top.sum(0)
                k=int(line.argmax())
                if line[k]<8 or k<5 or k>15:continue
                sample=band[j:j+13,k-5:k+6]
                widths=sample.sum(1)
                if (not 6<=widths[0]<=10 or widths[-1]>3 or widths[:6].min()<4 or
                    (np.diff(widths.astype(int))<=0).mean()<.84 or top.sum()>27 or
                    not (sample[0,:5].any() and sample[0,6:].any())):continue
                b.attrib.update(B=a,E=c,Order='dative')
                done.append(b.get('id'))
                row['review']=True
                break
    return done

def trim_brackets(objects,anchors,ink):
    # Oblique repeat-unit brackets can resemble two opposing half arrows.
    marked=[]
    for idx,(kind,b,d) in enumerate(objects):
        if kind!='arrow' or not d.get('both') or d.get('style')=='Full':continue
        x,y,w,h=b
        if not .65<w/h<1.55 or abs(d['tail'][0]-d['head'][0])<.6*w:continue
        for rect,m,score,_ in anchors:
            u,v=center(rect)
            if min(abs(x-u),abs(x+w-u))<.48*w and y<v<y+h:
                marked.append(b)
                objects[idx]=('linework',b,dict(pixels=ink[y:y+h,x:x+w].astype(bool)))
                break
    return marked

def bracket_graph(im,raw,anchors,box,brackets):
    # Collapse repeated decoder loops. Discard the near-metal stub at a
    # repeat bracket, but retain the bracket and open line ends as graphics.
    if not raw or len(anchors)!=1 or not brackets:return
    rect,m,_=anchors[0]
    origin=np.array(box[:2])-5
    h,w=im.shape[:2];ink=im.min(2)<190
    pivot=center(rect)-origin
    bracket=next((b for b in brackets if np.linalg.norm(center(b)-center(rect))<b[2]),None)
    if bracket is None:return
    stubs=[];points=[];atoms=[];mapping={}
    for j,a in enumerate(raw['atoms']):
        point=np.array([a['x']*(w-1),a['y']*(h-1)])
        dup=next((k for k,p in enumerate(points) if np.linalg.norm(p-point)<2.3 and atoms[k]['atom_symbol']==a['atom_symbol']),None)
        if dup is not None:mapping[j]=dup;continue
        mapping[j]=len(atoms)
        atoms.append(a);points.append(point)
    edges={}
    for b in raw['bonds']:
        i,j=sorted(mapping[k] for k in b['endpoint_atoms'])
        if i==j:return
        edges[i,j]=dict(b,endpoint_atoms=(i,j))
    metal=[i for i,a in enumerate(atoms) if a['atom_symbol'].strip('[]')==m]
    if len(metal)!=1:return
    mi=metal[0]
    remove=set()
    for k,p in enumerate(points):
        if atoms[k]['atom_symbol']!='C':continue
        links=[i+j-k for i,j in edges if k in (i,j)]
        if len(links)!=1:continue
        v=links[0];sym=atoms[v]['atom_symbol'].strip('[]')
        if sym not in (m,'Cl','O','Br','N'):continue
        x,y,bw,bh=bracket
        px,py=p+origin
        if sym==m and not (x-3<px<x+bw+3 and y-3<py<y+bh+3):
            # A decoder can place a carbon inside the gap of a printed Pd–N bond.
            continue
        if not (x-4<px<x+bw+4 and y-4<py<y+bh+4):continue
        remove.add(k);stubs.append((points[v],p))
    for k,p in enumerate(points):
        if k in remove or atoms[k]['atom_symbol']!='C':continue
        adj=[i+j-k for i,j in edges if k in (i,j)]
        if len(adj) not in (1,2):continue
        for j,q in enumerate(points):
            if atoms[j]['atom_symbol']!='N':continue
            axis=q-pivot
            t=((p-pivot)@axis)/max(1,axis@axis)
            if not .24<t<.75 or np.linalg.norm(p-pivot-t*axis)>2.8:continue
            if not set(adj).issubset([j,mi]):continue
            mid=np.rint(p).astype(int)
            if not ink[mid[1]-2:mid[1]+3,mid[0]-2:mid[0]+3].any():continue
            remove.add(k)
            edges[tuple(sorted((j,mi)))]=dict(endpoint_atoms=[j,mi],bond_type='single')
            break
    ids={j:k for k,j in enumerate(i for i in range(len(atoms)) if i not in remove)}
    merged=dict(atoms=[atoms[j] for j in ids],bonds=[dict(b,endpoint_atoms=[ids[i],ids[j]]) for (i,j),b in edges.items() if i in ids and j in ids])
    data=validate(im,merged,anchors,box)
    if data:return data,stubs

def render_stubs(sheet,stubs,box):
    for a,b in stubs:
        delta=b-a
        if np.linalg.norm(delta)<8:continue
        offset=np.array(box[:2])-5
        ET.SubElement(sheet.page,'graphic',id=sheet.new(),GraphicType='Line',
                      BoundingBox=sheet.pt(*(offset+b))+' '+sheet.pt(*(offset+a+.4*delta)))
