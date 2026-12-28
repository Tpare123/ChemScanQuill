"""Recover only label-to-label strokes in failed metal regions."""
import cv2,numpy as np
from xml.etree import ElementTree as ET
from layout import center,METAL,DONOR
from tinytext import BASE,read

def recover(sheet,record,frame,box,mask,anchors):
    x,y,w,h=box
    seeds=[(b,name) for b,name,score,g in anchors if score>=.985 and x<=b[0]<x+w and y<=b[1]<y+h and b[3]>=9]
    if not seeds:return False
    H=float(np.median([b[3] for b,_ in seeds]))
    _,lab,st,_=cv2.connectedComponentsWithStats(mask.astype('uint8'))
    targets=[];crops=[]
    for i,(a,b,c,d,n) in enumerate(st[1:].tolist(),1):
        if not .72*H<=d<=1.24*H or not .45*d<c<1.15*d or n<.2*c*d:continue
        rect=(a+x,b+y,c,d)
        if not any(1.6*H<np.linalg.norm(center(rect)-center(r))<5.5*H for r,_ in seeds):continue
        targets.append((i,rect));crops.append(frame[y+b:y+b+d,x+a:x+a+c].min(2))
    if not targets:return False
    names=read(crops,BASE/'en5.onnx')
    try:extra=read(crops,BASE/'small6.onnx')
    except Exception:return False
    edges=[]
    for (i,rect),(atom,conf),(alias,s) in zip(targets,names,extra):
        if atom not in DONOR or alias!=atom or max(conf,s)<.97 or min(conf,s)<.5:continue
        for seed,metal in seeds:
            org=center(seed)-[x,y]
            dv=center(rect)-[x,y]-org;length=np.linalg.norm(dv)
            if not 1.7*H<length<5.5*H:continue
            u=dv/length
            sy,sx=np.nonzero(mask);px=sx-org[0];py=sy-org[1]
            along=px*u[0]+py*u[1];perp=abs(px*u[1]-py*u[0])
            mid=(along>.58*H)&(along<length-.55*H)&(perp<.27*H)
            if not mid.any():continue
            ids=np.unique(lab[sy[mid],sx[mid]])
            sx0,sy0,sw,sh=seed
            inside=np.unique(lab[sy0-y:sy0-y+sh,sx0-x:sx0-x+sw])
            ids=[k for k in ids if k and k!=i and k not in inside]
            if not ids:continue
            take=np.isin(lab[sy,sx],ids)
            if not take.any() or (perp[take]>.30*H).any() or min(along[take])<.45*H or max(along[take])>length-.39*H:continue
            if np.ptp(along[take])<.57*(length-H) or np.diff(sorted(along[take])).max(initial=0)>.35*H:continue
            display=None
            if 4<=len(ids)<=10:
                if np.std(st[ids,4])>.42*np.mean(st[ids,4]):continue
                display='Hash'
            elif len(ids)!=1:continue
            elif np.percentile(perp[take],95)>.16*H:
                signed=(px*u[1]-py*u[0])[take]
                bins=np.array_split(signed[np.argsort(along[take])],4)
                left,right=bins[0],bins[-1]
                if not len(left) or not len(right) or np.ptp(right)<1.5*np.ptp(left) or np.ptp(right)<.23*H:continue
                display='WedgeBegin'
            edges.append((seed,metal,rect,atom,ids,display))
    if len(edges)<2 or any(sum(e[0]==seed for e in edges)>6 for seed,_ in seeds):return False
    # Split disconnected metal centres. A shared donor is written once.
    if len({e[0] for e in edges})>1 and not any(sum(o[2]==e[2] for o in edges)>1 for e in edges):return False
    f=ET.SubElement(sheet.page,'fragment',id=sheet.new())
    keys={}
    def node(r,name):
        if r in keys:return keys[r]
        el=ET.SubElement(f,'n',id=sheet.new(),p=sheet.pt(*center(r)))
        if name=='M':el.attrib.update(NodeType='GenericNickname',GenericNickname='M')
        else:el.attrib.update(Element=str((METAL|DONOR)[name]),NumHydrogens='0')
        text=ET.SubElement(el,'t',id=sheet.new(),Justification='Center',LabelAlignment='Auto')
        ET.SubElement(text,'s',face='0',size=f'{1.24*r[3]*sheet.scale:.2f}',font='3').text=name
        a,b,c,d=r;mask[b-y:b-y+d,a-x:a-x+c]=0
        keys[r]=el.get('id')
        return keys[r]
    bonds=[]
    for seed,m,r,a,ids,style in edges:
        left=node(seed,m);right=node(r,a)
        edge=ET.SubElement(f,'b',id=sheet.new(),B=left,E=right,Order='1')
        if style:edge.set('Display',style)
        mask[np.isin(lab,ids)]=0
        bonds.append([m,a,style])
    record('coordination',box,id=f.get('id'),review=True,localBonds=bonds,reason='仅恢复可见局部连接，桥联、键型、楔线及配体待核对')
    return True
