"""Conservative recovery of paired metal centres with visible single-line bridges."""
import re,cv2,numpy as np
from xml.etree import ElementTree as ET
from tinytext import BASE,read
from layout import center,METAL,DONOR

def locate(frame,ink):
    _,labels,st,_=cv2.connectedComponentsWithStats(ink)
    diagonals=[]
    for i,(x,y,w,h,n) in enumerate(st[1:].tolist(),1):
        if not 8<=h<=90 or not .6*h<w<1.6*h or n>.36*w*h:continue
        u,v=np.nonzero(labels[y:y+h,x:x+w]==i)
        corr=np.corrcoef(u,v)[0,1]
        if abs(corr)>.966:diagonals.append(i)
    if len(diagonals)<4:return []
    H=np.median(st[diagonals,3])
    candidates=[i for i,(_,_,w,h,n) in enumerate(st.tolist()) if i and i not in diagonals and .45*H<h<1.85*H and w<1.75*H and n>.07*H**2]
    if not candidates or len(candidates)>450:return []
    # Horizontally merge neighbouring glyphs, leaving diagonal bonds out.
    selected=np.isin(labels,candidates).astype('uint8')
    _,chunks=cv2.connectedComponents(cv2.dilate(selected,np.ones((1,max(3,int(.36*H))|1),'uint8')))
    groups={}
    for i in candidates:
        x,y,w,h=st[i,:4]
        code=chunks[y:y+h,x:x+w][labels[y:y+h,x:x+w]==i][0]
        groups.setdefault(code,[]).append(i)
    regions=[]
    for g in groups.values():
        a=st[g];x,y=a[:,:2].min(0);r,b=(a[:,:2]+a[:,2:4]).max(0)
        if r-x>4.8*H or r-x<.41*H or b-y<.68*H:continue
        rect=tuple(map(int,[x,y,r-x,b-y]))
        if sum(np.linalg.norm(center(st[k,:4])-center(rect))<3*H for k in diagonals)<1:continue
        crop=frame[y:b,x:r].min(2)
        crop[(labels[y:b,x:r]>0)&~np.isin(labels[y:b,x:r],g)]=255
        regions.append((rect,g,crop))
    if len(regions)<4:return []
    seq=read([q[2] for q in regions],BASE/'en5.onnx')
    metals=[j for j,(v,p) in enumerate(seq) if v in METAL and p>.93]
    if len(metals)<2:return []
    try:alt=read([q[2] for q in regions],BASE/'small6.onnx')
    except Exception:return []
    symbols={}
    for j,((v,p),(q,s)) in enumerate(zip(seq,alt)):
        q=q.translate(str.maketrans('₀₁₂₃₄₅₆₇₈₉','0123456789'))
        if q=='Cl' and v in ('CI','C1'):v=q
        if v in ('CI','C1') and q in ('CI','C1') and len(regions[j][1])==2:
            v='Cl'
        if v in METAL and j in metals or (v in DONOR and max(p,s)>.95 and (q==v or p>.985)):
            symbols[j]=v
        elif re.fullmatch(r'(?:P(?:Et|Me|Ph|R)3|(?:Et|Me|Ph|R)3P|N3|CO|CN|NC)',v) and p>.88:
            symbols[j]=v
    edges={}
    for i in diagonals:
        x,y,w,h=st[i,:4]
        a,b=np.nonzero(labels[y:y+h,x:x+w]==i)
        axis=np.array([np.sign(np.corrcoef(a,b)[0,1])*w,h])
        axis=axis/np.linalg.norm(axis)
        org=center((x,y,w,h))
        endpoints=[]
        for sign in [-1,1]:
            opts=[]
            for j in symbols:
                rect=regions[j][0]
                delta=center(rect)-org
                dist=delta@axis*sign
                side=abs(delta@[axis[1],-axis[0]])
                if not .55*h<dist<2.8*H or side>max(.45*H,.48*rect[2]):continue
                opts.append((dist+side,j))
            if opts:endpoints.append(min(opts)[1])
        if len(endpoints)!=2 or not set(endpoints).intersection(metals):continue
        edges[tuple(sorted(endpoints))]=i
    result=[];used=set()
    for j in metals:
        if j in used:continue
        for k in metals:
            if k<=j or k in used:continue
            def adjacent(m):return {a+b-m for a,b in edges if m in (a,b)}
            left,right=adjacent(j),adjacent(k)
            common=left&right
            if not 1<=len(common)<=3 or min(len(left),len(right))<2 or max(len(left),len(right))>6:continue
            if any(symbols[t] not in DONOR for t in common):continue
            group={j,k}|left|right
            if group&used or len(group.intersection(metals))!=2:continue
            nodes={i:(regions[i][0],symbols[i]) for i in sorted(group)}
            lines=[e for e in edges if e[0] in group and e[1] in group]
            ids=[edges[e] for e in lines]+[n for i in nodes for n in regions[i][1]]
            pixels=np.isin(labels,ids)
            if not ink[pixels].all():continue
            box=cv2.boundingRect(pixels.astype('uint8'))
            result.append((box,nodes,lines,len(common)))
            used.update(group)
            ink[pixels]=0
            break
    return result

def render(sheet,record,region):
    box,labels,edges,common=region
    f=ET.SubElement(sheet.page,'fragment',id=sheet.new());ids={}
    for key,(rect,v) in labels.items():
        n=ET.SubElement(f,'n',id=sheet.new(),p=sheet.pt(*center(rect)))
        ids[key]=n.get('id')
        if v in METAL or v in DONOR:n.attrib.update(Element=str((METAL|DONOR)[v]),NumHydrogens='0')
        else:n.attrib.update(NodeType='GenericNickname',GenericNickname=v)
        t=ET.SubElement(n,'t',id=sheet.new(),Justification='Center',LabelAlignment='Auto')
        for part in re.findall(r'\d+|\D+',v):
            ET.SubElement(t,'s',font='3',size=f'{rect[3]*sheet.scale:.2f}',face='32' if part.isdigit() else '0').text=part
    for a,b in edges:
        ET.SubElement(f,'b',id=sheet.new(),Order='1',B=ids[a],E=ids[b])
    record('coordination',box,id=f.get('id'),review=True,bridges=common,edges=len(edges),
           labels=[s for b,s in labels.values()],reason='仅按可见线段恢复桥联骨架，须复核配体、价态与键型')
