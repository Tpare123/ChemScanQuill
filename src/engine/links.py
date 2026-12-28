import cv2,numpy as np
from xml.etree import ElementTree as ET
from layout import center

def forks(ink):
    result=[]
    _,lab,stats,_=cv2.connectedComponentsWithStats(ink)
    for k,(x,y,w,h,n) in enumerate(stats[1:].tolist(),1):
        if w<115 or h<55 or w<1.4*h or n>.15*w*h:continue
        roi=ink[y:y+h,x:x+w];m=(lab[y:y+h,x:x+w]==k).astype('uint8')
        if m.sum(1).max()<.38*w:continue
        vert=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((max(18,h//4),1),'uint8'))
        tips=[]
        for a,b,c,d in cv2.connectedComponentsWithStats(vert)[2][1:,:4].tolist():
            if c>4 or b+d<h*.87:continue
            mid=a+c//2
            widths=m[b:b+d,max(0,mid-7):mid+8].sum(1)
            if not (widths[-1]<widths[-10:].max() and widths[-10:].max()>=5 and np.median(widths[3:-12])<=3):continue
            tips.append((mid,b,d))
        if len(tips)<2:continue
        top=np.flatnonzero(m[0])
        if len(top)>4 or not min(t[0] for t in tips)<top.mean()<max(t[0] for t in tips):continue
        source=[x+int(top.mean()),y]
        shaft=m.copy()
        for u,v,d in tips:
            a=x+u
            result.append(('arrow',(a-4,y+v,9,d),dict(head=[a,y+v+d-1],tail=[a,y+v],style='Full',branch=source)))
            shaft[v+2:v+d,max(0,u-6):u+7]=0
        # Keep the connector tree as linework, not a molecule.
        result.append(('linework',(x,y,w,h),dict(pixels=shaft.astype(bool))))
        roi[m>0]=0
    return result

def link(sheet,entries,steps):
    structs=[e for e in entries if e['kind'] in ('molecule','genericStructure','graphCandidate')]
    marks=[e for e in entries if e['kind']=='Plus']
    def ids(o):return o.get('ids') or [o['id']]
    def near(pt,u):
        v=np.array([-u[1],u[0]])
        choices=[]
        for o in structs:
            ext=np.array(o['box'][2:])/2
            d=center(o['box'])-pt
            gap=d@u-abs(u)@ext
            if d@u<=0 or gap>max(34,1.3*ext.max()) or gap<-.32*ext.max() or abs(d@v)>abs(v)@ext+8:continue
            choices.append((max(gap,0)+.3*abs(d@v),o))
        choices.sort(key=lambda t:t[0])
        if choices and (len(choices)==1 or choices[1][0]-choices[0][0]>7):return choices[0][1]
    def joined(o,u):
        group=[o]
        for mark in marks:
            p=center(mark['box'])
            a=near(p,-u);b=near(p,u)
            if a is o and b and b not in group:group.append(b)
        return group
    flat={e['id']:e for e in entries if e['kind']=='arrow'}
    scheme=sheet.page.find('scheme')
    for arrow in flat.values():
        if arrow.get('both') or arrow.get('style')!='Full':continue
        p=np.array(arrow['tail'],float);q=np.array(arrow['head'],float)
        if 'branch' in arrow:p=np.array(arrow['branch'],float)
        turn=np.array(arrow.get('via',arrow.get('bend',q)))
        u=turn-p
        if 'branch' in arrow:u=np.array([0.,1.])
        if np.linalg.norm(u)<1:continue
        u=u/np.linalg.norm(u)
        v=q-turn
        if np.linalg.norm(v)<1:v=u
        else:v=v/np.linalg.norm(v)
        a=near(p,-u);b=near(q,v)
        old=next((s for s in steps if s['ReactionStepArrows']==arrow['id']),None)
        if old is None:
            if a is None or b is None or a is b:continue
            if not ('via' in arrow or 'branch' in arrow or 'bend' in arrow or len(flat)>=2):continue
            if scheme is None:scheme=ET.SubElement(sheet.page,'scheme',id=sheet.new())
            old=dict(ReactionStepReactants=' '.join(ids(a)),ReactionStepProducts=' '.join(ids(b)),ReactionStepArrows=arrow['id'])
            steps.append(old)
            node=ET.SubElement(scheme,'step',id=sheet.new(),**old)
        else:node=scheme.find("./step[@ReactionStepArrows='%s']"%arrow['id'])
        if node is None:continue
        if a and len(old['ReactionStepReactants'].split())==1 and old['ReactionStepReactants'] in ids(a):
            members=joined(a,-u)
            if len(members)>1:old['ReactionStepReactants']=' '.join(t for e in members for t in ids(e))
        if abs(u[1])<.1 and turn[0]>p[0]+45:
            for sign,attr in [(-1,'ReactionStepObjectsAboveArrow'),(1,'ReactionStepObjectsBelowArrow')]:
                targets=[]
                for t in entries:
                    if t['kind']!='text':continue
                    x,y=center(t['box']);dy=sign*(y-p[1])
                    if not (p[0]<x<turn[0] and 1<dy<min(120,.59*(turn[0]-p[0]))):continue
                    if any(h is not arrow and h['tail'][0]<x<h['head'][0] and abs(h['tail'][1]-y)<=dy for h in flat.values()):continue
                    targets.append(t['id'])
                if targets:old[attr]=' '.join(targets)
        node.attrib.update(old)


def twin_arcs(ink):
    # Recover two lanes which touch at the flared tips of opposing arrows.
    out=[]
    _,lab,stats,_=cv2.connectedComponentsWithStats(ink)
    for k,(x,y,w,h,n) in enumerate(stats[1:].tolist(),1):
        if h<70 or not 12<=w<h*.48 or not .07<n/(h*w)<.56:continue
        mask=lab[y:y+h,x:x+w]==k
        data=[]
        for j,row in enumerate(mask):
            idx=np.flatnonzero(row)
            groups=np.split(idx,np.nonzero(np.diff(idx)>1)[0]+1)
            if len(groups)!=2:continue
            a,b=groups
            data.append([j,a.mean(),b.mean(),len(a),len(b)])
        if len(data)<.78*h:continue
        data=np.array(data);mid=data[(data[:,0]>.24*h)&(data[:,0]<.76*h)]
        if len(mid)<.43*h:continue
        widths=np.median(mid[:,3:])
        sep=mid[:,2]-mid[:,1]
        if not 1.45*widths<np.mean(sep)<5*widths or np.std(sep)>.8*widths:continue
        top=data[data[:,0]<.17*h];bottom=data[data[:,0]>.83*h]
        if min(len(top),len(bottom))<6:continue
        def tip(part):
            peak=np.max(part[:,3:],axis=0)
            if max(peak)>=1.8*widths and min(peak)<1.65*widths:return int(peak.argmax())
        upper=tip(top);lower=tip(bottom)
        if upper is None or lower is None or upper==lower:continue
        curves=[]
        for lane in (0,1):
            pts=mid[:,[1+lane,0]]
            # Least-squares circle fit. Reject divergent extrapolation at either end.
            use=data[(data[:,0]>.12*h)&(data[:,0]<.88*h)][:,[1+lane,0]]
            a,b,c=np.linalg.lstsq(np.c_[2*use,np.ones(len(use))],(use**2).sum(1),rcond=None)[0]
            r=np.sqrt(c+a*a+b*b)
            if not 1.2*h<r<9*h or r<=max(abs(b),abs(h-1-b)):break
            sign=np.sign(pts[:,0].mean()-a)
            calc=lambda j:a+sign*np.sqrt(r*r-(j-b)**2)
            if np.abs(calc(pts[:,1])-pts[:,0]).max()>1.6:break
            if not -3<calc(0)<w+3 or not -3<calc(h-1)<w+3:break
            start,end=(h-1,0) if lane==upper else (0,h-1)
            ang=lambda t:np.arctan2(t-b,calc(t)-a)
            sweep=np.degrees((ang(end)-ang(start)+np.pi)%(2*np.pi)-np.pi)
            curves.append(('arc',(x,y,w,h),dict(tail=[x+calc(start),y+start],head=[x+calc(end),y+end],
                          style='Full',center=[x+a,y+b],sweep=float(sweep),opposed=True)))
        if len(curves)==2:
            ink[y:y+h,x:x+w][mask]=0
            out.extend(curves)
    return out

def branch_targets(entries):
    for e in entries:
        if not e.get('branch'):continue
        x,y=e['head']
        targets=[]
        for row in entries:
            a,b,c,d=row['box']
            if row['kind'] in ('molecule','genericStructure','graphCandidate') and a<x<a+c and -d*.15<b-y<.8*d:
                targets.append(row.get('ids') or [row['id']])
            if row['kind']=='text' and len(row['value'])==1 and row['value'].isalpha() and abs(x-a-c/2)<3*d and y-3*d<b<y:
                e['branchLabel']=row['value']
        if len(targets)==1:
            e['candidateProducts']=targets[0]
            e['review']=True
