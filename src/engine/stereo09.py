"""Check individual perspective bonds against original pixels before H removal."""
import cv2
import numpy as np
from rdkit import Chem


def profile(gray, start, end, labelled, stop=None):
    """Return V2000 stereo code, or zero for an inconclusive section."""
    v=end-start
    length=np.linalg.norm(v)
    if length<15 or length>1600:
        return 0
    normal=np.array([-v[1],v[0]])/length
    radius=max(4,round(.21*length))
    offsets=np.arange(-radius,radius+1)
    stop=stop or (.57 if labelled else .78)
    t=np.linspace(.16,stop,max(27,int(3*length*(stop-.16))))
    points=start+t[:,None,None]*v+offsets[None,:,None]*normal
    p=1-cv2.remap(gray,points.astype('float32'),None,cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT,borderValue=255)/255.
    if p[:,[0,-1]].max()>.34:
        return 0
    w=p.sum(axis=1)
    # A broadening, uninterrupted single stroke. Reject parallel lines,
    # constant-width perspective bars, lettering and blurry gaps.
    if w.min()>.65 and p.max(1).min()>.52:
        q=len(w)//5
        lo,hi=w[:q].mean(),w[-q:].mean()
        if hi<max(1.6*lo,(.080 if labelled else .107)*length,lo+1.) or hi>.29*length:
            return 0
        if np.corrcoef(w,t)[0,1]<.94:
            return 0
        if ((np.diff((p>.4).astype(np.int8),axis=1)>0).sum(1)>1).any():
            return 0
        return 1
    # A dash must be a separate transverse stroke, not an anti-aliased
    # diagonal, a gap between two atoms or part of an adjacent letter.
    if length<23:
        return 0
    # Densely printed hatches merge under binary thresholding. Integrate
    # darkness perpendicular to the axis, then require a regular sequence
    # of peaks separated by white valleys and a growing amplitude envelope.
    peaks=np.flatnonzero((w[1:-1]>w[:-2]) & (w[1:-1]>=w[2:]))+1
    if 4<=len(peaks)<=64:
        heights=w[peaks]
        gaps=np.diff(peaks)
        valley=[w[l:r].min()/max(.01,min(w[l],w[r])) for l,r in zip(peaks,peaks[1:])]
        chunk=max(1,len(peaks)//3)
        if (gaps.min()>=6 and gaps.max()<1.48*gaps.min() and max(valley)<.55
                and heights.min()>.48 and heights.max()>.044*length
                and heights[-chunk:].mean()>1.6*heights[:chunk].mean()
                and np.corrcoef(peaks,heights)[0,1]>.88):
            return 6
    ink=(p>.46).astype(np.uint8)
    bars=[]
    for x,y,dx,dy,area in cv2.connectedComponentsWithStats(ink)[2][1:]:
        if y==0 or y+dy==len(t) or area<3:
            continue
        if abs(x+(dx-1)/2-radius)>.105*length or dx<max(3,.07*length,1.18*dy*length*(t[1]-t[0])):
            continue
        bars.append((y,y+dy,dx))
    bars.sort()
    if len(bars)<3:
        return 0
    gaps=np.diff([a+b for a,b,_ in bars])
    widths=[d for _,_,d in bars]
    if (gaps.min()>0 and gaps.max()<1.55*gaps.min()
            and widths[-1]>=max(widths[0]+2,1.38*widths[0],.135*length)
            and min(np.diff(widths))>=-1
            and all(a[1]<b[0] for a,b in zip(bars,bars[1:]))):
        return 6
    return 0


def audit(d,frame):
    atoms=d.get('atoms',[])
    rows=d.get('molfile','').splitlines(True)
    if len(rows)<5 or 'V2000' not in rows[3] or not 5<=len(atoms)<=300:
        return d
    mol=Chem.MolFromMolBlock(d['molfile'],removeHs=False)
    if not mol or mol.GetNumAtoms()!=len(atoms):
        return d
    centers={i for i,_ in Chem.FindMolChiralCenters(mol,includeUnassigned=True,
              includeCIP=False,useLegacyImplementation=False)}
    if len(centers)<2:
        return d
    pos=np.array([(a['x'],a['y']) for a in atoms])*(np.array(frame.shape[1::-1])-1)
    gray=frame.min(axis=2)
    start=4+len(atoms)
    bonds={}
    for r in range(start,start+mol.GetNumBonds()):
        row=rows[r]
        i,j,typ,st=[int(row[t:t+3]) for t in (0,3,6,9)]
        if typ==1:
            bonds[(i-1,j-1)]=(r,st)
    changes=[]
    for i in sorted(centers):
        atom=mol.GetAtomWithIdx(i)
        if atom.GetAtomicNum()!=6 or atom.GetDegree() not in (3,4):
            continue
        # The wide end of a shared wedge does not specify another centre.
        # Never move or reverse a bond already used by a neighbour.
        marked=[j for (k,j),(_,st) in bonds.items() if k==i and st in (1,6)]
        if len(marked)>1 or (atom.GetChiralTag() and not marked):
            continue
        evidence=[]
        for other in atom.GetNeighbors():
            j=other.GetIdx()
            if j in centers or other.GetDegree()>2 or other.GetAtomicNum()==0:
                continue
            if marked and j not in marked:
                continue
            pair=(i,j) if (i,j) in bonds else (j,i)
            if pair not in bonds:continue
            r,old=bonds[pair]
            if old and (pair[0]!=i or old not in (1,6)):continue
            if not old and mol.GetBondBetweenAtoms(i,j).IsInRing():continue
            st=profile(gray,pos[i],pos[j],other.GetAtomicNum()!=6)
            if not st and other.GetAtomicNum()!=6 and np.linalg.norm(pos[i]-pos[j])>=29:
                # A short or offset atom label may touch the end of the scan.
                # Only accept a repeated hatch pattern on a shorter section.
                if profile(gray,pos[i],pos[j],True,.48)==6:st=6
            if st:evidence.append((r,j,old,st))
        if len(evidence)!=1:
            continue
        r,j,old,st=evidence[0]
        if old==st:continue
        trial=rows.copy()
        trial[r]=f'{i+1:3}{j+1:3}  1{st:3}'+rows[r][12:]
        new=Chem.MolFromMolBlock(''.join(trial),removeHs=False)
        if new is None or not new.GetAtomWithIdx(i).GetChiralTag():continue
        changed=[a.GetIdx() for a in mol.GetAtoms()
                 if a.GetChiralTag()!=new.GetAtomWithIdx(a.GetIdx()).GetChiralTag()]
        if changed!=[i] or any(a.GetStereo()!=b.GetStereo() for a,b in zip(mol.GetBonds(),new.GetBonds())):
            continue
        rows,mol=trial,new
        changes.append((i,j,old,st))
    return dict(d,molfile=''.join(rows),local_stereo=changes) if changes else d

def differing_centers(a, b):
    """Compare local parities in a common neighbor order, including implicit H.
    Retain only sites common to every best alignment of a symmetric graph.
    This is for review highlighting only, never for assigning or voting tags.
    """
    if b is None or a.GetNumAtoms()!=b.GetNumAtoms() or a.GetNumAtoms()>180:
        return set()
    if a.GetNumBonds()!=b.GetNumBonds():
        return set()
    tags={Chem.ChiralType.CHI_TETRAHEDRAL_CW:1,Chem.ChiralType.CHI_TETRAHEDRAL_CCW:-1}
    matches=b.GetSubstructMatches(a,uniquify=False,useChirality=False,maxMatches=65)
    if len(matches)>64 or not matches:
        return set()
    best=1+a.GetNumAtoms()
    sites=set()
    for match in matches:
        diff=set()
        for x in a.GetAtoms():
            i=x.GetIdx()
            y=b.GetAtomWithIdx(match[i])
            tx,ty=tags.get(x.GetChiralTag(),0),tags.get(y.GetChiralTag(),0)
            if not (tx or ty):continue
            order=[v.GetIdx() for v in y.GetNeighbors()]
            perm=[order.index(match[v.GetIdx()]) for v in x.GetNeighbors()]
            swaps=sum(t<u for j,t in enumerate(perm) for u in perm[:j])
            if tx!=ty*(-1 if swaps%2 else 1):diff.add(i)
        if len(diff)<best:best,sites=len(diff),diff
        else:
            if len(diff)==best:sites&=diff
    return sites


def flag_conflicts(a,options):
    if a is None or len(Chem.FindMolChiralCenters(a,includeUnassigned=True))<2:
        return 0
    def graph(m):
        copy=Chem.Mol(m)
        Chem.RemoveStereochemistry(copy)
        return Chem.MolToSmiles(copy)
    g=graph(a)
    sites=set()
    for b in options:
        if b is not None and graph(b)==g:
            sites.update(differing_centers(a,b))
    for i in sites:
        a.GetAtomWithIdx(i).SetBoolProp('_QuillConflict',True)
    return len(sites)

def unshare(d, m, orphans):
    # A single wedge encodes one centre. In a stereogenic side chain the
    # graph decoder can also put a tag at the broad end. Only clear it if
    # the atom tokens identify the narrow end and no second wedge exists.
    atoms=d.get('atoms',())
    if len(atoms)!=m.GetNumAtoms() or orphans:return
    edges=[b['endpoint_atoms'] for b in d.get('bonds',()) if 'wedge' in b['bond_type']]
    if len(edges)<2:return
    protected={i for i,*_ in d.get('local_stereo',())}
    for pair in edges:
        for i,j in (pair,pair[::-1]):
            if i in protected or atoms[i]['atom_symbol']!='C' or '@' not in atoms[j]['atom_symbol']:continue
            if sum(i in e for e in edges)!=1:continue
            a=m.GetAtomWithIdx(i);other=m.GetAtomWithIdx(j)
            if not a.GetChiralTag() or not other.GetChiralTag() or a.IsInRing():continue
            if a.GetDegree()!=3 or a.GetTotalNumHs()!=1 or other.GetAtomicNum()!=6:continue
            if not all(n.GetAtomicNum()==6 for n in a.GetNeighbors()):continue
            if not any(n.GetDegree()==1 for n in a.GetNeighbors()):continue
            bond=m.GetBondBetweenAtoms(i,j)
            if not bond or bond.IsInRing():continue
            a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            d['shared_review']=True

def read_alkyl_label(m,atoms,frame,candidates,fmoc):
    """A very short terminal carbon prediction may cover a longer printed group.
    Require a contiguous glyph run and match strokes, baseline and attachment.
    For Fmoc require a second model view with the printed prefix as well.
    """
    if m.GetNumAtoms()!=len(atoms) or m.GetNumAtoms()>160:return
    prefix=any(any(t['atom_symbol'].strip('[]').startswith('Fmo') for t in c[1]['atoms']) for c in candidates)
    gray=frame.min(2)
    boxes=None
    for a in m.GetAtoms():
        if a.GetAtomicNum()!=6 or a.GetDegree()!=1 or a.GetTotalNumHs()!=3 or a.GetIsotope():continue
        n=a.GetNeighbors()[0]
        if n.GetAtomicNum()!=7 or n.GetFormalCharge():continue
        i=a.GetIdx()
        if atoms[i]['atom_symbol']!='C':continue
        x=atoms[i]['x']*(gray.shape[1]-1)
        y=atoms[i]['y']*(gray.shape[0]-1)
        if boxes is None:
            boxes=sorted(tuple(map(int,v[:4])) for v in cv2.connectedComponentsWithStats((gray<190).astype('uint8'))[2][1:] if v[4]>=6)
        def patch(rect):
            l,t,w,h=rect
            return cv2.resize(gray[t:t+h,l:l+w],(7,9),interpolation=cv2.INTER_AREA)<160
        for box in boxes:
            l,t,w,h=box
            if abs(l+w/2-x)>max(3,.55*h) or abs(t+h/2-y)>max(3,.55*h):continue
            label=None
            if h>=12 and .53<w/h<1.05:
                run=[v for v in boxes if l<=v[0]<l+5*h and .46*h<=v[3]<=1.12*h and abs(v[1]+v[3]/2-t-h/2)<.65*h]
                if len(run)!=6 or run[0]!=box:continue
                if not all(0<=v[0]-u[0]-u[2]<.34*h for u,v in zip(run,run[1:])):continue
                if any(abs(run[r][1]-t)>.12*h or abs(run[r][3]-h)>.12*h for r in (1,3,4)):continue
                if any(not (.4*h<run[r][1]-t<.8*h and .5*h<run[r][3]<.86*h) for r in (2,5)):continue
                c1,h1,two,c2,h2,three=map(patch,run)
                if not all(p[3:6,:2].any() and not p[3:6,-2:].any() and p[:3,-3:].any() for p in (c1,c2)):continue
                if not all(p[3:6].sum(1).max()>=6 and p[:3,3].sum()==0 and p[-3:,3].sum()==0 for p in (h1,h2)):continue
                if two[-2:].sum(1).max()<6 or not two[6:8,:3].any() or two[6:8,-2:].any() or not three[5:7,-2:].any():continue
                label,fragment='CH2CH3','CC'
            elif prefix and h>=6 and n.GetDegree()==2 and n.GetTotalNumHs()==1 and not n.IsInRing():
                run=[v for v in boxes if l-5*h<v[0]<=l and .75*h<=v[3]<=1.8*h and abs(v[1]+v[3]-t-h)<.27*h]
                if len(run)!=4 or run[-1]!=box:continue
                if not all(0<=v[0]-u[0]-u[2]<.42*h for u,v in zip(run,run[1:])):continue
                if not (run[0][3]>=1.16*h and run[1][2]>=1.25*h):continue
                f,em,o,c=map(patch,run)
                if not (f[:2].sum(1).max()>=5 and f[3:6].sum(1).max()>=4 and not f[-2:,4:].any()
                        and o[3:6,0:2].any() and o[3:6,-2:].any() and not o[3:6,3].any()
                        and c[3:6,:2].any() and not c[3:6,-2:].any()):continue
                label,fragment='Fmoc',fmoc
            if label:
                part=Chem.MolFromSmiles(fragment)
                rw=Chem.RWMol(m)
                rw.ReplaceAtom(i,part.GetAtomWithIdx(0))
                ids=[i]+[rw.AddAtom(atom) for atom in list(part.GetAtoms())[1:]]
                for b in part.GetBonds():
                    rw.AddBond(ids[b.GetBeginAtomIdx()],ids[b.GetEndAtomIdx()],b.GetBondType())
                result=rw.GetMol()
                Chem.SanitizeMol(result)
                Chem.AssignStereochemistry(result,cleanIt=True,force=True)
                if any(a.GetChiralTag()!=result.GetAtomWithIdx(a.GetIdx()).GetChiralTag() for a in m.GetAtoms()):continue
                return result,label
