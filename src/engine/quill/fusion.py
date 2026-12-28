"""Conservative comparison of independently decoded chemical graphs."""
from collections import Counter
from rdkit import Chem
from rdkit.Chem import rdDepictor
import re

def add_groups(groups):
    for r,tail in [('Me','C'),('Et','CC'),('iPr','C(C)C'),('tBu','C(C)(C)C'),('Bn','Cc1ccccc1'),('Ph','c1ccccc1')]:
        groups.setdefault(r+'O','O'+tail)
        for label in ('P(O)(O'+r+')2','P(=O)(O'+r+')2','PO(O'+r+')2'):
            groups[label]='P(=O)(O'+tail+')O'+tail
    groups.update({'MeN':'NC','EtN':'NCC','HO2C':'C(=O)O','HOOC':'C(=O)O','H3CO':'OC','H3CS':'SC',
                   'SO2F':'S(=O)(=O)F','FSO2':'S(=O)(=O)F','SO2Br':'S(=O)(=O)Br',
                   'CO2CH2CH3':'C(=O)OCC','COOCH2CH3':'C(=O)OCC',
                   'NaO':'[O-].[Na+]','ONa':'[O-].[Na+]','KO':'[O-].[K+]','OK':'[O-].[K+]' })
    groups.update({'B(OH)2':'B(O)O','(HO)2B':'B(O)O','B(OMe)2':'B(OC)OC','B(OEt)2':'B(OCC)OCC'})
    return groups

def key(m):
    return Chem.MolToSmiles(Chem.RemoveHs(m)) if m else ''

def topology(m):
    n=Chem.RemoveHs(m)
    Chem.RemoveStereochemistry(n)
    return Chem.MolToSmiles(n)

def valid(m):
    return m is not None and len(Chem.GetMolFrags(m))==1 and all(
        a.GetAtomicNum() and not a.GetNumRadicalElectrons() and not a.GetAtomMapNum()
        for a in m.GetAtoms())

def inventory(m):
    return Counter((a.GetAtomicNum(),a.GetIsotope()) for a in m.GetAtoms() if a.GetAtomicNum()>1 or a.GetIsotope())

def keep_stereo(m,n):
    # Reject loss of defined stereochemistry; do not invent an absolute
    # configuration for an unspecified tetrahedral centre.
    return n.HasSubstructMatch(m,useChirality=True)

def confirmed_shorter_label(raw,label,img):
    if img is None or not raw.isalnum() or not label.isalnum():return False
    if len(raw)!=len(label)+1 or not any(raw[i]==raw[i-1] and raw[:i]+raw[i+1:]==label for i in range(1,len(raw))):return False
    # Require a single separated row of the expected glyph count above
    # the drawing, with the smaller lowered numeral at the end.
    import cv2
    import numpy as np
    mask=(img.min(2)<175).astype(np.uint8)
    ys=np.flatnonzero(mask.any(1))
    if not len(ys):return False
    if ys[0]>.1*len(mask):return False
    stats=cv2.connectedComponentsWithStats(mask)[2][1:]
    row=sorted((int(x),int(y),int(w),int(h)) for x,y,w,h,n in stats if n>=5 and y+h<.35*len(mask))
    if len(row)!=len(label) or not label[-1].isdigit():return False
    height=np.median([v[3] for v in row[:-1]])
    return (height>=10 and all(.8*height<r[3]<1.2*height for r in row[:-1])
            and all(0<=b[0]-a[0]-a[2]<.5*height for a,b in zip(row,row[1:]))
            and .35*height<row[-1][3]<.9*height and row[-1][1]>row[0][1]+.2*height)

def margin_stroke(img,atoms,m):
    import cv2,numpy as np
    if not atoms or img is None:return False
    h,w=img.shape[:2]
    for atom in m.GetAtoms():
        if atom.GetAtomicNum()!=53 or atom.GetDegree()!=1 or atom.GetIsotope():continue
        i=atom.GetIdx();j=atom.GetNeighbors()[0].GetIdx()
        if max(i,j)>=len(atoms) or atoms[i]['atom_symbol']!='I':continue
        p,q=[np.array([atoms[n]['x']*(w-1),atoms[n]['y']*(h-1)]) for n in (i,j)]
        if min(p[0]/w,p[1]/h,1-p[0]/w,1-p[1]/h)>.035:continue
        v=p-q;L=np.linalg.norm(v)
        if L<14:continue
        radius=max(4,int(.40*L))
        x,y=np.rint(p).astype(int)
        crop=img[max(y-radius,0):y+radius+1,max(x-radius,0):x+radius+1]
        ys,xs=np.where(crop.min(2)<180)
        if len(xs)<4:continue
        pts=np.column_stack((xs+max(x-radius,0),ys+max(y-radius,0)))-p
        t=pts@(v/L);offset=pts@np.array([-v[1],v[0]])/L
        # An iodine glyph is separated from the stroke or perpendicular to it.
        if np.ptp(offset)<.16*L and np.ptp(t)>max(.18*L,2*np.ptp(offset)) and max(np.diff(np.sort(t)))<max(1.6,.028*L):
            return True
    return False

def margin_dash(img, atoms):
    import cv2
    if img is None or not atoms:return False
    h,w=img.shape[:2]
    for p in atoms:
        if p['atom_symbol'] not in ('[I-]','[Br-]','[Cl-]','[F-]') or .06<p['x']<.94:continue
        x,y=int(p['x']*w),int(p['y']*h)
        cut=img[max(0,y-h//20):y+h//20+1,max(0,x-w//20):x+w//20+1]
        _,_,dx,dy=cv2.boundingRect((cut.min(2)<190).astype('uint8'))
        if dy>0 and dx>=3.5*dy:return True
    return False

def near_stereo_note(atoms):
    import math
    return bool(atoms) and any(s['atom_symbol']=='S' and '@' in c['atom_symbol'] and
        math.hypot(c['x']-s['x'],c['y']-s['y'])<.135 for s in atoms for c in atoms)

def choose(a,b,c,raw_c='',confidence=1.0,minimum=0.0,groups=None,img=None,atoms=None):

    usable=[m for m in (b,c) if valid(m)]
    if not usable:return a,''
    if a is None or any(not x.GetAtomicNum() for x in a.GetAtoms()):
        if a and len(Chem.GetMolFrags(a))==1:
            unknown=[x for x in a.GetAtoms() if not x.GetAtomicNum()]
            if len(unknown)==1 and unknown[0].GetDegree()==1:
                raw=Chem.GetAtomAlias(unknown[0])
                # One glyph error in a condensed formula. Accept only
                # if an independent decode matches the entire expanded graph.
                if groups and len(raw)>=4:
                    for label,fragment in groups.items():
                        if len(label)!=len(raw):
                            if not confirmed_shorter_label(raw,label,img):continue
                        elif sum(u!=v for u,v in zip(label,raw))!=1:continue
                        if label in ('N2','SO2','CF2','CCl2','CH2','NMe','NEt','CHMe','CMe2','SiMe2'):continue
                        g=Chem.MolFromSmiles(fragment)
                        rw=Chem.RWMol(a);idx=unknown[0].GetIdx()
                        rw.ReplaceAtom(idx,g.GetAtomWithIdx(0))
                        ids=[idx]+[rw.AddAtom(at) for at in list(g.GetAtoms())[1:]]
                        for bond in g.GetBonds():
                            rw.AddBond(ids[bond.GetBeginAtomIdx()],ids[bond.GetEndAtomIdx()],bond.GetBondType())
                        if Chem.SanitizeMol(rw,catchErrors=True)!=Chem.SanitizeFlags.SANITIZE_NONE:continue
                        if any(key(rw)==key(x) for x in usable):return rw.GetMol(),'复核字形 '+raw+' → '+label
        if len(usable)==2 and key(b)==key(c):
            if a is not None:
                for atom in a.GetAtoms():
                    if atom.GetAtomicNum():continue
                    label=Chem.GetAtomAlias(atom) or ''
                    if re.search(r'\(CH2\)\d+',label) and b.GetNumHeavyAtoms()<=a.GetNumAtoms()+1:
                        return a,'复核长链缩写，候选可能漏读'
                if len(Chem.FindMolChiralCenters(a))>len(Chem.FindMolChiralCenters(b)):
                    return a,'复核未保留的手性'
            return b,'双模型补全'
        return a,''
    ak=key(a);bk=key(b);ck=key(c)
    if ak==bk==ck:return a,''
    parts=sorted(Chem.GetMolFrags(a,asMols=True),key=lambda x:-x.GetNumAtoms())
    core=parts[0]
    if len(parts)>1:
        if len(parts)==2 and parts[1].GetNumAtoms()==1 and not Chem.GetFormalCharge(core):
            atom=parts[1].GetAtomWithIdx(0)
            if atom.GetAtomicNum()==16 and near_stereo_note(atoms) and not atom.GetIsotope() and not atom.GetFormalCharge() and Chem.FindMolChiralCenters(core) and any(key(m)==key(core) for m in usable):
                return core,'复核分离的 S 标记'
            if not atom.GetIsotope() and atom.GetFormalCharge()==-1 and atom.GetAtomicNum() in (9,17,35,53) and margin_dash(img,atoms) and any(key(m)==key(core) for m in usable):
                return core,'复核分离卤素'
        return a,'复核模型分歧'
    # Keep the largest candidates only when they agree exactly and
    # the replacement preserves isotope counts, total charge and stereocentres.
    if len(usable)==2:
        adjusted=order_check(a,b,c)
        if adjusted:return adjusted
    if len(usable)==2 and bk==ck:
        # Removing explicit H shifts the image indices. Only align when the
        # remaining atom count agrees; expanded aliases get no positional guess.
        if atoms and len(atoms)!=a.GetNumAtoms():
            aligned=[x for x in atoms if x['atom_symbol'] not in ('H','[H]')]
            if len(aligned)==a.GetNumAtoms():atoms=aligned
        if symbol_evidence(img,atoms,a,b):return b,'复核氧硫字形'

        if inventory(a)-inventory(b)==Counter({(53,0):1}) and inventory(b)-inventory(a)==Counter({(6,0):1}) and margin_stroke(img,atoms,a):
            iodines=[atom for atom in a.GetAtoms() if atom.GetAtomicNum()==53]
            if len(iodines)==1 and not iodines[0].GetFormalCharge():
                trial=Chem.RWMol(a)
                trial.ReplaceAtom(iodines[0].GetIdx(),Chem.Atom(6))
                Chem.SanitizeMol(trial)
                if key(trial)==bk:return b,'复核边缘甲基与碘'

        if Chem.GetFormalCharge(a)==Chem.GetFormalCharge(b) and b.GetNumHeavyAtoms()>a.GetNumHeavyAtoms():
            if not (inventory(a)-inventory(b)) and len(Chem.FindMolChiralCenters(b))>=len(Chem.FindMolChiralCenters(a)) and (not Chem.FindMolChiralCenters(a) or keep_stereo(a,b)):
                return b,'双模型补全基团'
    # An isotope-bearing branch can disappear when a condensed
    # phosphoryl label is read as a methyl group. Require corroborating
    # element text and a fully matching scaffold after cutting one leaf.
    if valid(b) and b.GetNumHeavyAtoms()>=a.GetNumHeavyAtoms()+4 and Chem.GetFormalCharge(a)==Chem.GetFormalCharge(b):
        extra=inventory(b)-inventory(a)
        if extra[(15,0)]==1 and extra[(8,0)]>=2 and re.search(r'\[P[^\]]*O',raw_c):
            for atom in a.GetAtoms():
                if atom.GetDegree()!=1 or atom.GetAtomicNum() not in (1,6):continue
                core_rw=Chem.RWMol(a)
                core_rw.RemoveAtom(atom.GetIdx())
                core_rw.UpdatePropertyCache(strict=False)
                if b.HasSubstructMatch(core_rw) and len(Chem.FindMolChiralCenters(b))>=len(Chem.FindMolChiralCenters(a)):
                    return b,'复核含磷基团补全'
    if ak in (bk,ck) and not any(x.GetBondType()==Chem.BondType.DOUBLE and not x.GetStereo() for x in a.GetBonds()):return a,''
    for m in usable:
        if topology(m)==topology(a) and keep_stereo(a,m):
            if len(Chem.FindMolChiralCenters(m))==len(Chem.FindMolChiralCenters(a)) and sum(bool(x.GetStereo()) for x in m.GetBonds())>sum(bool(x.GetStereo()) for x in a.GetBonds()):
                return m,'复核双键构型'
    if ak in (bk,ck):return a,''
    return a,('复核模型手性分歧' if any(topology(m)==topology(a) for m in usable) else '复核模型分歧')
import re
def parse_text(s, GROUPS, BRIDGES):
    if not s or len(s)>640 or '*' in s:return
    tags=[]
    def replace(match):
        label=match[1]
        if label not in GROUPS:return match[0]
        tags.append(label)
        return '[*:'+str(len(tags))+']'
    raw=re.sub(r'\[([^\[\]]+)\]',replace,s)
    m=Chem.MolFromSmiles(raw)
    if not m or m.GetNumHeavyAtoms()<2:return
    rw=Chem.RWMol(m)
    for atom in m.GetAtoms():
        if atom.GetAtomicNum():continue
        num=atom.GetAtomMapNum()
        if not 1<=num<=len(tags):return
        label=tags[num-1]
        if atom.GetDegree()!=(2 if label in BRIDGES else 1):return
        if label=='N2':
            if atom.GetNeighbors()[0].GetAtomicNum()!=6 or atom.GetBonds()[0].GetBondType()!=Chem.BondType.DOUBLE:return
        elif label in ('NMe','NEt','MeN','EtN') and atom.GetIsAromatic() and all(b.GetIsAromatic() for b in atom.GetBonds()):pass
        elif any(b.GetBondType()!=Chem.BondType.SINGLE for b in atom.GetBonds()):return
        g=Chem.MolFromSmiles(GROUPS[label])
        rw.ReplaceAtom(atom.GetIdx(),g.GetAtomWithIdx(0))
        if atom.GetIsAromatic():rw.GetAtomWithIdx(atom.GetIdx()).SetIsAromatic(True)
        ids=[atom.GetIdx()]+[rw.AddAtom(a) for a in list(g.GetAtoms())[1:]]
        for b in g.GetBonds():rw.AddBond(ids[b.GetBeginAtomIdx()],ids[b.GetEndAtomIdx()],b.GetBondType())
    out=rw.GetMol()
    Chem.SanitizeMol(out)
    Chem.AssignStereochemistry(out,cleanIt=True,force=True)
    return out

def skeleton(m):
    # Keep elements, formal charge, isotopes and tetrahedral parity, while
    # comparing the same connectivity with alternative bond order assignments.
    n=Chem.RWMol(Chem.RemoveHs(m))
    for b in n.GetBonds():
        b.SetStereo(Chem.BondStereo.STEREONONE)
        b.SetBondDir(Chem.BondDir.NONE)
        b.SetIsAromatic(False)
        b.SetBondType(Chem.BondType.SINGLE)
    for atom in n.GetAtoms():
        atom.SetIsAromatic(False)
        atom.SetNumExplicitHs(0)
        atom.SetNoImplicit(False)
    n.UpdatePropertyCache(strict=False)
    return Chem.MolToSmiles(n)

def order_check(a,b,c):
    if not valid(a) or not valid(b) or not valid(c) or inventory(a)!=inventory(b) or topology(b)!=topology(c):return
    if topology(a)==topology(b) or skeleton(a)!=skeleton(b):return
    if sum(x.GetIsAromatic() for x in b.GetAtoms())>sum(x.GetIsAromatic() for x in a.GetAtoms()):
        return b,'复核稠环芳香键'
    if key(b)!=key(c) or any(x.GetAtomicNum() not in (6,7,8,9,16,17,35,53) for x in a.GetAtoms()):return
    # A single spurious double bond can create an artificial E/Z assignment.
    # Only remove it when both other models match the edited structure exactly.
    for x in a.GetBonds():
        if x.GetBondType()!=Chem.BondType.DOUBLE or x.IsInRing():continue
        if x.GetBeginAtom().GetAtomicNum()!=6 or x.GetEndAtom().GetAtomicNum()!=6:continue
        rw=Chem.RWMol(a)
        bond=rw.GetBondWithIdx(x.GetIdx())
        bond.SetStereo(Chem.BondStereo.STEREONONE)
        bond.SetBondType(Chem.BondType.SINGLE)
        if Chem.SanitizeMol(rw,catchErrors=True)!=Chem.SanitizeFlags.SANITIZE_NONE:continue
        Chem.AssignStereochemistry(rw,cleanIt=True,force=True)
        if key(rw)==key(b):return b,'复核链上键级'

def symbol_evidence(img,atoms,a,b):
    # Reconcile one O vs S only if the glyph contour agrees with both
    # alternative decoders, including whether it encloses a counter.
    import cv2,numpy as np
    if img is None or not atoms or img.size>30000000:return False
    diff=inventory(a)-inventory(b)
    if diff not in (Counter({(8,0):1}),Counter({(16,0):1})):return False
    first=next(iter(diff))[0];last=24-first
    if inventory(b)-inventory(a)!=Counter({(last,0):1}):return False
    h,w=img.shape[:2]
    for atom in a.GetAtoms():
        i=atom.GetIdx()
        if atom.GetAtomicNum()!=first or atom.GetDegree()!=2 or i>=len(atoms) or atoms[i]['atom_symbol']!=atom.GetSymbol():continue
        rw=Chem.RWMol(a);rw.GetAtomWithIdx(i).SetAtomicNum(last)
        if Chem.SanitizeMol(rw,catchErrors=True)!=Chem.SanitizeFlags.SANITIZE_NONE or key(rw)!=key(b):continue
        x,y=round(atoms[i]['x']*w),round(atoms[i]['y']*h)
        radius=max(10,int(min(h,w)*.22))
        x0=max(0,x-radius);y0=max(0,y-radius)
        ink=(img[y0:y+radius,x0:x+radius].min(2)<173).astype(np.uint8)
        _,labels,stats,centroids=cv2.connectedComponentsWithStats(ink)
        for j,(u,v,dx,dy,size) in enumerate(stats[1:],1):
            if dy<10 or dx<7 or not .48<=dx/dy<=1.2 or size<.12*dx*dy:continue
            if np.linalg.norm(centroids[j]-[x-x0,y-y0])>.35*dy:continue
            shapes,_=cv2.findContours((labels==j).astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            holes=sum(cv2.contourArea(z)>.1*dx*dy for z in shapes)>1
            if holes==(last==8):return True
    return False
