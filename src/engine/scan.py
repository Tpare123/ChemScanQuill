import sys,os,traceback,math,json
from pathlib import Path
# Bound CPU inference caches for long batches and shared PCs.
os.environ.setdefault('ONEDNN_PRIMITIVE_CACHE_CAPACITY','32')
os.environ.setdefault('LRU_CACHE_CAPACITY','1')
import torch
torch.set_num_threads(min(os.cpu_count() or 2,4))
import numpy as np,cv2
from rdkit import Chem,RDLogger
from rdkit.Chem import rdDepictor,Draw
from indigo import Indigo
from molscribe import MolScribe
base=Path(__file__).parent
def split(img,multi,positions=False):
    gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
    if np.median(gray)<100: gray=255-gray;img=255-img
    mask=(gray<205).astype('uint8')
    if mask.sum()<30: raise ValueError('空白或对比度不足')
    boxes=[cv2.boundingRect(mask)]
    if multi:
        k=max(7,int(min(gray.shape)*.055))
        contours,_=cv2.findContours(cv2.dilate(mask,np.ones((k,k),np.uint8)),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        boxes=[]
        for c in contours:
            x,y,w,h=cv2.boundingRect(c)
            a,b,w,h=cv2.boundingRect(mask[y:y+h,x:x+w])
            if min(w,h)>max(12,k*.5) and max(w,h)>k: boxes.append((x+a,y+b,w,h))
        if not boxes or len(boxes)>32: raise ValueError('分区异常，请裁剪或关闭多结构')
        boxes.sort(key=lambda b:(b[1]//k,b[0]))
    for x,y,w,h in boxes:
        if min(w,h)<6: raise ValueError('图片过窄')
        cut=cv2.copyMakeBorder(img[y:y+h,x:x+w],5,5,5,5,cv2.BORDER_CONSTANT,value=(255,)*3)
        yield (cut,(x,y,w,h)) if positions else cut

# Only expand known, single-attachment abbreviations. The first atom is
# the point of attachment. Keep the original atom indices and stereotags.
GROUPS={'BnO':'OCc1ccccc1','COOBn':'C(=O)OCc1ccccc1','CO2Bn':'C(=O)OCc1ccccc1',
        'AcO':'OC(=O)C','OTBDMS':'O[Si](C)(C)C(C)(C)C','OTBS':'O[Si](C)(C)C(C)(C)C',
        'TBSO':'O[Si](C)(C)C(C)(C)C','TBDMSO':'O[Si](C)(C)C(C)(C)C',
        'TBDMS':'[Si](C)(C)C(C)(C)C','TBS':'[Si](C)(C)C(C)(C)C',
        'CONH2':'C(=O)N','N(CH3)2':'N(C)C','NMe2':'N(C)C','Boc':'C(=O)OC(C)(C)C','NHBoc':'NC(=O)OC(C)(C)C','Ph':'c1ccccc1',
        'OMe':'OC','MeO':'OC','Me':'C','Et':'CC','OEt':'OCC','EtO':'OCC',
        'tBu':'C(C)(C)C','OtBu':'OC(C)(C)C','iPr':'C(C)C','Bn':'Cc1ccccc1',
        'OBn':'OCc1ccccc1','Ac':'C(=O)C','OAc':'OC(=O)C','CF3':'C(F)(F)F',
        'COOH':'C(=O)O','CO2H':'C(=O)O','CO2Me':'C(=O)OC','CO2Et':'C(=O)OCC',
        'Cbz':'C(=O)OCc1ccccc1','CN':'C#N','Ts':'S(=O)(=O)c1ccc(C)cc1'}

# Explicit attachment templates only. Do not infer an isomer from a formula.
GROUPS.update({'SAc':'SC(=O)C','AcS':'SC(=O)C','C2H5':'CC','H5C2':'CC',
 'CH3':'C','H3C':'C','Bz':'C(=O)c1ccccc1','OBz':'OC(=O)c1ccccc1',
 'BzO':'OC(=O)c1ccccc1','NHCbz':'NC(=O)OCc1ccccc1','BocHN':'NC(=O)OC(C)(C)C',
 'NHAc':'NC(=O)C','AcHN':'NC(=O)C','NHTs':'NS(=O)(=O)c1ccc(C)cc1',
 'OTs':'OS(=O)(=O)c1ccc(C)cc1','OMs':'OS(=O)(=O)C','Ms':'S(=O)(=O)C',
 'OTf':'OS(=O)(=O)C(F)(F)F','NO2':'[N+](=O)[O-]','O2N':'[N+](=O)[O-]',
 'TMS':'[Si](C)(C)C','OTMS':'O[Si](C)(C)C','TMSO':'O[Si](C)(C)C',
 'N(CH3)2':'N(C)C','(CH3)2N':'N(C)C','Me2N':'N(C)C','NEt2':'N(CC)CC',
 'CH2Ph':'Cc1ccccc1','PhCH2':'Cc1ccccc1','CH2OH':'CO','HOCH2':'CO',
 'COCH3':'C(=O)C','CONMe2':'C(=O)N(C)C','H2NOC':'C(=O)N'})
for short,tail in {'Me':'C','CH3':'C','Et':'CC','C2H5':'CC','iPr':'C(C)C',
                   'tBu':'C(C)(C)C','Bn':'Cc1ccccc1','Ph':'c1ccccc1'}.items():
    for prefix,link in [('COO','C(=O)O'),('CO2','C(=O)O'),('O','O'),('S','S')]:
        GROUPS.setdefault(prefix+short,link+tail)
    if short in ('Me','Et','iPr','tBu','Bn','Ph'):
        GROUPS[short+'O2C']='C(=O)O'+tail

GROUPS.update({
    'PMB':'Cc1ccc(OC)cc1','OPMB':'OCc1ccc(OC)cc1','PMBO':'OCc1ccc(OC)cc1',
    'PPh2':'P(c1ccccc1)c1ccccc1','Ph2P':'P(c1ccccc1)c1ccccc1',
    'F3C':'C(F)(F)F','All':'CC=C','OAll':'OCC=C','AllO':'OCC=C',
    't-Bu':'C(C)(C)C','i-Pr':'C(C)C','s-Bu':'C(C)CC','n-Bu':'CCCC',
    'O-t-Bu':'OC(C)(C)C','CO2t-Bu':'C(=O)OC(C)(C)C','COOt-Bu':'C(=O)OC(C)(C)C',
    'TIPS':'[Si](C(C)C)(C(C)C)C(C)C','OTIPS':'O[Si](C(C)C)(C(C)C)C(C)C',
    'TES':'[Si](CC)(CC)CC','OTES':'O[Si](CC)(CC)CC',
    'TBDPS':'[Si](c1ccccc1)(c1ccccc1)C(C)(C)C','OTBDPS':'O[Si](c1ccccc1)(c1ccccc1)C(C)(C)C',
    'MOM':'COC','OMOM':'OCOC','MOMO':'OCOC','N3':'N=[N+]=[N-]',
    'CHO':'C=O','OHC':'C=O','SO2Me':'S(=O)(=O)C','SO2Ph':'S(=O)(=O)c1ccccc1'
})

GROUPS.update({'Tos':GROUPS['Ts'],'OTos':GROUPS['OTs'],'SO2NH2':'S(=O)(=O)N',
    'SO2Cl':'S(=O)(=O)Cl','SO2NHMe':'S(=O)(=O)NC','SO2NMe2':'S(=O)(=O)N(C)C',
    'Allyl':'CC=C','Alyl':'CC=C','OAllyl':'OCC=C','NMe':'NC','NEt':'NCC'})

# Compose only unambiguous single-attachment fragments. The leading atom
# always connects to the parent, irrespective of the printed text direction.
for short,tail in {'Me':'C','Et':'CC','iPr':'C(C)C','tBu':'C(C)(C)C',
                   't-Bu':'C(C)(C)C','Bn':'Cc1ccccc1','Ph':'c1ccccc1',
                   'CF3':'C(F)(F)F','PMB':'Cc1ccc(OC)cc1'}.items():
    for fmt,head in (('NH{}','N'),('{}HN','N'),('NHCO{}','NC(=O)'),
                     ('NHCO2{}','NC(=O)O'),('CONH{}','C(=O)N'),
                     ('CO{}','C(=O)'),('SO2{}','S(=O)(=O)'),
                     ('NHSO2{}','NS(=O)(=O)'),('OCO{}','OC(=O)')):
        GROUPS.setdefault(fmt.format(short),head+tail)
for name,canonical in {'Me3Si':'TMS','SiMe3':'TMS','Me3SiO':'OTMS','OSiMe3':'OTMS',
                       'SiEt3':'TES','Et3Si':'TES','Et3SiO':'OTES','OSiEt3':'OTES',
                       'SiMe2tBu':'TBS','OSiMe2tBu':'OTBS','tBuMe2SiO':'OTBS',
                       'Tf':'SO2CF3','Piv':'COtBu','OPiv':'OCOtBu','NHPiv':'NHCOtBu'}.items():
    GROUPS[name]=GROUPS[canonical]

BRIDGES={'NMe','NEt','CF2','CCl2','CH2','CHMe','CMe2','SiMe2','SO2'}
GROUPS.update({'CF2':'C(F)F','CCl2':'C(Cl)Cl','CH2':'C','CHMe':'CC','CMe2':'C(C)C',
               'SiMe2':'[Si](C)C','SO2':'S(=O)=O','N2':'[N+]=[N-]'})

def verify_wedges(d,frame):
    """Correct a solid C-H prediction only for two isolated, widening hash bars."""
    atoms=d.get('atoms',[])
    if not d.get('molfile') or not any(a['atom_symbol'].strip('[]')=='H' for a in atoms):return d
    m=Chem.MolFromMolBlock(d['molfile'],removeHs=False)
    if m is None or m.GetNumAtoms()!=len(atoms):return d
    pos=np.array([(a['x'],a['y']) for a in atoms])*(np.array(frame.shape[1::-1])-1)
    fixes=[]
    lines=d['molfile'].splitlines(keepends=True)
    if len(lines)<5 or 'V2000' not in lines[3]:return d
    for line in range(4+len(atoms),4+len(atoms)+m.GetNumBonds()):
        row=lines[line]
        if row[6:12].strip()!='1  1':continue
        i,j=int(row[:3])-1,int(row[3:6])-1
        atom=m.GetAtomWithIdx(i)
        if atom.GetAtomicNum()!=6 or not atom.IsInRing() or atom.GetDegree()!=4:continue
        if m.GetAtomWithIdx(j).GetAtomicNum()!=1:continue
        axis=pos[j]-pos[i];length=np.linalg.norm(axis)
        if length<15:continue
        u=axis/length
        v=np.array([-u[1],u[0]])
        x0,y0=np.maximum(0,np.floor(np.minimum(pos[i],pos[j])-.4*length)).astype(int)
        x1,y1=np.ceil(np.maximum(pos[i],pos[j])+.4*length).astype(int)
        patch=frame[y0:y1,x0:x1]
        ink=(patch.min(axis=2)<190).astype(np.uint8)
        n,lab,stats,_=cv2.connectedComponentsWithStats(ink)
        bars=[]
        for k in range(1,n):
            if not 3<=stats[k,4]<=.07*length**2:continue
            points=np.argwhere(lab==k)[:,::-1]+[x0,y0]-pos[i]
            t=points@u;w=points@v
            if abs(w.mean())>.105*length or not .15<t.mean()/length<.66:continue
            if np.ptp(w)+1<max(2,.09*length,1.28*(np.ptp(t)+1)):continue
            bars.append((t.mean()/length,np.ptp(w)+1,t.min(),t.max()))
        bars.sort()
        if any(a[0]<.42 and .09<b[0]-a[0]<.33 and b[1]>a[1]*1.12
               and b[2]-a[3]>1.45 for a,b in zip(bars,bars[1:])):
            lines[line]=row[:9]+'  6'+row[12:]
            fixes.append(i)
    if not fixes:return d
    corrected=''.join(lines)
    updated=Chem.MolFromMolBlock(corrected,removeHs=False)
    if updated is None:return d
    changed=[a.GetIdx() for a in m.GetAtoms() if a.GetChiralTag()!=updated.GetAtomWithIdx(a.GetIdx()).GetChiralTag()]
    if sorted(changed)!=sorted(fixes):return d
    return dict(d,molfile=corrected,checked_wedges=fixes)


def check_details(d,frame):
    # Verify a missing hashed single bond only between a saturated ring
    # methine and an aromatic carbon. Both the spacing and taper must agree.
    if not d.get('molfile'):return d
    lines=d['molfile'].splitlines(keepends=True)
    atoms=d.get('atoms',[])
    if len(lines)<5 or 'V2000' not in lines[3]:return d
    m=Chem.MolFromMolBlock(d['molfile'],removeHs=False)
    if not m or m.GetNumAtoms()!=len(atoms):return d
    h,w=frame.shape[:2]
    pos=np.array([(a['x']*(w-1),a['y']*(h-1)) for a in atoms])
    stats=None
    # A doubled O in CONH2 needs five separated glyphs and a lowered 2.
    for atom in m.GetAtoms():
        if atom.GetAtomicNum()!=0 or atom.GetDegree()!=1 or Chem.GetAtomAlias(atom)!='COONH2':continue
        x,y=pos[atom.GetIdx()]
        if x<.5*w or x<=pos[atom.GetNeighbors()[0].GetIdx()][0]:continue
        stats=cv2.connectedComponentsWithStats((frame.min(axis=2)<190).astype(np.uint8))[2][1:]
        glyphs=sorted((int(a),int(b),int(c),int(e)) for a,b,c,e,_ in stats
                      if a>=x-.04*w and abs(b+e/2-y)<.065*h and e>=.035*h)
        if len(glyphs)!=5:continue
        H=np.median([g[3] for g in glyphs[:4]])
        if not (H>=12 and abs(glyphs[0][0]+glyphs[0][2]/2-x)<.48*H
                and all(.85*H<=e<=1.15*H and .48*H<c<1.16*H and abs(b+e/2-y)<.23*H for a,b,c,e in glyphs[:4])
                and all(0<=r[0]-l[0]-l[2]<.38*H for l,r in zip(glyphs,glyphs[1:]))
                and .4*H<glyphs[4][3]<.85*H and glyphs[4][1]>y-.1*H):continue
        # Require a closed O between an open C and an open N.
        holes=[]
        for a,b,c,e in glyphs[:4]:
            patch=(frame[b:b+e,a:a+c].min(axis=2)<190).astype(np.uint8)
            contours,_=cv2.findContours(patch,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            holes.append(sum(cv2.contourArea(r)>.09*c*e for r in contours)>1)
        if holes!=[False,True,False,False]:continue
        for k,line in enumerate(lines[:-1]):
            if line.split()==['A',str(atom.GetIdx()+1)] and lines[k+1].strip()=='COONH2':
                lines[k+1]=lines[k+1].replace('COONH2','CONH2')
                d=dict(d,molfile=''.join(lines),glyph_check=True)
    if d['confidence']>=.8:return d
    for k in range(4+len(atoms),4+len(atoms)+m.GetNumBonds()):
        row=lines[k]
        if row[6:12].strip()!='1  0':continue
        i,j=int(row[:3])-1,int(row[3:6])-1
        if m.GetAtomWithIdx(i).GetIsAromatic():i,j=j,i
        a,b=m.GetAtomWithIdx(i),m.GetAtomWithIdx(j)
        if not (a.GetAtomicNum()==b.GetAtomicNum()==6 and a.IsInRing() and a.GetDegree()==3
                and a.GetTotalNumHs()==1 and not a.GetChiralTag() and b.GetIsAromatic()):continue
        delta=pos[j]-pos[i];length=np.linalg.norm(delta)
        if length<32:continue
        u=delta/length
        if stats is None:stats=cv2.connectedComponentsWithStats((frame.min(axis=2)<190).astype(np.uint8))[2][1:]
        bars=[]
        for x,y,dx,dy,size in stats:
            t,v=(np.array([x+dx/2,y+dy/2])-pos[i])@np.array([[u[0],-u[1]],[u[1],u[0]]])/length
            if .09<t<.91 and abs(v)<.075 and 3<=size<=.045*length**2:
                bars.append((t,max(dx,dy),min(dx,dy)))
        bars.sort()
        if not 4<=len(bars)<=10:continue
        gaps=np.diff([t for t,_,_ in bars])
        widths=[dx for _,dx,_ in bars]
        if (min(gaps)<.055 or max(gaps)>1.4*min(gaps) or bars[-1][0]-bars[0][0]<.45
            or min(widths)*1.65>max(widths) or abs(np.corrcoef(range(len(bars)),widths)[0,1])<.94
            or sum(dx>=dy*1.6 for _,dx,dy in bars)<3):continue
        # V2000 takes the first atom as the narrow end. Reversing
        # a wedge to place the stereocentre first reverses its depth.
        depth=6 if widths[0]<widths[-1] else 1
        lines[k]=f'{i+1:3}{j+1:3}  1{depth:3}'+row[12:]
        test=Chem.MolFromMolBlock(''.join(lines),removeHs=False)
        if test and test.GetAtomWithIdx(i).GetChiralTag():
            d=dict(d,molfile=''.join(lines),checked_wedges=d.get('checked_wedges',[])+[i])
            m=test
        else:lines[k]=row
    return d

def recover_taper(d,frame):
    # Only a missing wedge from a ring methine to an aromatic nitrogen.
    # Estimate thickness from antialiased intensity, not a single threshold.
    if not d.get('molfile') or not any(a['atom_symbol']=='N' for a in d.get('atoms',())):return d
    rows=d['molfile'].splitlines(keepends=True)
    if len(rows)<5 or 'V2000' not in rows[3]:return d
    m=Chem.MolFromMolBlock(d['molfile'],removeHs=False)
    if not m or m.GetNumAtoms()!=len(d['atoms']):return d
    pos=np.array([(x['x'],x['y']) for x in d['atoms']])*(np.array(frame.shape[1::-1])-1)
    for k in range(4+m.GetNumAtoms(),4+m.GetNumAtoms()+m.GetNumBonds()):
        row=rows[k]
        if row[6:12].strip()!='1  0':continue
        i,j=int(row[:3])-1,int(row[3:6])-1
        if m.GetAtomWithIdx(i).GetAtomicNum()==7:i,j=j,i
        a,b=m.GetAtomWithIdx(i),m.GetAtomWithIdx(j)
        if not (a.GetAtomicNum()==6 and a.IsInRing() and a.GetTotalNumHs()==1 and not a.GetChiralTag()
                and b.GetAtomicNum()==7 and b.GetIsAromatic() and not m.GetBondBetweenAtoms(i,j).IsInRing()):continue
        v=pos[j]-pos[i];L=np.linalg.norm(v)
        if L<18:continue
        axis=v/L
        span=max(4,int(.22*L))
        xy=pos[i]+np.linspace(.17,.6,12)[:,None,None]*v+np.arange(-span,span+1)[None,:,None]*[-axis[1],axis[0]]
        vals=1-cv2.remap(frame.min(2),xy.astype('float32'),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=255)/255.
        widths=vals.sum(1)
        if (min(widths)<.8 or widths.max()<.11*L or np.ptp(widths)<1.1 or np.max(vals[:,[0,-1]])>.18
            or abs(np.corrcoef(widths,np.arange(12))[0,1])<.9):continue
        u,t=widths[:3].mean(),widths[-3:].mean()
        if max(u,t)<1.6*min(u,t):continue
        if u>t:
            # A reverse taper into the ring can use conflicting drawing
            # conventions. Do not introduce an absolute assignment.
            d=dict(d,uncertain_taper=True)
            continue
        rows[k]=f'{i+1:3}{j+1:3}  1  1'+row[12:]
        upd=Chem.MolFromMolBlock(''.join(rows),removeHs=False)
        if upd and upd.GetAtomWithIdx(i).GetChiralTag():
            d=dict(d,molfile=''.join(rows),taper=True)
            m=upd
        else:rows[k]=row
    return d

def prepare_prediction(d):
    if not d.get('molfile'):return
    m=Chem.MolFromMolBlock(d['molfile'],removeHs=False)
    if m is None or m.GetNumBonds()<1 or m.GetNumHeavyAtoms()<2:return
    # Two different aliases both read as dummy atoms during MOL parsing.
    # Recover a lost wedge before expanding them, without altering other tags.
    if m.GetNumAtoms()==len(d.get('atoms',[])):
        for center in m.GetAtoms():
            if center.GetAtomicNum()!=6 or center.GetChiralTag() or center.GetDegree()!=3:continue
            idx=center.GetIdx()
            labels_at={Chem.GetAtomAlias(a) for a in center.GetNeighbors() if a.GetAtomicNum()==0}
            if len(labels_at)<2 or not labels_at.issubset(GROUPS):continue
            wedges=[b for b in d.get('bonds',[]) if idx in b['endpoint_atoms'] and b['bond_type'] in ('solid wedge','dashed wedge')]
            if len(wedges)!=1:continue
            edge=wedges[0]
            i,j=edge['endpoint_atoms']
            target=j if i==idx else i
            if m.GetAtomWithIdx(target).GetDegree()!=1:continue
            solid=(edge['bond_type']=='solid wedge')==(idx==i)
            # Use a temporary V2000 copy to orient the wedge at the centre.
            rows=d['molfile'].splitlines(keepends=True)
            if 'V2000' not in rows[3]:continue
            for k in range(4+m.GetNumAtoms(),4+m.GetNumAtoms()+m.GetNumBonds()):
                row=rows[k]
                if {int(row[:3])-1,int(row[3:6])-1}!={i,j} or row[6:12].strip()!='1  0':continue
                rows[k]=f'{idx+1:3}{target+1:3}  1{1 if solid else 6:3}'+row[12:]
                tmp=Chem.MolFromMolBlock(''.join(rows),removeHs=False,sanitize=False)
                if tmp and tmp.GetAtomWithIdx(idx).GetChiralTag():
                    center.SetChiralTag(tmp.GetAtomWithIdx(idx).GetChiralTag())
                    d=dict(d,alias_wedge=True)
                break
    rw=Chem.RWMol(m)
    unshare(d,rw,[])
    labels=[]
    orphans=[]
    # Only ignore one unattached margin label beside an intact major fragment.
    frags=Chem.GetMolFrags(m)
    if len(frags)==2 and min(map(len,frags))==1 and max(map(len,frags))>=10:
        idx=min(frags,key=len)[0]
        a=m.GetAtomWithIdx(idx)
        if a.GetAtomicNum()==0 and Chem.GetAtomAlias(a) in GROUPS and len(d.get('atoms',[]))==m.GetNumAtoms():
            p=d['atoms'][idx]
            if min(p['x'],1-p['x'],p['y'],1-p['y'])<.055 and not (a.GetFormalCharge() or a.GetIsotope() or a.GetAtomMapNum()):
                d=dict(d,margin_label=Chem.GetAtomAlias(a))
                orphans.append(idx)
    for atom in m.GetAtoms():
        idx=atom.GetIdx()
        if atom.GetAtomicNum()==1 and atom.GetDegree()==0 and not (
            atom.GetIsotope() or atom.GetFormalCharge() or atom.GetAtomMapNum()):
            orphans.append(idx)
        if atom.GetAtomicNum()!=0:continue
        label=Chem.GetAtomAlias(atom)
        if label.startswith('(') and label.endswith(')') and label[1:-1] in GROUPS:
            label=label[1:-1]
        if label=='OAlI' and atom.GetDegree()==1 and atom.GetNeighbors()[0].GetAtomicNum()==6:
            # Preserve the uncertain reading for inspection in the result.
            label='OAll'
            d=dict(d,allyl_check=True)
        if label=='NC' and atom.GetDegree()==1 and len(d.get('atoms',[]))==m.GetNumAtoms():
            # Left-facing NC has its carbon adjacent to the parent bond.
            other=atom.GetNeighbors()[0].GetIdx()
            if d['atoms'][other]['x']-d['atoms'][idx]['x']>.025:
                d=dict(d,reverse_cn=True)
                label='CN'
        if label=='O.' and atom.GetDegree()==1 and atom.GetBonds()[0].GetBondType()==Chem.BondType.DOUBLE and atom.GetNeighbors()[0].GetAtomicNum()==6:
            rw.ReplaceAtom(idx,Chem.Atom(8))
            labels.append('O.')
            continue
        if label not in GROUPS:continue
        if atom.GetDegree()!=(2 if label in BRIDGES else 1):continue
        if label=='N2':
            if atom.GetNeighbors()[0].GetAtomicNum()!=6 or atom.GetBonds()[0].GetBondType()!=Chem.BondType.DOUBLE:continue
        elif label in ('NMe','NEt','MeN','EtN') and atom.GetIsAromatic() and all(b.GetIsAromatic() for b in atom.GetBonds()):pass
        elif any(b.GetBondType()!=Chem.BondType.SINGLE for b in atom.GetBonds()):continue
        group=Chem.MolFromSmiles(GROUPS[label])
        rw.ReplaceAtom(idx,group.GetAtomWithIdx(0))
        if atom.GetIsAromatic():rw.GetAtomWithIdx(idx).SetIsAromatic(True)
        mapping=[idx]+[rw.AddAtom(a) for a in list(group.GetAtoms())[1:]]
        for bond in group.GetBonds():
            rw.AddBond(mapping[bond.GetBeginAtomIdx()],mapping[bond.GetEndAtomIdx()],bond.GetBondType())
        labels.append(label)
    for idx in reversed(orphans):rw.RemoveAtom(idx)
    result=rw.GetMol()
    Chem.SanitizeMol(result)
    result=Chem.RemoveHs(result)
    Chem.AssignStereochemistry(result,cleanIt=True,force=True)
    if labels:
        # Recompute coordinates for new atoms. Never silently substitute a carbon.
        rdDepictor.Compute2DCoords(result)
    fragments=len(Chem.GetMolFrags(result))
    unknown=any(a.GetAtomicNum()==0 for a in result.GetAtoms())
    score=float(d['confidence'])-.14*unknown
    if not math.isfinite(score):return
    return score,d,result,labels,orphans,unknown,fragments

from quill import review,add_groups
add_groups(GROUPS)
_fmoc='C(=O)OCC1c2ccccc2-c2ccccc21'
GROUPS.update({'Fmoc':_fmoc,'FmocHN':'N'+_fmoc,'NHFmoc':'N'+_fmoc,
               'iBu':'CC(C)C','i-Bu':'CC(C)C','SO3-':'S(=O)(=O)[O-]',
               'Bzl':'Cc1ccccc1','OBzl':'OCc1ccccc1','SBzl':'SCc1ccccc1',
               'BzlO':'OCc1ccccc1','BzlS':'SCc1ccccc1'})
BRIDGES.update(('MeN','EtN'))

from stereo09 import audit,unshare,read_alkyl_label
def recognize(model,img,clean,alternatives=None):
    candidates=[]
    def attempt(frame):
        try:
            d=recover_taper(check_details(verify_wedges(model.predict_image(frame,True,True),frame),frame),frame)
            try:
                revised=audit(d,img if abs(frame.shape[1]*img.shape[0]-img.shape[1]*frame.shape[0])<=max(img.shape[:2]) else frame)
                item=prepare_prediction(revised)
            except (ValueError,RuntimeError,TypeError,IndexError,KeyError,OverflowError,cv2.error):
                item=None
            if not item:item=prepare_prediction(d)
            if item:
                item[1]['input_scale']=frame.shape[1]/img.shape[1]
                candidates.append(item)
        except (RuntimeError,ValueError,IndexError,KeyError,TypeError,OverflowError):
            return
    attempt(img)
    if not candidates or candidates[0][0]<.81 or candidates[0][4] or candidates[0][5] or candidates[0][6]>1:
        # Preserve faint coloured atom labels and hashed wedges before resizing.
        ink=(img.min(axis=2)<195)
        if .001<ink.mean()<.45:
            attempt((~ink).astype(np.uint8)[:,:,None].repeat(3,2)*255)
        for factor in (.55,.35):
            if min(img.shape[:2])*factor>=36:
                attempt(cv2.resize(img,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA))
    # A detached text line can be a scheme reagent. Require an identical
    # main graph on a second crop before accepting any such separation.
    if candidates and all(c[5] for c in candidates):
        ink=img.min(axis=2)<195
        for c in sorted(candidates,key=lambda c:-c[0]):
            if c[6]!=2 or c[4]:continue
            parts=sorted(Chem.GetMolFrags(c[2],asMols=True),key=lambda m:m.GetNumAtoms())
            if parts[0].GetNumAtoms()!=1 or parts[1].GetNumAtoms()<10:continue
            label=Chem.GetAtomAlias(parts[0].GetAtomWithIdx(0))
            if label not in GROUPS:continue
            positions=[a['y'] for a in c[1]['atoms'] if a['atom_symbol'].strip('[]')==label]
            if not positions or max(positions)<.78:continue
            h=len(img)
            gaps=np.flatnonzero(~ink.any(axis=1))
            gaps=gaps[(gaps>.62*h)&(gaps<(max(positions)-.04)*h)]
            if not len(gaps):continue
            cut=int(gaps[-1])
            stats=cv2.connectedComponentsWithStats(ink[cut:].astype(np.uint8))[2][1:]
            glyphs=[(y,dy) for x,y,dx,dy,n in stats if dy>.05*h and n>=5]
            if len(glyphs)<4 or np.ptp([y+dy/2 for y,dy in glyphs])>.04*h:continue
            count=len(candidates)
            attempt(img[:cut].copy())
            if len(candidates)>count:
                extra=candidates.pop()
                if not extra[5] and Chem.MolToSmiles(extra[2])==Chem.MolToSmiles(parts[1]):
                    candidates.append((extra[0],dict(extra[1],caption=True),*extra[2:]))
            break
    if not candidates:
        alt,note=review(None,img,0.,GROUPS,BRIDGES)
        if alt is None:raise ValueError('无有效结构，请放大后单独框选')
        return alt,Draw.MolToImage(alt,size=(650,380)),note
    # Prefer a structure independently reproduced across different scales.
    from collections import Counter
    votes=Counter(Chem.MolToSmiles(c[2]) for c in candidates)
    supported=set()
    def rank(c):
        score=c[0]+min(2,votes[Chem.MolToSmiles(c[2])]-1)*.045
        # Severe downsampling can merge a dashed wedge into a solid or a
        # double bond. Prefer a reproduced full-resolution stereograph.
        if (c[1].get('input_scale',1)<.45 and votes[Chem.MolToSmiles(c[2])]==1
            and any(votes[Chem.MolToSmiles(x[2])]>=2 and x[0]>=c[0]-.16
                    and not x[5] and x[6]==1 and x[1].get('input_scale',1)>=.5
                    and len(Chem.FindMolChiralCenters(x[2]))>=2 for x in candidates)):
            score-=.13
        if (c[1].get('input_scale',1)<.65 and votes[Chem.MolToSmiles(c[2])]==1
            and any(votes[Chem.MolToSmiles(x[2])]>=2 and x[0]>=c[0]-.16
                    and len(Chem.FindMolChiralCenters(x[2]))>=2
                    and Chem.MolToSmiles(x[2],False)==Chem.MolToSmiles(c[2],False)
                    for x in candidates)):
            score-=.085
        # A lone neutral halogen may be a misread glyph. Prefer an independently
        # predicted intact molecule only when it matches the rest exactly.
        return score+(.105 if Chem.MolToSmiles(c[2]) in supported else 0)
    for c in candidates:
        if c[6]==2 and c[4]:
            parts=sorted(Chem.GetMolFrags(c[2],asMols=True),key=lambda part:part.GetNumAtoms())
            small,core=parts
            atom=small.GetAtomWithIdx(0)
            if (small.GetNumAtoms()==1 and atom.GetAtomicNum() in (9,17,35,53)
                    and not atom.GetFormalCharge() and not atom.GetIsotope()
                    and all(not a.GetFormalCharge() for a in core.GetAtoms())
                    and Chem.MolToSmiles(core) in votes):
                supported.add(Chem.MolToSmiles(core))
    # Prefer an independently reproduced neutral graph if an apparent
    # iodide is just a horizontal stroke clipped at the margin, or a
    # detached R/S annotation sits beside a stereocentre.
    verified=set()
    for c in candidates:
        if c[6]!=2 or c[5]:continue
        small,core=sorted(Chem.GetMolFrags(c[2],asMols=True),key=lambda x:x.GetNumAtoms())
        key=Chem.MolToSmiles(core)
        if small.GetNumAtoms()!=1 or key not in votes or core.GetNumAtoms()<10:continue
        if any(a.GetFormalCharge() for a in core.GetAtoms()):continue
        atom=small.GetAtomWithIdx(0)
        if atom.GetIsotope() or atom.GetAtomMapNum():continue
        model_atoms=c[1]['atoms']
        attached={i for b in c[1]['bonds'] for i in b['endpoint_atoms']}
        for idx,p in enumerate(model_atoms):
            if idx in attached:continue
            if atom.GetAtomicNum()==53 and p['atom_symbol']=='[I-]' and (p['x']>.95 or p['x']<.05):
                h,w=img.shape[:2]
                x,y=round(w*p['x']),round(h*p['y'])
                patch=img[max(0,y-h//20):y+h//20+1,max(0,x-w//20):x+w//20+1]
                _,_,dx,dy=cv2.boundingRect((patch.min(axis=2)<190).astype(np.uint8))
                if 0<dy<=dx/4:verified.add(key)
            if atom.GetAtomicNum()==16 and not atom.GetFormalCharge() and p['atom_symbol']=='S':
                if any('@' in q['atom_symbol'] and math.hypot(q['x']-p['x'],q['y']-p['y'])<.15 for q in model_atoms):
                    verified.add(key)
    supported.update(verified)
    score,d,m,labels,orphans,unknown,fragments=max(candidates,key=rank)
    if alternatives is not None:
        alternatives.extend(c[2] for c in candidates if c[0]>=max(.60,score-.09) and not any(c[3:6]) and c[6]==1)
    if not (labels or orphans or unknown) and fragments==1:
        try:
            change=read_alkyl_label(m,d['atoms'],img,candidates,_fmoc)
            if change:
                replacement,label=change
                rdDepictor.Compute2DCoords(replacement)
                m=replacement
                d=dict(d,extended_label=label)
        except (RuntimeError,ValueError,IndexError,cv2.error):
            pass
    chosen,check=review(m,img,float(d['confidence']),GROUPS,BRIDGES,atoms=d.get('atoms'))
    if chosen is not m:
        if Chem.FindMolChiralCenters(chosen,includeUnassigned=True):check+=' 复核手性'
        return chosen,Draw.MolToImage(chosen,size=(650,380)),check
    if clean:rdDepictor.Compute2DCoords(m)
    # Highlight by model index only when atom indices are unchanged.
    notes=[check] if check else []
    if d.get('extended_label'):notes.append('复核末端基团 '+d['extended_label'])
    if d.get('shared_review'):notes.append('复核共用楔键，远端保留未指定')
    if d.get("local_stereo"):
        notes.append(f"复核楔键校正（{len(d['local_stereo'])} 处）")
    if d.get('uncertain_taper'):notes.append('碳氮楔键方向不明，请人工确认')
    if d.get('taper'):notes.append('复核补识别的碳氮楔键')
    if d.get("checked_wedges"):notes.append("复核虚楔校正")
    if Chem.MolToSmiles(m) in verified:notes.append('复核边缘线段或构型标记')
    if d.get('alias_wedge'):notes.append('复核缩写邻位楔键')
    if d.get('reverse_cn'):notes.append('复核 NC 连接方向')
    if d.get('caption'):notes.append('复核已排除的下方文字行')
    if d.get('allyl_check'):notes.append('复核 OAlI 是否为 OAll')
    if d.get('glyph_check'):notes.append('复核字形校正 CONH2')
    if unknown:notes.append('复核未知缩写')
    if labels:notes.append('复核展开 '+','.join(labels))
    if 'CF2' in labels:notes.append('复核氟原子数量')
    if d.get('margin_label'):notes.append('复核忽略的边缘孤立缩写 '+d['margin_label'])
    elif orphans:notes.append('复核孤立氢')
    if fragments>1:notes.append('复核分片')
    if score<.65:notes.append('复核低分')
    if len({Chem.MolToSmiles(c[2]) for c in candidates if c[0]>=score-.1})>1:notes.append('复核候选差异')
    centers=Chem.FindMolChiralCenters(m,includeUnassigned=True)
    if centers:
        unassigned=sum(tag=='?' for _,tag in centers)
        if unassigned>=3 and any(len(r)==6 and sum(m.GetAtomWithIdx(i).GetAtomicNum()==8 for i in r)==1 and
                                  sum(i in r and tag=='?' for i,tag in centers)>=3 for r in m.GetRingInfo().AtomRings()):
            notes.append('复核糖环投影')
        notes.append('复核手性'+(f'（{unassigned} 处未指定）' if unassigned else ''))
    low=[];bonds=[]
    if fragments>1 or any(a.GetNumRadicalElectrons() for a in m.GetAtoms()):
        notes.append('复核电荷、游离原子及缺失基团')
    if len(d['atoms'])==m.GetNumAtoms() and not labels and not orphans:
        low=[i for i,a in enumerate(d['atoms']) if a['confidence']<.85]
        for b in d['bonds']:
            if b['confidence']<.85:
                bond=m.GetBondBetweenAtoms(*b['endpoint_atoms'])
                if bond:bonds.append(bond.GetIdx())
    conflict=[a.GetIdx() for a in m.GetAtoms() if a.HasProp('_QuillConflict')]
    if conflict:
        low=sorted(set(low+conflict))
    if low or bonds:notes.append('复核标色处')
    pic=Draw.MolToImage(m,size=(650,380),highlightAtoms=low,highlightBonds=bonds,highlightAtomColors={i:(1.0,.65,.17) for i in conflict})
    return m,pic,' '.join(notes+[format(d['confidence'],'.0%')])


def arrange(mols):
    out=None
    cols=math.ceil(math.sqrt(len(mols)))
    sizes=[]
    for m in mols:
        a=m.GetConformer().GetPositions()[:,:2].copy()
        lengths=[np.linalg.norm(a[b.GetBeginAtomIdx()]-a[b.GetEndAtomIdx()]) for b in m.GetBonds()]
        a*=1.5/max(.01,np.median(lengths))
        sizes.append(a-(a.min(0)+a.max(0))/2)
    w,h=np.max([np.ptp(a,axis=0) for a in sizes],0)+6
    for i,m in enumerate(mols):
        n=Chem.Mol(m)
        for j,(x,y) in enumerate(sizes[i]):
            n.GetConformer().SetAtomPosition(j,(float(x+i%cols*w),float(y-i//cols*h),0.))
        out=n if out is None else Chem.CombineMols(out,n)
    return out

def export(mols,path,retry=True):
    if any(a.GetAtomicNum()==0 for mol in mols for a in mol.GetAtoms()):raise ValueError("未解析缩写，请使用 SDF 复核")
    m=arrange(mols)
    ind=Indigo()
    data=ind.loadMolecule(Chem.MolToMolBlock(m,forceV3000=m.GetNumAtoms()>999)).cdxml()
    # Scale Indigo coordinates to a desktop drawing with a 20 pt bond length.
    import xml.etree.ElementTree as ET
    doc=ET.fromstring(data)
    doc.set("BondLength","20")
    doc.set("CaptionFont","3")
    page=doc.find("page")
    points=[el for el in page.iter() if el.get("p")]
    xy=np.array([[float(z) for z in el.get("p").split()] for el in points])
    xy=(xy-xy.min(0))*(20/45)+42
    for el,(x,y) in zip(points,xy):el.set("p",f"{x:.3f} {y:.3f}")
    width,height=np.ceil(xy.max(0)+42).astype(int)
    page.set("BoundingBox",f"0 0 {width} {height}")
    page.set("WidthPages",str(math.ceil(width/520)))
    page.set("HeightPages",str(math.ceil(height/700)))
    frag=page.find("fragment")
    if len(mols)>1 and len(page.findall("fragment"))==1 and all(c.tag in ("n","b") for c in frag):
        nodes=frag.findall("n")
        if len(nodes)==m.GetNumAtoms():
            page.remove(frag)
            new_id=max(int(el.get("id","0")) for el in doc.iter())+len(nodes)+100
            start=0
            for i,mol in enumerate(mols):
                block=ET.SubElement(page,"fragment",id=str(new_id+i))
                subset=nodes[start:start+mol.GetNumAtoms()]
                ids={el.get("id") for el in subset}
                block.extend(subset)
                block.extend(b for b in frag.findall("b") if b.get("B") in ids and b.get("E") in ids)
                start+=len(subset)
    data='<?xml version="1.0" encoding="UTF-8"?>\n'+ET.tostring(doc,encoding="unicode")
    back=Chem.MolsFromCDXML(data,sanitize=False,removeHs=False)
    if sum(x.GetNumBonds() for x in back)!=m.GetNumBonds() or sum(x.GetNumAtoms() for x in back)!=m.GetNumAtoms():raise ValueError('导出前后原子或键数不一致')
    try:
        canon=lambda x: sorted(Chem.MolToSmiles(x).split('.'))
        for b in back:Chem.SanitizeMol(b)
        warn=canon(m)!=sorted(s for b in back for s in canon(b))
    except Exception:warn=True
    if warn and any(any(a.GetChiralTag() for a in part.GetAtoms()) for part in mols):
        # A fresh 2D layout can put the stereobond on an unshared edge.
        # A second failed round trip must go through the existing SDF fallback.
        if not retry:raise ValueError('手性结构回读不一致，已转 SDF 复核')
        copies=[Chem.Mol(part) for part in mols]
        for part in copies:rdDepictor.Compute2DCoords(part)
        return export(copies,path,False)
    path.write_text(data,encoding='utf8')
    return warn

def run(job):
    config=json.loads((job/'job.json').read_text(encoding='utf-8-sig'))
    result=Path(config['out'])
    if config.get('ai'):
        import fusion,vision
        try:config['_vision']=vision.settings()
        except Exception:config['_vision']={}
    torch.manual_seed(0)
    model=MolScribe(str(base/'model.pt'))
    if config.get('scheme',False):
        import scheme
        return scheme.run(job,config,model,recognize,export)
    groups=[];reviews={};owners={};outputs={}
    for i in range(config['count']):
        print(i,flush=True)
        notes=[];ms=[];pics=[];assist=None
        try:
            img=cv2.imdecode(np.fromfile(job/f'{i}.png',dtype=np.uint8),1)[:,:,::-1]
            if config.get('ai'):
                assist=fusion.Review(config['_vision'],job,i,img[:,:,::-1],'multi' if config['multi'] else 'single',export)
            if assist:
                reviews[i]=assist;outputs[i]=[]
            drafts=[]
            for cut,box in split(img,config['multi'],True):
                choices=[] if assist else None
                try:
                    m,pic,note=recognize(model,cut,config['clean'],choices)
                except Exception as e:
                    traceback.print_exc()
                    m=pic=None;note='失败 '+str(e)[:55]
                drafts.append((m,pic,note,box,choices))
            if assist:
                try:assist.revise(img[:,:,::-1],[fusion.suggestion(m,options,b) for m,_,_,b,options in drafts])
                except Exception:assist.error='初稿无法提交'
            for j,(m,pic,note,_,_) in enumerate(drafts,1):
                if assist:
                    chosen=assist.pick(j,m)
                    if chosen is not m:
                        try:
                            pic=Draw.MolToImage(chosen,size=(650,380))
                            assist.changed(j,fusion.canon(m),fusion.canon(chosen))
                            note='AI 辅助修正，须复核' if m is not None else 'AI 补识，须复核'
                            m=chosen
                        except Exception:pass
                notes.append(note)
                if m is not None:
                    ms.append(m);pics.append(np.asarray(pic))
                    if assist:owners[id(m)]=i
            if ms:
                cv2.imencode('.png',np.vstack(pics)[:,:,::-1])[1].tofile(job/f'{i}.out.png')
                groups.append((i,ms))
        except Exception as e:
            traceback.print_exc();notes.append('失败 '+str(e)[:55])
        (job/f'{i}.txt').write_text('  '.join(notes),encoding='utf8')
    if config['merge']:
        safe=[m for _,ms in groups for m in ms if not any(a.GetAtomicNum()==0 for a in m.GetAtoms())]
        pending=[(i,[m for m in ms if any(a.GetAtomicNum()==0 for a in m.GetAtoms())]) for i,ms in groups]
        groups=([(-1,safe)] if safe else [])+[(i,ms) for i,ms in pending if ms]
    for i,ms in groups:
        name='ChemScanQuill' if i<0 else f'ChemScanQuill-{i+1:03}'
        try:
            file=result/(name+'.cdxml')
            if export(ms,file):print('CHECK '+name,flush=True)
        except Exception:
            traceback.print_exc(); print('ERROR '+name,flush=True)
            file=result/(name+'.sdf')
            file.write_text(''.join(Chem.MolToMolBlock(m)+'$$$$\n' for m in ms),encoding='utf8')
        if reviews:
            parts={}
            for idx,m in enumerate(ms):parts.setdefault(owners[id(m)],[]).append(idx)
            for source,indices in parts.items():outputs[source].append((file,indices,len(ms)))
    for i,review in reviews.items():
        file=job/f'{i}.txt'
        title=review.finish(result,outputs[i])
        file.write_text(title+'  '+file.read_text(encoding='utf8'),encoding='utf8')
if __name__=='__main__':run(Path(sys.argv[1]))




