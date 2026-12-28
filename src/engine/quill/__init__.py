"""Local second opinions. A missing optional pack never disables MolScribe."""
from pathlib import Path
from functools import lru_cache
import traceback
from rdkit import Chem
from rdkit.Chem import rdDepictor,Draw
from .fusion import choose,parse_text,key,add_groups,valid

root=Path(__file__).parent
@lru_cache(maxsize=1)
def glyph():
    from .glyph_cpu import Glyph
    return Glyph(root)

def predict(which,img):
    if which=='glyph':return glyph().predict(img)
    from .sight_cpu import predict as sight_predict
    return sight_predict(img)

def needs_check(m,score):
    if not valid(m) or score<.85 or m.GetNumHeavyAtoms()>=15:return True
    if any(a.GetAtomicNum() in (14,15,16,53) or a.GetIsotope() or a.GetChiralTag() for a in m.GetAtoms()):return True
    if any(a.IsInRing() and a.GetAtomicNum()==8 for a in m.GetAtoms()):return True
    return any(b.GetBondType()==Chem.BondType.DOUBLE and
               (b.GetEndAtom().GetAtomicNum()!=8 and b.GetBeginAtom().GetAtomicNum()!=8) for b in m.GetBonds())

def review(a,img,score,groups,bridges,provider=predict,atoms=None):
    if not needs_check(a,score):return a,''
    options=[];failed=False;raw=''
    for which in ('glyph','sight'):
        try:
            raw,probs=provider(which,img)
            try:m=parse_text(raw,groups,bridges)
            except (ValueError,RuntimeError,IndexError):m=None
            if which=='glyph' and valid(a) and key(m)==key(a) and not any(
                b.GetBondType()==Chem.BondType.DOUBLE and not b.GetStereo() and
                b.GetEndAtom().GetDegree()>1 and b.GetBeginAtom().GetDegree()>1 for b in a.GetBonds()):
                return a,''
            options.append(m)
        except Exception:
            traceback.print_exc()
            failed=True
            options.append(None)
    if failed:return a,'复核辅助模型未完成'
    try:
        selected,note=choose(a,*options,raw,score,min(probs,default=0.0),groups,img,atoms)
        if selected is not a:
            rdDepictor.Compute2DCoords(selected)
            return selected,'复核多模型结果 '+note
        if valid(a):
            from stereo09 import flag_conflicts
            count=flag_conflicts(a,[m for m in options if valid(m)])
            if count:
                note=(note+' ' if note else '')+f'复核橙色手性分歧（{count} 处）'
        return a,note
    except Exception:
        traceback.print_exc()
        return a,'复核模型分歧'
