"""Cross-check one image at a time. Never take executable or CDXML from a model."""
import re,json,tempfile,subprocess
from pathlib import Path
import vision
from rdkit import Chem
from rdkit.Chem import rdDepictor,Draw

def canon(m):
    return Chem.MolToSmiles(m,canonical=True,isomericSmiles=True) if m is not None else ''

def parsed(s):
    if not isinstance(s,str) or not 1<=len(s)<=700 or not s.isascii() or re.search(r'[\s|*>~{}]',s):return
    p=Chem.SmilesParserParams();p.parseName=False;p.allowCXSMILES=False
    m=Chem.MolFromSmiles(s,p)
    if m is None or not 2<=m.GetNumHeavyAtoms()<=160 or m.GetNumBonds()<1:return
    if any(a.GetAtomicNum() in (0,18) or a.GetAtomicNum()>103 or a.GetAtomMapNum() for a in m.GetAtoms()):return
    return m

def trusted(m,export,job):
    if len(Chem.GetMolFrags(m))!=1 or any(a.GetNumRadicalElectrons() or a.GetAtomicNum() not in (1,5,6,7,8,9,14,15,16,17,35,53) for a in m.GetAtoms()):return False
    rdDepictor.Compute2DCoords(m)
    with tempfile.TemporaryDirectory(dir=job) as tmp:
        file=Path(tmp)/'proof.cdxml'
        if export([m],file):return False
        back=Chem.MolsFromCDXML(file.read_text(encoding='utf8'))
        return len(back)==1 and canon(back[0])==canon(m)

import io,hashlib
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher
from collections import Counter


def clean(s,limit=500):
    if not isinstance(s,str) or not s.strip() or len(s)>limit:raise ValueError()
    s=' '.join(s.split())
    if not s.isprintable():raise ValueError()
    s.encode('utf8')
    return s

def assessment(answer):
    score=answer['score']
    if score is None:raise vision.Unavailable('AI 无法判定 · '+clean(answer['summary']))
    if type(score) not in (int,float) or not 0<=score<=100:raise ValueError()
    level={'high':'高','medium':'中','low':'低'}[answer['confidence']]
    summary=clean(answer['summary'],1200)
    rows=answer['differences'];areas=answer['uncertain']
    if type(rows)!=list or type(areas)!=list or len(rows)+len(areas)>150:raise ValueError()
    rows=[{k:clean(r[k]) for k in ('location','source','output','issue')} for r in rows]
    areas=[clean(v) for v in areas]
    if (score==100 and (rows or areas)) or (score<100 and not rows and not areas):raise ValueError()
    return dict(score=score,confidence=level,summary=summary,differences=rows,uncertain=areas)

def failure(e):
    if isinstance(e,vision.Unavailable):return str(e)
    if isinstance(e,(TimeoutError,subprocess.TimeoutExpired)):return '请求超时'
    if isinstance(e,OSError):return '连接或文件不可用'
    return '返回格式无效'

def suggestion(m,alts,box):
    base=canon(m)
    choices=list(dict.fromkeys(canon(v) for v in alts if v is not None))
    return dict(kind='molecule',box=list(map(int,box)),smiles=base,
                alternatives=[s for s in choices if s and s!=base][:6])

def replaceable(local,m,options):
    if local is None:return True
    if canon(local)==canon(m):return False
    # Do not silently change a stereocentre, E/Z, formal charge or isotope.
    for graph in (local,m):
        if (Chem.FindMolChiralCenters(graph,includeUnassigned=True) or
            any(b.GetStereo()!=Chem.BondStereo.STEREONONE for b in graph.GetBonds()) or
            any(a.GetIsotope() or a.GetFormalCharge() or a.GetAtomicNum()==0 for a in graph.GetAtoms())):return False
    target=canon(m)
    if target in options:return True
    # Outside local alternatives, accept only one verifiable substitution or
    # order change. Replay the edit on a copy to prove all connectivity survives.
    if not 3<=local.GetNumAtoms()==m.GetNumAtoms()<=96 or local.GetNumBonds()!=m.GetNumBonds():return False
    for atoms in (True,False):
        def labels(g):
            return [a.GetAtomicNum() for a in g.GetAtoms()] if atoms else [b.GetBondType() for b in g.GetBonds()]
        a,b=labels(local),labels(m)
        old=list((Counter(a)-Counter(b)).elements())
        new=list((Counter(b)-Counter(a)).elements())
        if len(old)!=1 or len(new)!=1:continue
        if not atoms and Chem.BondType.AROMATIC in (old[0],new[0]):continue
        for i,label in enumerate(a):
            if label!=old[0]:continue
            trial=Chem.Mol(local)
            if atoms:trial.GetAtomWithIdx(i).SetAtomicNum(new[0])
            else:trial.GetBondWithIdx(i).SetBondType(new[0])
            if not Chem.SanitizeMol(trial,catchErrors=True) and canon(trial)==target:return True
    return False

def read_output(path,indices,total):
    raw=path.read_bytes()
    data=dict(format=path.suffix[1:],sha256=hashlib.sha256(raw).hexdigest())
    if indices is None:
        root=ET.fromstring(raw)
        if root.find('page') is None:raise ValueError()
        # Preserve arrows, labels, atom/bond IDs, steps, styles and unresolved outlines.
        data['cdxml']=raw.decode('utf8')
        return data,[]
    if path.suffix=='.sdf':
        mols=list(Chem.ForwardSDMolSupplier(io.BytesIO(raw)))
    else:
        # Read fragments in document order; RDKit may reorder whole-document results.
        root=ET.fromstring(raw)
        frags=root.findall('./page/fragment')
        if total>1 and len(frags)!=total:raise ValueError()
        if total==1:mols=list(Chem.MolsFromCDXML(raw.decode('utf8')))
        else:
            mols=[None]*total
            for k in indices:
                part=ET.Element('CDXML')
                ET.SubElement(part,'page').append(frags[k])
                one=Chem.MolsFromCDXML(ET.tostring(part,encoding='unicode'))
                if len(one)!=1:raise ValueError()
                mols[k]=one[0]
    if len(mols)!=total or any(mols[k] is None for k in indices):raise ValueError()
    selected=[mols[k] for k in indices]
    data['structures']=[dict(index=k+1,smiles=canon(mols[k])) for k in indices]
    return data,selected

def depiction(mols):
    if not mols or len(mols)>24:return None
    pic=Draw.MolsToGridImage(mols,molsPerRow=min(3,len(mols)),subImgSize=(490,340))
    pic.thumbnail((1600,1750))
    buf=io.BytesIO();pic.save(buf,format='PNG')
    return buf.getvalue()

class Review:
    def __init__(self,cfg,job,i,frame,mode,export):
        self.cfg=cfg;self.job=job;self.i=i;self.mode=mode;self.export=export
        self.shape=list(frame.shape[:2][::-1])
        self.provider={'codex':'Codex','agy':'Antigravity','dsh':'DeepSeek Harness','api':cfg.get('model','API')}.get(cfg.get('kind'),'AI')
        self.edits={};self.changes=[];self.error=''
    def revise(self,frame,draft):
        self.draft=draft
        for j,r in enumerate(draft,1):r['id']=j
        try:
            print('AI '+str(self.i),flush=True)
            obj=dict(mode=self.mode,size=self.shape,regions=draft)
            edits=vision.predict(self.cfg,frame,'revise',self.job,obj)['edits']
            if type(edits)!=list or len(edits)>len(draft):raise ValueError()
            good={}
            for e in edits:
                idx=e['id']
                if type(idx)!=int or not 1<=idx<=len(draft) or idx in good:raise ValueError()
                clean(e['reason'])
                if sum(k in e for k in ('smiles','text','reverse'))!=1:raise ValueError()
                good[idx]=e
            self.edits=good
        except Exception as exc:
            self.error='初稿修正失败 · '+failure(exc)
            self.cfg.setdefault('_halt',failure(exc))
    def pick(self,j,local):
        edit=self.edits.get(j)
        if not edit:return local
        try:
            m=parsed(edit.get('smiles'))
            if m is None or not replaceable(local,m,self.draft[j-1].get('alternatives',())):return local
            if not trusted(m,self.export,self.job):return local
            return m
        except Exception:return local
    def changed(self,j,before,after):
        self.changes.append(dict(id=j,before=before,after=after,reason=clean(self.edits[j]['reason'])))
    def apply_scheme(self,frame,entries,sheet,tmp,options):
        draft=[]
        for e in entries:
            d={k:e[k] for k in ('kind','value','style','smiles','head','tail','both') if k in e}
            d['box']=list(map(int,e['box']))
            if id(e) in options:d.update(options[id(e)][0])
            draft.append(d)
        self.revise(frame,draft)
        nodes={n.get('id'):n for n in sheet.page}
        for j,edit in self.edits.items():
            e=entries[j-1];node=nodes.get(e.get('id'))
            try:
                if id(e) in options:
                    _,local,old=options[id(e)]
                    m=self.pick(j,local)
                    if m is local or not old:continue
                    ids=sheet.molecule(m,e['box'],self.export,tmp)
                    for el in old:sheet.page.remove(el)
                    self.changed(j,canon(local),canon(m))
                    e.clear();e.update(box=tuple(draft[j-1]['box']),kind='molecule',ids=ids,
                        smiles=canon(m),review=True,note='AI 辅助修正，须核对')
                elif e['kind']=='text' and node is not None and node.tag=='t':
                    value=clean(edit['text'],180);old=e['value']
                    if value==old or SequenceMatcher(None,old,value).ratio()<.55:continue
                    scripts={c:(v,face) for face,chars in [(32,'₀₁₂₃₄₅₆₇₈₉₊₋'),(64,'⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻')] for c,v in zip(chars,'0123456789+-')}
                    runs=[scripts.get(c,(c,0)) for c in value]
                    sheet.text(value,e['box'],runs)
                    sheet.page.remove(node)
                    e.update(value=value,id=str(sheet.i),review=True)
                    self.changed(j,old,value)
                elif (e['kind']=='arrow' and node is not None and node.tag=='arrow' and edit.get('reverse') is True
                      and e.get('style')=='Full' and not any(k in e for k in ('via','bend','branch','center')) and not e.get('both')):
                    head,tail=node.attrib['Head3D'],node.attrib['Tail3D']
                    node.attrib.update(Head3D=tail,Tail3D=head,BoundingBox=' '.join(tail.split()[:2]+head.split()[:2]))
                    e['head'],e['tail']=e['tail'],e['head']
                    self.changed(j,'直箭头','反向直箭头')
            except Exception:continue
    def finish(self,out,outputs):
        result=dict(provider=self.provider,mode=self.mode,changes=self.changes,score=None,confidence='未评估',
                    differences=[],uncertain=[],files=[],error=self.error)
        try:
            if not outputs:result['error']='没有可供终审的导出文件'
            if not result['error']:
                parts=[];mols=[]
                try:
                    for path,indices,total in outputs:
                        part,ms=read_output(path,indices,total)
                        result['files'].append(dict(file=path.name,sha256=part.pop('sha256'),indices=indices))
                        parts.append(part);mols.extend(ms)
                    frame=vision.cv2.imdecode(vision.np.fromfile(self.job/f'{self.i}.png',dtype=vision.np.uint8),1)
                    if frame is None:raise ValueError()
                except Exception:raise vision.Unavailable('无法完整回读成品或定位对应结构')
                try:preview=depiction(mols)
                except Exception:preview=None
                print('FINAL '+str(self.i),flush=True)
                result.update(assessment(vision.predict(self.cfg,frame,'final',self.job,dict(mode=self.mode,files=parts),preview)))
        except Exception as exc:
            result['error']='成品终审失败 · '+failure(exc)
            self.cfg.setdefault('_halt','终审未完成，请核对原服务')
        if result['score'] is None:
            title='AI 未评估 · 查看原因'
            lines=[title,result['error'],'请人工核对。未显示本地估算值。']
        else:
            title=f"AI 匹配 {result['score']}% · {result['confidence']}置信"
            lines=[title,'成品与原图对照   ·   '+self.provider,result['summary'],
                'AI 估计的还原程度，可能遗漏错误。置信等级由 AI 自评。','','分歧详情']
            if not result['differences']:lines.append('AI 未报告明确分歧。')
            for k,r in enumerate(result['differences'],1):
                lines.extend([f"{k}. {r['location']}   {r['issue']}",'原图   '+r['source'],'成品   '+r['output']])
            if result['uncertain']:lines.extend(['','无法确认',*result['uncertain']])
        lines.extend(['','初稿修正记录'])
        for c in self.changes:lines.append(f"区域 {c['id']}  {c['before'] or '未识别'} → {c['after']}   {c['reason']}")
        if not self.changes:lines.append('未自动改动本地初稿。')
        if self.edits.keys()-{c['id'] for c in self.changes}:lines.append('部分建议未通过本地检查，已保留对应初稿。')
        try:
            (self.job/f'{self.i}.ai.txt').write_text('\n'.join(lines),encoding='utf8')
            (Path(out)/f'ChemScanQuill-{self.i+1:03}.ai.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
        except OSError:return 'AI 报告保存失败'
        return title
