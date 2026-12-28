"""Optional local PP-OCR recognition for small Latin scientific captions."""
from pathlib import Path
from functools import lru_cache
import cv2, numpy as np
import sys,re
BASE=Path(__file__).resolve().parent/'ocr_cpu'
@lru_cache(maxsize=2)
def engine(path):
    if str(BASE) not in sys.path:sys.path.insert(0,str(BASE))
    import onnxruntime as ort
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1
    opt.inter_op_num_threads=1;opt.enable_cpu_mem_arena=False;opt.enable_mem_pattern=False
    opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    session=ort.InferenceSession(str(path),opt,providers=['CPUExecutionProvider'])
    chars=['']+session.get_modelmeta().custom_metadata_map['character'].splitlines()+[' ']
    return session,chars

def read(images,path):
    net,chars=engine(path)
    out=[('',0.) for im in images]
    bins={}
    for i,im in enumerate(images):
        h,w=im.shape[:2]
        if min(h,w)<3 or w/h>32:continue
        p=max(1,round(h*.12))
        g=cv2.copyMakeBorder(im,p,p,p,p,cv2.BORDER_CONSTANT,value=255)
        width=max(4,round(48*g.shape[1]/g.shape[0]))
        cap=max(160,((width+79)//80)*80)
        bins.setdefault(cap,[]).append((i,g,width))
    for cap,group in bins.items():
        for k in range(0,len(group),8):
            batch=group[k:k+8]
            X=np.zeros((len(batch),3,48,cap),np.float32)
            for j,(i,g,w) in enumerate(batch):
                X[j,:,:,:w]=cv2.resize(g,(w,48),interpolation=cv2.INTER_CUBIC).astype(np.float32)/127.5-1
            probs=net.run(None,{net.get_inputs()[0].name:X})[0]
            for (i,_,_),p in zip(batch,probs):
                ids=p.argmax(-1)
                keep=(ids!=0)&(ids!=np.r_[-1,ids[:-1]])
                v=''.join(chars[z] for z in ids[keep]).strip()
                if v:out[i]=(v,round(float(p.max(-1)[keep].mean()),4))
    return out

def combine(images,windows,alternate=None):
    if not images:return [],''
    try:
        extra=alternate or {}
        neural=read(images+list(extra.values()),BASE/'en5.onnx')
        restored=set()
        for i,candidate in zip(extra,neural[len(images):]):
            value,score=candidate
            base,prob=neural[i]
            if score>=.94 and score>prob+.015 and len(value)>=.8*len(base):
                neural[i]=candidate
                restored.add(i)
    except Exception as exc:
        return [(v,dict(engine='windows')) for v in windows],'轻量文字模型不可用，已回退 '+type(exc).__name__
    out=[]
    for i,(im,win,(rec,score)) in enumerate(zip(images,windows,neural)):
        # Preserve Chinese and known formatted captions. The English model
        # is useful for mixed-case names and tightly set numbers.
        chinese=bool(re.search(r'[\u3400-\u9fff]{2,}',win))
        high=score>=.94 or (score>=.84 and (not win or im.shape[0]<=12))
        use=bool(rec and high and not chinese and len(rec)<=160)
        if win and len(rec)<.59*len(win) and score<.988:use=False
        if win and im.shape[0]>=17 and ('₂' in win or re.fullmatch(r'(?:LiBH4|Br2|R[1-9]|H2O|CH2Cl2)',win)):use=False
        if '°' in win and '°' not in rec:use=False
        if score>=.94 and rec and len(rec)>4 and rec.isascii() and im.shape[0]<12:use=True
        if rec and score>.82 and 'O' in rec and re.sub(r'(?<=[PCNS])0(?=[2-6])','O',win)==rec:use=True
        if win and '%' in win and '%' in rec and len(re.findall(r'\d',rec))<len(re.findall(r'\d',win)):use=False
        if win and not re.search('[A-Za-z0-9]',rec):use=False
        if len(rec)==1 and score<.97:use=False
        if re.fullmatch(r'\d+([.,]\d+)?%?',win) and re.fullmatch(r'\d+([.,]\d+)?%?',rec) and score<.99:use=False
        if len(re.findall(r"[\u3400-\u9fff]",win))>=2 and not re.search(r"[A-Za-z0-9]",win):use=False
        chosen=rec if use else win
        chosen=re.sub(r'(?<=\d)\s*[*º°]\s*C\b',' °C',chosen)
        if chosen:chosen=re.sub(r'(?<=\d)(?=equiv\b|mol%)',' ',chosen)
        out.append((chosen,dict(engine='PP-OCRv5' if use else 'windows',originalCrop=i in restored,windows=win,neural=rec,neuralScore=score,
                               review=bool(not chinese and score<.9 and rec!=win))))
    return out,''
