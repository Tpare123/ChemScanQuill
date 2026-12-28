"""Local evidence for caption punctuation, branch diagrams and metal labels."""
import re,cv2
import numpy as np
from xml.etree import ElementTree as ET
from tinytext import BASE,read
from layout import center, METAL

def improve(rows,l,frame):
    import unicodedata
    # Only rescore uncertain chemical text. Keep the original Greek letters and indices.
    indexes=[i for i,(b,v,s,g) in enumerate(rows) if len(v)>=3 and b[2]>b[3]*1.3 and
             (re.search(r'C[I1]|[A-Z]\d0|[23].?\+|:\d|[0-9]C[lI]|[A-Za-z]0\b',v) or s<.93)]
    def crop(b):
        x,y,w,h=b
        return frame[y:y+h,x:x+w].min(2)
    try:alt=read([crop(rows[i][0]) for i in indexes],BASE/'small6.onnx') if indexes else []
    except Exception:alt=[]  # Optional ONNX runtime failures vary by provider.
    for i,(q,prob) in zip(indexes,alt):
        box,v,s,g=rows[i]
        q=unicodedata.normalize('NFKC',q)
        if prob<.90:continue
        if 'CI' in v and 'Cl' in q:
            v=re.sub(r'(?<=[MH])CI(?=[^a-z]|$)','Cl',v)
        if '2O' in q:v=re.sub(r'\b(Ag|H|Na|K)20\b',r'\g<1>2O',v)
        if re.match(r'^(Fe|Cu|Co|Ni|Sm|Ru)\d[+]',q) and v.startswith(q[:3]) and '+' in v:
            v=re.sub(r'^([A-Z][a-z]\d)[}\]]?\+',r'\1+',v)
            if v.startswith(q):s=max(s,prob)
        rows[i]=box,v,s,g
    # Include separated i dots and paired delimiters when tightly adjacent to a line.
    st=cv2.connectedComponentsWithStats((l>0).astype('uint8'))[2]
    for i,(box,v,s,g) in enumerate(rows):
        x,y,w,h=box
        if s<.87 or h<8 or w<2*h:continue
        ratio=bool(re.search(r'\d:\d',v))
        prefix=bool(re.match(r'^i{1,3}\)\s*',v))
        if not (ratio or prefix or v.count('(')!=v.count(')')):continue
        for left in [True,False]:
            if left and not (prefix or v.count(')')>v.count('(')):continue
            if not left and v.count('(')<=v.count(')'):continue
            a,b=(max(0,x-int(.52*h)),x) if left else (x+w,min(l.shape[1],x+w+int(.52*h)))
            extra=set(int(k) for k in np.unique(l[y:y+h,a:b]) if k and k not in g and st[k,0]>=a and st[k,0]+st[k,2]<=b and st[k,1]>=y-1 and st[k,1]+st[k,3]<=y+h+1)
            if not extra:continue
            if left and prefix and len(extra)==2:
                e=st[list(extra)]
                if e[:,2].max()>.24*h or np.ptp(e[:,0])>1 or e[:,3].min()>.28*h or not .38*h<e[:,3].max()<.78*h:continue
                v='i'+v
            elif len(extra)==1:
                u,t,c,d,n=st[next(iter(extra))]
                if not (.85*h<=d<=1.1*h and .18*h<c<.47*h):continue
                # Curvature must face into the caption.
                pos=np.nonzero(l[t:t+d,u:u+c]==next(iter(extra)))
                dx=pos[1][abs(pos[0]-d/2)<d*.16].mean()-pos[1][abs(pos[0]-d/2)>d*.32].mean()
                if not (dx<-.21*c if left else dx>.21*c):continue
                v='('+v if left else v+')'
            else:continue
            g=g|extra
            e=st[list(g)];x,y=map(int,e[:,:2].min(0));w,h=map(int,(e[:,:2]+e[:,2:4]).max(0)-[x,y])
        rows[i]=(x,y,w,h),v,s,g
    return rows

def runs_for(value,runs,mask):
    if re.fullmatch(r'(Fe|Ni|Cu|Co|Ru|Sm)\d\+(?:\(OH\))?L[nm]?',value):
        return [(c,64 if j in (2,3) else 32 if c in 'nm' and j>3 else 0) for j,c in enumerate(value)]
    if re.fullmatch(r'Sm[iIl1"]{1,3}',value):
        st=cv2.connectedComponentsWithStats(mask.astype('uint8'))[2][1:]
        high=[r for r in st if r[0]>.68*mask.shape[1] and r[1]+r[3]<.76*mask.shape[0] and r[2]<r[3]*.36]
        if len(high) in (2,3):return [('S',0),('m',0)]+[('I',64)]*len(high)
    if re.search(r'\d:\d',value):
        for m in re.finditer(r'\d+(?::\d+)+',value):
            if len(runs)==len(value):runs[m.start():m.end()]=[(c,0) for c in m.group()]
    return runs
