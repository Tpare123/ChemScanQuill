import numpy as np,cv2
def repair(objects,frame):
    # A horizontal shaft can sever a semicircle exactly at the tangent.
    # Accept a joint fit only if the original image supports the complete arc.
    drop=set()
    for n,(t,box,a) in enumerate(objects):
        if t!='arc' or a.get('style')!='Full' or a.get('opposed'):continue
        x,y,w,h=box
        if h<32 or abs(w-h)>.17*h:continue
        for j,(kind,bb,b) in enumerate(objects):
            if j in drop or kind!='arrow' or not b.get('style','').startswith('Half'):continue
            l,r,u,v=bb
            if abs(y-r)>.07*h or abs(v-h)>.11*h or abs(w-u)>.17*h:continue
            if min(abs(x+w-l),abs(l+u-x))>.26*h:continue
            up=a['head'][1]>y+h/2
            side=y if up else y+h
            if not any(k=='arrow' and d.get('style')=='Full' and abs(d['tail'][1]-side)<5 and abs(d['head'][1]-side)<5 and min(d['head'][0],d['tail'][0])<max(l,x)<max(d['head'][0],d['tail'][0]) for k,c,d in objects):continue
            cy=(y+h+r+v)*.5-1 if up else (y+r)*.5
            tx=l if l<x else l+u-1
            hx=a['head'][0];cx=(tx+hx)/2;radius=abs(hx-tx)/2
            if radius<10:continue
            th=np.linspace(.02,3.12,120)
            xx=(cx+radius*np.cos(th)).round().astype(int)
            yy=(cy+radius*np.sin(th)*(-1 if up else 1)).round().astype(int)
            if xx.min()<0 or yy.min()<0 or xx.max()>=frame.shape[1] or yy.max()>=frame.shape[0]:continue
            ink=cv2.dilate((frame.min(2)<190).astype('uint8'),np.ones((5,5),'uint8'))
            if ink[yy,xx].mean()<.94:continue
            a.update(tail=[tx,cy],head=[hx,cy],center=[cx,cy],sweep=179.99 if (hx>tx)==up else -179.99,tangent=True)
            objects[n]=('arc',(min(x,l),min(y,r),max(x+w,l+u)-min(l,x),max(h,v)),a)
            drop.add(j)
            break
    return [o for i,o in enumerate(objects) if i not in drop]
