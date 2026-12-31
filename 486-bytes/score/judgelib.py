"""Shared by the judge trainer and the scorer: glyph -> picture, the judge net, and running a candidate program.
Coordinates everywhere: x-height = 1, baseline y = 0, y grows downward (as in the pen data and in SVG)."""
import re,sys,subprocess,numpy as np,torch,torch.nn as nn
KEEP=[c for c in map(chr,range(33,123)) if c.isalnum() or c in "!',-.?"]          # the 68 characters
LOW="acemnorsuvwxz"                                                                # letters that define baseline and x-height
# Decided before any result was seen: these are the same shape at the same size, so either answer counts.
GROUPS=[{"0","O"},{"I","l"}]
SAME={c:next((g for g in GROUPS if c in g),{c}) for c in KEEP}
W_,H_,PX=30,38,.09;X0,Y0=-W_*PX/2,-2.4                                             # picture frame: x in [-1.35,1.35], y in [-2.4,1.02]
NS,NP=8,20                                                                         # strokes per glyph (padded), points per stroke
def resample(s,n=NP):
    s=np.asarray(s,float).reshape(-1,2)
    if len(s)==1:return np.repeat(s,n,0)
    d=np.r_[0,np.cumsum(np.hypot(*np.diff(s,axis=0).T))]
    if d[-1]<1e-9:return np.repeat(s[:1],n,0)
    u=np.linspace(0,d[-1],n);return np.c_[np.interp(u,d,s[:,0]),np.interp(u,d,s[:,1])]
def pack(strokes):
    """list of strokes (already normalised) -> [NS,NP,2], centred on the middle of its width, unused strokes parked far away"""
    st=sorted(strokes,key=lambda q:-len(q))[:NS] if len(strokes)>NS else strokes
    a=np.concatenate(st)[:,0];m=(a.min()+a.max())/2;P=np.full((NS,NP,2),50.,"f4")
    for i,q in enumerate(st):P[i]=resample(q)-[m,0]
    return P
_G=None
def raster(P,sig=.075,bs=96):
    """[N,NS,NP,2] -> [N,H,W] soft ink picture"""
    global _G
    if _G is None:
        yy,xx=torch.meshgrid(torch.arange(H_)*PX+Y0+PX/2,torch.arange(W_)*PX+X0+PX/2,indexing="ij");_G=torch.stack([xx.reshape(-1),yy.reshape(-1)],1)
    P=torch.as_tensor(P,dtype=torch.float32);sig=torch.as_tensor(sig,dtype=torch.float32).expand(len(P)) if not torch.is_tensor(sig) else sig;O=[]
    for i in range(0,len(P),bs):
        p=P[i:i+bs];a=p[:,:,:-1].reshape(len(p),1,-1,2);d=p[:,:,1:].reshape(len(p),1,-1,2)-a;g=_G[None,:,None,:]-a
        t=((g*d).sum(-1)/(d*d).sum(-1).clamp_min(1e-9)).clamp(0,1);r=((g-t[...,None]*d)**2).sum(-1).min(-1).values
        O.append(torch.exp(-r/(2*sig[i:i+bs,None]**2)).reshape(-1,H_,W_))
    return torch.cat(O)
def net(C=len(KEEP)):
    c=lambda i,o:[nn.Conv2d(i,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU()]
    return nn.Sequential(*c(1,24),*c(24,24),nn.MaxPool2d(2),*c(24,48),*c(48,48),nn.MaxPool2d(2),*c(48,96),nn.MaxPool2d(2),nn.Flatten(),nn.Dropout(.3),nn.Linear(96*4*3,256),nn.ReLU(),nn.Dropout(.3),nn.Linear(256,C))
def load_judge(p="judge.pt"):
    J=net();J.load_state_dict(torch.load(p));J.eval();return J
@torch.no_grad()
def read(J,P):
    return torch.cat([J(raster(P[i:i+512])[:,None]).argmax(1) for i in range(0,len(P),512)]).numpy()
NUM=re.compile(r"-?(?:\d+\.?\d*|\.\d+)(?:e-?\d+)?")
def parse(svg):
    """every pen-down run in the program's output, as an array of points. Understands d='M x,y x,y' with any separators, several M per path, optional L."""
    S=[]
    for a,b,c in re.findall(r"""\bd=(?:'([^']*)'|"([^"]*)"|([^\s>]*))""",svg):
        for part in re.split("M",a or b or c)[1:]:
            v=[float(t) for t in NUM.findall(part)]
            if len(v)>=2:S.append(np.array(v[:len(v)//2*2]).reshape(-1,2))
    return S
WRAP="import random,sys;random.seed(int(sys.argv[2]));exec(compile(open(sys.argv[1]).read(),sys.argv[1],'exec'))"
def run_prog(prog,text,seed,cmd=None):
    """run the actual program (python: seeded through the shared random module, nothing else touched) and return its stdout"""
    r=subprocess.run(cmd or [sys.executable,"-I","-c",WRAP,prog,str(seed)],input=text+"\n",capture_output=True,text=True,timeout=600)
    if r.returncode:raise RuntimeError(prog+": "+r.stderr[-800:])
    return r.stdout
def glyphs(prog,chars,N,seedbase,runner=run_prog):
    """N samples of each character, from the program's own output. One run per character: the character repeated N times."""
    from concurrent.futures import ThreadPoolExecutor
    def one(c):
        S=parse(runner(prog,c*N,seedbase+ord(c)));assert S and len(S)%N==0,(prog,c,len(S));k=len(S)//N
        return [S[i*k:(i+1)*k] for i in range(N)]
    with ThreadPoolExecutor(8) as ex:return dict(zip(chars,ex.map(one,chars)))
def normalise(G):
    """treat the program as one more writer: baseline and x-height from its own lowercase letters, exactly as for the real writers"""
    lo=[c for c in LOW if c in G];b=np.median([np.concatenate(g)[:,1].max() for c in lo for g in G[c]]);h=np.median([np.ptp(np.concatenate(g)[:,1]) for c in lo for g in G[c]])
    return {c:[[(q-[0,b])/h for q in g] for g in gs] for c,gs in G.items()},float(b),float(h)
def evaluate(J,prog,N,seedbase,chars=KEEP,runner=run_prog):
    G,b,h=normalise(glyphs(prog,chars,N,seedbase,runner));R={"prog":prog,"N":N,"seedbase":seedbase,"baseline":b,"xheight":h,"char":{}};ok=st=0;sp=[];wg=[];M={}
    for c in chars:
        P=np.stack([pack(g) for g in G[c]]);pr=[KEEP[i] for i in read(J,P)];s=np.mean([p==c for p in pr]);l=np.mean([p in SAME[c] for p in pr])
        # spread between samples: 8 points per stroke by index, left edge at 0, std over samples
        Q=np.stack([np.concatenate([q[np.linspace(0,len(q)-1,8).round().astype(int)] for q in g])-[np.concatenate(g)[:,0].min(),0] for g in G[c]]);sd=float(Q.std(0).mean())
        # wiggle: total turning (radians) per unit of stroke, strokes longer than .3 only
        tv=[];
        for g in G[c][:60]:
            for q in g:
                r=resample(q,24);d=np.diff(r,axis=0);L=np.hypot(*d.T).sum()
                if L>.3:a=np.unwrap(np.arctan2(d[:,1],d[:,0]));tv.append(np.abs(np.diff(a)).sum())
        wr=sorted(set(pr)-SAME[c],key=lambda x:-pr.count(x))[:2]
        R["char"][c]={"strict":float(s),"lenient":float(l),"spread":sd,"turn":float(np.mean(tv)) if tv else 0.,"as":"".join(wr)};ok+=l;st+=s;sp.append(sd);wg+=tv
        M[c]=np.mean([np.concatenate([q[np.linspace(0,len(q)-1,16).round().astype(int)] for q in g])-[np.concatenate(g)[:,0].min(),0] for g in G[c]],0)
    R.update(lenient=float(ok/len(chars)),strict=float(st/len(chars)),spread=float(np.mean(sp)),turn=float(np.mean(wg)));return R,M
def compare(R,M,R0,M0):
    """candidate against the reference run: score gap, worst characters, drift of the average shape"""
    cs=[c for c in R["char"] if c in R0["char"]];d={c:R["char"][c]["lenient"]-R0["char"][c]["lenient"] for c in cs}
    dr={c:float(np.sqrt(((M[c]-M0[c])**2).sum(1)).max()) if M[c].shape==M0[c].shape else -1 for c in cs}
    l0=np.mean([R0["char"][c]["lenient"] for c in cs]);s0=np.mean([R0["char"][c]["spread"] for c in cs]);t0=R0["turn"]
    worst=sorted(cs,key=d.get)[:6];far=sorted(cs,key=lambda c:-dr[c])[:6]
    return dict(lenient=R["lenient"],ref=float(l0),gap=float(R["lenient"]-l0),strict=R["strict"],spread_ratio=float(R["spread"]/s0),turn_ratio=float(R["turn"]/t0),
                worst=[(c,round(R["char"][c]["lenient"],2),round(R0["char"][c]["lenient"],2),R["char"][c]["as"]) for c in worst],
                unreadable=[c for c in cs if R["char"][c]["lenient"]<.5 and R0["char"][c]["lenient"]-R["char"][c]["lenient"]>.1],
                drift_max=[(c,round(dr[c],3)) for c in far],drift_mean=float(np.mean([v for v in dr.values() if v>=0])))
