"""A handwritten page from noise: a tiny diffusion model in plain NumPy.

write(text, seed, zoom=3, width=440) returns a picture of the text (0 = paper, 1 = ink), written in one hand.
A new seed is a new hand. match(picture, char) finds the seed whose hand is closest to one handwritten character.
This is model.py (3746 bytes) with longer names and comments. check.py tests that both draw the same pages.

The model never touches pixels. For every letter its state is 21 numbers:
    slant, width, pen weight, a pen-up number, an order number, and 8 pen points (x and y in turn) in the order they are written.
The 8 points are two strokes: one of 6 points and one of 2. The order number says which is written first (a stem or bar
first, or last); the pen-up number says whether the 2-point stroke is drawn at all.
The state starts as random numbers. One small network (21 state numbers and the time -> 40 units -> 21 numbers,
plus one row per character; 3920 weights, each one of nine levels) is applied 32 times, and every call moves the state a
little further from noise towards a letter. Only then is the pen path drawn. Here the denoising is also the writing: each pen point has its own clock, so the points settle one after another in pen order.

Learned: the weights. Everything else on this page is set by hand: letter sizes, spacing, line breaks, the punctuation
dabs, how much of the start noise a page shares, the limits on width and pen weight, the two joining rules.
The order of the pen points comes from the letter templates the training paths were fitted with, not from recorded pens.
"""
from numpy import *


def write(text, seed, zoom=3, width=440):
    # The weights. One character holds two of them: its code is a + 9*b (plus a multiple of 81 that keeps it printable),
    # and the two weights are a-4 and b-4. Rows: 21 for the state numbers, 1 for the time, 55 for the characters, 21 for the outputs.
    weights = resize(frombuffer(rb'8PCxjgux[F8|Fe|0Lq]oL-B}u].JMmJxMK;K6V|gU<mjA]PKi{2L:gL/K/1yOPByHMzL{he/0:D`qzg5VITNNqN6.7SSWZ.-Mhpn}uLXtW6Nq/Ia{CdI5OI{t\<yeYs{SNGo>jJD5SqiN1urL{IC@I5F:}502/[KWe429S/c29L>h{pMLWiu2xswLz\KiMcmyvVJuP4LjQQlb9K-e<QbtLtJ@k8u`Mq61KSKKJQ0ur4LxiMnRIl[Ny]ZZRSZos6PUGK>9xVZ1gHiIOWJTwgS?LHKWo175H12HzV1L|9}2;J^udWQU9HfxbPUTPdz>;ypQR8GHoI0?MbSHT00Mk}HwP\8=lyz_EP4qf5`2KJCeUyH{Rd6qLAz^HHmz^IP8=BKL7`:Kth>6hx=9/ci}L-|.ru=l6YunZ5685}dwyE}f.ONJ4}g;O59/Mo}vtgc8j|G.k0W9uwKnNL\Pw.Qiu0ydvcPSlLq{b2|[ToJO[z|2KmVwQwz;cs<{:nEzFmc}JMJjbZb;p3WnU/x=xM=xxuJL?4|NGDAytI7ZYDwhz?==u/MHk\|65czbT`O^K-24KB9EZM:yPNjNEr?G{.LLspa1XSv}M=a|Ri=iG0TsjV29K`9o0?B}pNLOnu:JLNz7sx2hbI-PJewopZGSy_;X/GVVx/LuqD}vglwgK2R/jqxb0x-NH{\qjtKm82GVKClWxrB:lHejLK>xI>UB8io2M@qhZxvjU;y.xgpOx[rHohvuixME/6d7JPM;`]^jSd^\cg>LDkg=wVNEY8{}x^OG?cCe4UbWP>kA-BdMO10kfLwf0Kp}U93]p8hhLBIwiU<M/1Jd?pM}b3d>PubsXu5EP>tt_Q5=z`2<}tx}hiH?coNPtMGGGtPs2<-zl}3SyY5kJjG]QZn21gxttPPOy/?JpdN{Ig}KmN^3nn}Nx8cJ2C:YJ/Y;fLyY}-weeILT^{-CQO?QvMGkgP{1}vuY.rMWpUzy<]<OT}8[PEOILAJgMYNST^5KJy}HodFK041GAW02b}:WQ1PJO4sTGJH9qnkT\5gzQdypHKvDgGE-YbxP0}vBcCN8DuO.x/}z;tOT^.;9P35PoT5LU8{18Kj}qYWU6J5qjHbWGp.J7/iULh-/-VsQL{<NwOkij[<jVrNa4YYPSp8/}:cgyKMd7iEjoLheL8s1:zVYwp5PNp4Y:_r7>}{\yw-o}tM6_nOFyPYSXUYNYbY=5pWPUzJOJTODSkIJlVRPIUKGH>xyJ?ePTiushXqSGEw1RP\SV;\0n}FH7KLrA|aPI1skYL4g/[TTRq[Y5T}`pYrpRpK/YK1LC>PfNeYNYXSCQz]O>dHJ<JUQP?2g7|X4w8XsVQxKIIYEbiSFlRJP?atW4wQk>XKWh0N8yKr;}pU_a5X.T;/sSVzOkYLMlg:U|cKZPe2KCRUUzTUzVYYXMHs_KWbGPM2VZPYqMY_}NKXYrxKXsPYyMUFqvjJILR`KJ3KKPSTncWRMKYYYL0pYXUUFYWP4MXhKcMVSMy2YJUNjKPyWu_St;k5}SM\PYNHYtHU\^XC0TLM}MTVmLPtC1_PXKPV\H`LTJ>KWQAkeJkIOuNYJSiKLYQbQ{dND{YBwQeQ1wJ<}WSA=\QP3BMJzUQG45KX9TuSR>Dn5iOIAcLUY5Y:TTX5ySMN9}^qsIKXzLtLLYXLL5MJrMiHU5Y1x?L:e-W2zvweFyHJkLJ2x@UYJzsKWP}k|wHTJT>JKRA4{PRU>mu5WNKOUWV5z}:OP/SKQYPHbKl3k}UYKRYCIJXRT-JYHUKPPh?DXdJMXR>P6KPX2HVUNJKVIQPXHg-SV}nPSJLY/<PDPYUXBJSHZ\BX_mMPF;VcgQGz/LY}YyXYJ?QpVUL0}>OPaMTQJUIN=IokJVY3eTMMcrH{KXB}IHRJLynL]SYbWpxO>LJPfYTUOKPwqUkUdRGUPWkDM>H.;nPRTx>2OVRvURFPGKPY','b')//[[1],[9]]%9-4,(98,40))
    # Punctuation is not generated: each mark is one straight dab of the pen, given as its two ends (x + iy, y down, 0 = baseline).
    marks={46:(0j,0j),44:(1-1j,4j),39:(1-20j,-16j),45:(-8j,6-8j),33:(-20j,-6j)}
    # Start noise of one letter: the five leading numbers get more than the pen points.
    noise=lambda rng: rng.normal(0,r_[5*[.2],16*[.1]])
    # The hand: six numbers drawn once per page. Three are mixed into every letter's start noise (slant, width, pen weight),
    # the others set the line's slope, the letter spacing and the size of the writing.
    rng=random.default_rng(seed)
    hand=rng.normal(size=6)
    pen_x=9
    line_y=0
    radius=1.53
    strokes=[]
    text=text.encode()
    for at,code in enumerate(text):
        # Which of the 55 character classes. c o s v w x z have no shape of their own: the capital is written at lowercase height.
        label=b'0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghijklmnpqrtuy'.find(code-32*(code in b'cosvwxz'))
        is_mark=code in marks
        if(label<0)>is_mark:    # a space, a line break or a character the model cannot write
            pen_x+=10
            if(code==10)|(pen_x+16*len((text[at+1:].split()+[b''])[0])>width):    # new line at a line break, or when the next word would not fit (16 units per character is the guess)
                pen_x=9+3*abs(rng.normal())
                line_y+=34
            continue
        if pen_x>width+60:    # a word that runs far past the margin is broken
            pen_x=9
            line_y+=34
        if is_mark:    # a punctuation mark: 33 samples along its dab (! gets a dot on the baseline too)
            path=r_[linspace(*marks[code],33),0][:33+(code<34)]
            drop=path.imag.max()
            jitter=zeros(6)
        else:
            # 1. Start from noise. Part of it is new for every letter, part is the same for every copy of this character on
            #    the page (so a hand has its own way of writing each letter), and slant, width and pen weight share the hand's numbers.
            jitter=noise(rng)
            state=jitter*.81+noise(random.default_rng([seed,code]))*.59
            state[:3]=state[:3]*[.23,.91,.32]+hand[:3]*[.3,.15,.19]
            kind=1    # kind of letter for the typesetting: 1 = full height (capitals, digits)
            if code>96:    # lowercase: 0 x-height, 1 ascender, 2 descender, 3 j, 4 t and i
                kind=b'01010121431100022004000020'[code-97]-48
            # 2. Denoise: the same network, 32 times. The time input tells it how far along it is; the last factor is a learned step size.
            #    The writing schedule: every pen point has its own clock, so points become clean one after another in pen order.
            #    ptp(clip(...)) is how far each number's clock advances in this step.
            for step in range(32):
                state+=weights[77:]@(r_[state,step*.105]@weights[:22]+weights[label+22]*4.35).clip(0)*(.0001615-.0000033*step)*ptp(clip(c_[step:step+2]*5/32-maximum(r_[:21]-5,0)//2*4/7,0,1),0)*32
            # 3. Draw. Width and pen weight are kept inside the range of the training data.
            state[1:3]=state[1:3].clip(-.75,1.48)
            # Pen points as complex numbers x + iy, with width and slant applied to the x part.
            points=state[5::2]*(state[1]/2+.76)+state[6::2]*(state[0]/2+1j)
            first=2+4*(state[4]<0)    # pen points in the first stroke: 2 (a stem or bar first) or 6
            # A stroke that needs fewer than 6 points parks the spare ones at its end: any point close to that end is moved onto it.
            points[abs(points-points[8-first//2])<.45]=points[8-first//2]
            # A stroke written after a stem starts on the stem if it starts close to it (the nearest point of the stem).
            stem=points[1]-points[0]+1e-9
            foot=points[0]+stem*clip(((points[2]-points[0])/stem).real,0,1)
            if first<3:
                points[2]=foot
            # Straight lines between the points, 20 samples per piece, then a running sum over 20 samples, which rounds the corners.
            # The end points are doubled so each stroke reaches its ends. Then the piece where the pen is lifted is cut out,
            # and the second stroke too unless the pen-up number says it is drawn.
            path=convolve(interp(r_[-20:201]/20,r_[:10],points[r_[:first,first-1,first,first:8]]),ones(20))[19:-19]
            path=path[r_[:20*first+2,20*first+40:20*first+40+(162-20*first)*((state[3]>0)|(first<3))]]
            # Typesetting: scale to the height of this kind of letter (with a little jitter), note how far it hangs below the line.
            path*=[13.6,20,19.6,25.6,17][kind]/ptp(path.imag)*(1+.2*jitter[3])*(1+.06*hand[5])
            drop=6*(kind//2==1)
            radius=1.53+.254*state[2]
        # Place it: left edge at the pen position, bottom on the (slightly sloping, slightly jittered) baseline. Then move the pen on.
        xs,ys=path.real,path.imag
        path+=pen_x-xs.min()+1j*(50+drop+line_y+.006*hand[3]*pen_x+2*jitter[4]-ys.max())
        strokes+=[(path,radius)]
        pen_x=xs.max()+2*radius+1.8+.45*hand[4]+6*jitter[5]
    # Ink: for every stroke, each pixel in a window around it is inked if it is closer to the path than the pen radius.
    page=zeros((zoom*(line_y+62),zoom*(width+100)))
    for path,radius in strokes:
        left=int(path.real.min()-9)*zoom
        top=int(path.imag.min()-9)*zoom
        window=page[top:top+50*zoom,left:left+50*zoom]
        maximum(window,(radius*zoom-abs(c_[top:top+len(window)]*1j+r_[left:left+len(window[0])]-zoom*path[:,None,None]).min(0))/1.5,window)
    return page.clip(0,1)


def match(picture, char):
    """Seed of the hand closest to one handwritten character.
    picture: the character drawn where write(char, seed, 1) would put it, same size (62 x 540), 1 = ink.
    It writes the character in 999 hands and keeps the one with the smallest pixel difference."""
    return argmin([abs(write(char, seed, 1) - picture).sum() for seed in range(999)])
