
"""realsim.py -- event-driven billiards with spin (independent implementation).
Models: sliding/rolling/spinning cloth friction (constant coefficients); ball-ball collision with
restitution and Alciatore TP A-14 friction (throw, spin transfer); Han (2005) cushion model;
table geometry in the pooltool specification style (main cushions, circular jaws, jaw facings, pocket circles).
2D: balls stay on the table plane (no jumps)."""
import math, numpy as np
from numba import njit

G=9.81; TOL=1e-10; CT=1e-9; VMIN=1e-5; UEPS=1e-7

@njit(cache=True)
def cubic_roots(a,b,c,d,out):
    if abs(a)<1e-300:
        if abs(b)<1e-300:
            if abs(c)<1e-300: return 0
            out[0]=-d/c; return 1
        disc=c*c-4*b*d
        if disc<0: return 0
        s=math.sqrt(disc); out[0]=(-c+s)/(2*b); out[1]=(-c-s)/(2*b); return 2
    b/=a; c/=a; d/=a
    p=c-b*b/3.0; q=2*b**3/27.0-b*c/3.0+d; off=-b/3.0
    disc=(q/2)**2+(p/3)**3
    if disc>0:
        s=math.sqrt(disc); u=-q/2+s; v=-q/2-s
        u=math.copysign(abs(u)**(1/3),u); v=math.copysign(abs(v)**(1/3),v)
        out[0]=u+v+off; return 1
    if abs(p)<1e-300:
        out[0]=off; return 1
    m=2*math.sqrt(-p/3.0); arg=3*q/(p*m); arg=max(-1.0,min(1.0,arg)); th=math.acos(arg)/3.0
    out[0]=m*math.cos(th)+off; out[1]=m*math.cos(th-2*math.pi/3)+off; out[2]=m*math.cos(th+2*math.pi/3)+off
    return 3

@njit(cache=True)
def first_root(c4,c3,c2,c1,c0,tmax):
    cr=np.empty(3); n=cubic_roots(4*c4,3*c3,2*c2,c1,cr)
    r=_bracket_root(c4,c3,c2,c1,c0,tmax,cr,n)
    if r>=0.0: return r
    # Fallback (2026-12-13): when two balls have almost equal accelerations, c4 and c3 are rounding noise and the
    # cubic for the turning points is badly conditioned, so a real contact can be missed (seen after two balls bounce
    # off the same cushion: energy jumps of 5000x). Retry with the negligible top terms dropped. Only cases that found
    # no root before are affected, so every other trajectory is unchanged bit for bit.
    s=tmax if tmax>0.0 else 1.0
    a3=4*c4; a2=3*c3; a1=2*c2; a0=c1
    M=max(abs(a3)*s*s*s,abs(a2)*s*s,abs(a1)*s,abs(a0))
    if abs(a3)*s*s*s<1e-9*M:
        a3=0.0
        if abs(a2)*s*s<1e-9*M: a2=0.0
    else:
        return -1.0
    n=cubic_roots(a3,a2,a1,a0,cr)
    return _bracket_root(c4,c3,c2,c1,c0,tmax,cr,n)

@njit(cache=True)
def _bracket_root(c4,c3,c2,c1,c0,tmax,cr,n):
    kn=np.empty(5); m=1; kn[0]=TOL
    for i in range(n):
        if TOL<cr[i]<tmax: kn[m]=cr[i]; m+=1
    kn[m]=tmax; m+=1
    for i in range(1,m-1):
        for j in range(i+1,m-1):
            if kn[j]<kn[i]:
                t=kn[i]; kn[i]=kn[j]; kn[j]=t
    t=kn[0]; fa=(((c4*t+c3)*t+c2)*t+c1)*t+c0
    for i in range(m-1):
        a_=kn[i]; b_=kn[i+1]
        fb=(((c4*b_+c3)*b_+c2)*b_+c1)*b_+c0
        if fa>0.0 and fb<=0.0:
            lo=a_; hi=b_
            for _ in range(80):
                mid=0.5*(lo+hi)
                if (((c4*mid+c3)*mid+c2)*mid+c1)*mid+c0>0.0: lo=mid
                else: hi=mid
                if hi-lo<1e-14: break
            return hi
        fa=fb
    return -1.0

# S columns: 0 x,1 y,2 vx,3 vy,4 wx,5 wy,6 wz,7 ax,8 ay,9 alx,10 aly,11 tend,12 phase(0 rest,2 slide,3 roll,4 pocketed)
@njit(cache=True)
def set_phase(S,i,P):
    R=P[0]; mus=P[1]; mur=P[2]
    vx=S[i,2]; vy=S[i,3]
    ux=vx-R*S[i,5]; uy=vy+R*S[i,4]; un=math.hypot(ux,uy); sp=math.hypot(vx,vy)
    if un>UEPS and un>1e-9*(sp+1e-30)*0+UEPS:
        ux/=un; uy/=un
        S[i,7]=-mus*G*ux; S[i,8]=-mus*G*uy
        k=5*mus*G/(2*R); S[i,9]=-k*uy; S[i,10]=k*ux
        S[i,11]=un/(3.5*mus*G); S[i,12]=2
    elif sp>=VMIN:
        S[i,4]=-vy/R; S[i,5]=vx/R
        S[i,7]=-mur*G*vx/sp; S[i,8]=-mur*G*vy/sp
        S[i,9]=-S[i,8]/R; S[i,10]=S[i,7]/R
        S[i,11]=sp/(mur*G); S[i,12]=3
    else:
        S[i,2]=0.0; S[i,3]=0.0; S[i,4]=0.0; S[i,5]=0.0
        S[i,7]=0.0; S[i,8]=0.0; S[i,9]=0.0; S[i,10]=0.0; S[i,11]=1e300; S[i,12]=0

@njit(cache=True)
def ball_ball(S,i,j,P):
    R=P[0]; e=P[3]; fa=P[4]; fb=P[5]; fc=P[6]
    nx=S[j,0]-S[i,0]; ny=S[j,1]-S[i,1]; dd=math.hypot(nx,ny); nx/=dd; ny/=dd
    tx=-ny; ty=nx
    v12n=(S[i,2]-S[j,2])*nx+(S[i,3]-S[j,3])*ny
    dvn=-(1.0+e)/2.0*v12n
    if v12n<0.02: dvn=-(v12n+0.01)/2.0
    ct=(S[i,2]-S[j,2])*tx+(S[i,3]-S[j,3])*ty+R*(S[i,6]+S[j,6])
    cz=R*((S[i,4]+S[j,4])*ny-(S[i,5]+S[j,5])*nx)
    spd=math.hypot(ct,cz)
    dt_=0.0; dz=0.0
    if spd>1e-12:
        mu=fa+fb*math.exp(-fc*spd)
        D=abs(dvn)
        if 7.0*mu*D>=spd:
            dt_=-ct/7.0; dz=-cz/7.0
        else:
            dt_=-mu*D*ct/spd; dz=-mu*D*cz/spd
    S[i,2]+=dvn*nx+dt_*tx; S[i,3]+=dvn*ny+dt_*ty
    S[j,2]-=dvn*nx+dt_*tx; S[j,3]-=dvn*ny+dt_*ty
    k=2.5/R
    for b in (i,j):
        S[b,6]+=k*dt_
        S[b,4]+=-k*dz*tx; S[b,5]+=-k*dz*ty


@njit(cache=True)
def grow(S,mem,n,inc,R,link):
    N=S.shape[0]; head=0
    while head<n:
        a=mem[head]; head+=1
        for b in range(N):
            if S[b,12]!=4 and not inc[b]:
                if math.hypot(S[a,0]-S[b,0],S[a,1]-S[b,1])-2*R<link:
                    inc[b]=1; mem[n]=b; n+=1
    return n

@njit(cache=True)
def dem(S,i,j,P,mem):
    """Soft-sphere resolution of a multi-ball contact. Hertz normal force F=k d^1.5 (x e^2 when unloading),
    Coulomb ball-ball friction (Alciatore mu). Members: every ball linked to the colliding pair by gaps < 5 mm,
    re-checked as balls move. Ends when no two balls overlap (or after 20 ms). Cloth friction neglected."""
    N=S.shape[0]; R=P[0]; e2=P[3]*P[3]; fa=P[4]; fb=P[5]; fc=P[6]; km=P[12]; dt=P[14]
    inc=np.zeros(N,np.int8); mem[0]=i; mem[1]=j; inc[i]=1; inc[j]=1
    n=grow(S,mem,2,inc,R,5e-3)
    ax=np.zeros(N); ay=np.zeros(N); awx=np.zeros(N); awy=np.zeros(N); awz=np.zeros(N)
    tt=0.0; steps=0; quiet=0; maxsteps=int(0.02/dt)
    while steps<maxsteps:
        if steps%100==99: n=grow(S,mem,n,inc,R,5e-3)
        for a in range(n): ax[a]=0.0; ay[a]=0.0; awx[a]=0.0; awy[a]=0.0; awz[a]=0.0
        anyc=False
        for a in range(n):
            ia=mem[a]
            for b in range(a+1,n):
                jb=mem[b]
                nx=S[jb,0]-S[ia,0]; ny=S[jb,1]-S[ia,1]
                d2=nx*nx+ny*ny
                if d2>=4*R*R: continue
                dd=math.sqrt(d2); nx/=dd; ny/=dd; ov=2*R-dd
                anyc=True
                rate=(S[ia,2]-S[jb,2])*nx+(S[ia,3]-S[jb,3])*ny
                F=km*ov*math.sqrt(ov)
                if rate<0.0: F*=e2
                tx=-ny; ty=nx
                ct=(S[ia,2]-S[jb,2])*tx+(S[ia,3]-S[jb,3])*ty+R*(S[ia,6]+S[jb,6])
                cz=R*((S[ia,4]+S[jb,4])*ny-(S[ia,5]+S[jb,5])*nx)
                spd=math.hypot(ct,cz)
                mu=fa+fb*math.exp(-fc*spd)
                reg=spd+1e-3
                ft=-mu*F*ct/reg; fz=-mu*F*cz/reg
                ax[a]+=-F*nx+ft*tx; ay[a]+=-F*ny+ft*ty
                ax[b]+= F*nx-ft*tx; ay[b]+= F*ny-ft*ty
                k=2.5/R
                awz[a]+=k*ft; awz[b]+=k*ft
                awx[a]+=-k*fz*tx; awy[a]+=-k*fz*ty; awx[b]+=-k*fz*tx; awy[b]+=-k*fz*ty
        if not anyc:
            quiet+=1
            if quiet>20: break
        else: quiet=0
        for a in range(n):
            ia=mem[a]
            S[ia,2]+=ax[a]*dt; S[ia,3]+=ay[a]*dt; S[ia,4]+=awx[a]*dt; S[ia,5]+=awy[a]*dt; S[ia,6]+=awz[a]*dt
            S[ia,0]+=S[ia,2]*dt; S[ia,1]+=S[ia,3]*dt
        tt+=dt; steps+=1
    if steps>=maxsteps:
        # persistent slow contact: push any overlapping pairs apart and remove their approach
        for a in range(n):
            ia=mem[a]
            for b in range(a+1,n):
                jb=mem[b]
                nx=S[jb,0]-S[ia,0]; ny=S[jb,1]-S[ia,1]; dd=math.hypot(nx,ny)
                if dd<2*R:
                    nx/=dd; ny/=dd; ov=0.5*(2*R-dd)+1e-9
                    S[ia,0]-=ov*nx; S[ia,1]-=ov*ny; S[jb,0]+=ov*nx; S[jb,1]+=ov*ny
                    rate=(S[ia,2]-S[jb,2])*nx+(S[ia,3]-S[jb,3])*ny
                    if rate>0:
                        S[ia,2]-=0.5*rate*nx; S[ia,3]-=0.5*rate*ny; S[jb,2]+=0.5*rate*nx; S[jb,3]+=0.5*rate*ny
    return tt, n

@njit(cache=True)
def cushion(S,i,nx,ny,P):
    """Han 2005. (nx,ny): unit vector from ball into the cushion."""
    R=P[0]; e=P[7]; mu=P[8]; sth=P[9]; cth=math.sqrt(1-sth*sth)
    vx=S[i,2]*nx+S[i,3]*ny; vy=-S[i,2]*ny+S[i,3]*nx
    wx=S[i,4]*nx+S[i,5]*ny; wy=-S[i,4]*ny+S[i,5]*nx; wz=S[i,6]
    sx=vx*sth+R*wy; sy=-vy-R*wz*cth+R*wx*sth
    PzE=(1+e)*vx*cth; s0=math.hypot(sx,sy)
    if s0/3.5<=mu*PzE: PxE=sx/3.5; PyE=sy/3.5
    else: PxE=mu*PzE*sx/s0; PyE=mu*PzE*sy/s0
    PX=-PxE*sth-PzE*cth; PY=PyE; PZ=PxE*cth-PzE*sth
    vx+=PX; vy+=PY
    if vx>-0.01: vx=-0.01
    k=1.0/(0.4*R)
    wx+=-k*PY*sth; wy+=k*(PX*sth-PZ*cth); wz+=k*PY*cth
    S[i,2]=vx*nx-vy*ny; S[i,3]=vx*ny+vy*nx
    S[i,4]=wx*nx-wy*ny; S[i,5]=wx*ny+wy*nx; S[i,6]=wz

@njit(cache=True)
def pack_deriv(n,Y,D,mode,R,km,cdamp,fa,fb,fc,A,PA,PB,np_):
    for a in range(n):   # A: cloth accelerations at the start of the contact (ax, ay, alx, aly)
        D[a,0]=Y[a,2]; D[a,1]=Y[a,3]; D[a,2]=A[a,0]; D[a,3]=A[a,1]; D[a,4]=A[a,2]; D[a,5]=A[a,3]; D[a,6]=0.0
    k=2.5/R
    for p in range(np_):
        a=PA[p]; b=PB[p]
        if mode[a,b]==0: continue
        nx=Y[b,0]-Y[a,0]; ny=Y[b,1]-Y[a,1]; dd=math.sqrt(nx*nx+ny*ny); ov=2*R-dd
        if ov<=0.0: continue
        nx/=dd; ny/=dd
        rate=(Y[a,2]-Y[b,2])*nx+(Y[a,3]-Y[b,3])*ny
        if cdamp>=0.0:   # Hunt-Crossley damping: restitution falls with impact speed
            F=km*ov*math.sqrt(ov)*(1.0+cdamp*rate)
        else:            # Tsuji et al. (1992) damping ~ ov^(1/4)*rate: restitution independent of impact speed
            # ov^(1/4) is written as ov/(ov+OV0)^(3/4), OV0 = 1e-8 m (2026-12-13): the same to 0.1% at real overlaps
            # (1e-6 to 1e-5 m), but smooth at contact onset, where ov is rounding noise and ov^(1/4) amplified it
            # into a separation floor of about 1e-10 rad of aim. Now linear down to about 1e-13 rad.
            F=km*(ov*math.sqrt(ov)-cdamp*(ov/(ov+1e-8)**0.75)*rate)
        if F<0.0: F=0.0
        tx=-ny; ty=nx
        ct=(Y[a,2]-Y[b,2])*tx+(Y[a,3]-Y[b,3])*ty+R*(Y[a,6]+Y[b,6])
        cz=R*((Y[a,4]+Y[b,4])*ny-(Y[a,5]+Y[b,5])*nx)
        sp=math.sqrt(ct*ct+cz*cz+4e-4)
        mu=fa+fb*math.exp(-fc*sp)
        ft=-mu*F*ct/sp; fz=-mu*F*cz/sp
        D[a,2]+=-F*nx+ft*tx; D[a,3]+=-F*ny+ft*ty; D[b,2]+=F*nx-ft*tx; D[b,3]+=F*ny-ft*ty
        D[a,6]+=k*ft; D[b,6]+=k*ft
        D[a,4]+=-k*fz*tx; D[a,5]+=-k*fz*ty; D[b,4]+=-k*fz*tx; D[b,5]+=-k*fz*ty

@njit(cache=True)
def pack_rk4(n,Y,h,Yo,K1,K2,K3,K4,Yt,mode,R,km,cdamp,fa,fb,fc,A,PA,PB,np_):
    pack_deriv(n,Y,K1,mode,R,km,cdamp,fa,fb,fc,A,PA,PB,np_)
    for a in range(n):
        for c in range(7): Yt[a,c]=Y[a,c]+0.5*h*K1[a,c]
    pack_deriv(n,Yt,K2,mode,R,km,cdamp,fa,fb,fc,A,PA,PB,np_)
    for a in range(n):
        for c in range(7): Yt[a,c]=Y[a,c]+0.5*h*K2[a,c]
    pack_deriv(n,Yt,K3,mode,R,km,cdamp,fa,fb,fc,A,PA,PB,np_)
    for a in range(n):
        for c in range(7): Yt[a,c]=Y[a,c]+h*K3[a,c]
    pack_deriv(n,Yt,K4,mode,R,km,cdamp,fa,fb,fc,A,PA,PB,np_)
    for a in range(n):
        for c in range(7): Yo[a,c]=Y[a,c]+h/6.0*(K1[a,c]+2*K2[a,c]+2*K3[a,c]+K4[a,c])

@njit(cache=True)
def pack_pairs(n,Y,R,PA,PB,emax):
    """Lists the pairs with a gap below 1 cm (bounding box) and returns their number and the time for which no other pair can
    touch: no ball is faster than vb, from the largest kinetic energy seen in this contact (part of it can be stored in
    compressed balls for a moment). Returns that energy too. The list only saves time; it does not enter the physics."""
    np_=0; D=2*R+1e-2; e=0.0
    for a in range(n):
        e+=Y[a,2]*Y[a,2]+Y[a,3]*Y[a,3]+0.4*R*R*(Y[a,4]*Y[a,4]+Y[a,5]*Y[a,5]+Y[a,6]*Y[a,6])
        for b in range(a+1,n):
            nx=Y[b,0]-Y[a,0]; ny=Y[b,1]-Y[a,1]
            if nx>D or nx<-D or ny>D or ny<-D: continue
            PA[np_]=a; PB[np_]=b; np_+=1
    if e<emax: e=emax
    return np_,0.9e-2/(2.0*(math.sqrt(e)*1.05+0.1)),e

@njit(cache=True)
def pack_g(n,Y,mode,R,apply,PA,PB,np_):
    """Event function of the ball pairs: min over near pairs of the quantity that stays positive until that pair's next mode
    change (mode 0 free, 1 in contact). If apply, perform the transitions of pairs whose quantity is negative. act: number of
    pairs still pressing or moving against each other; balls that merely rest in contact do not count."""
    G=1e300; act=0; D=2*R
    for p in range(np_):
        a=PA[p]; b=PB[p]
        nx=Y[b,0]-Y[a,0]; ny=Y[b,1]-Y[a,1]
        dd=math.sqrt(nx*nx+ny*ny); ov=D-dd
        m=mode[a,b]
        if m==0:
            g=-ov
            if apply and g<0.0: mode[a,b]=1; m=1
        else:
            g=ov
            if apply and g<0.0: mode[a,b]=0; m=0
        if g<G: G=g
        if m!=0:
            rate=((Y[a,2]-Y[b,2])*nx+(Y[a,3]-Y[b,3])*ny)/dd
            if ov>1e-11 or abs(rate)>1e-8: act+=1
    return G,act

@njit(cache=True)
def pack_c(n,Y,mem,cnt,LN,AR,P,apply,FR):
    """Event function of the cushions during a contact: min over balls moving toward a cushion line or jaw arc of the gap to it.
    Same geometry tests as in simulate. If apply, bounce the balls whose gap is negative; cnt counts them per ball."""
    G=1e300; R=P[0]; Rc=P[10]; W=LN[2,0]; L=LN[5,1]; m=R+1e-2
    for a in range(n):
        x=Y[a,0]; y=Y[a,1]
        if FR[a]==0 or (x>m and x<W-m and y>m and y<L-m): continue   # a ball pressed by another ball meets the cushion when it is free
        for k in range(LN.shape[0]):
            nx=LN[k,5]; ny=LN[k,6]
            d0=(x-LN[k,0])*nx+(y-LN[k,1])*ny
            side=1.0 if d0>=0 else -1.0
            g=abs(d0)-Rc
            if g>1e-2: continue
            if side*(Y[a,2]*nx+Y[a,3]*ny)>=0.0: continue
            sproj=(x-LN[k,0])*LN[k,2]+(y-LN[k,1])*LN[k,3]
            if sproj<-1e-9 or sproj>LN[k,4]+1e-9: continue
            if apply and g<0.0:
                cushion(Y,a,-side*nx,-side*ny,P); cnt[mem[a]]+=1; continue
            if g<G: G=g
        for k in range(AR.shape[0]):
            px=x-AR[k,0]; py=y-AR[k,1]; dn=math.sqrt(px*px+py*py)
            g=dn-AR[k,2]-Rc
            if g>1e-2 or px*Y[a,2]+py*Y[a,3]>=0.0: continue
            ax_=AR[k,3]-AR[k,0]; ay_=AR[k,4]-AR[k,1]; bx_=AR[k,5]-AR[k,0]; by_=AR[k,6]-AR[k,1]
            cab=ax_*by_-ay_*bx_
            if (ax_*py-ay_*px)*cab<-1e-12 or (px*by_-py*bx_)*cab<-1e-12: continue
            if apply and g<0.0:
                cushion(Y,a,-px/dn,-py/dn,P); cnt[mem[a]]+=1; continue
            if g<G: G=g
    return G

@njit(cache=True)
def pack_phase(a,Y,A,PH,TE,tt,P):
    """Cloth state of ball a from its present motion, as set_phase does: A (ax, ay, alx, aly), PH (0 rest, 2 slide, 3 roll)
    and TE, the time on the contact clock at which this phase ends."""
    R=P[0]; mus=P[1]; mur=P[2]
    vx=Y[a,2]; vy=Y[a,3]
    ux=vx-R*Y[a,5]; uy=vy+R*Y[a,4]; un=math.hypot(ux,uy); sp=math.hypot(vx,vy)
    if un>UEPS:
        ux/=un; uy/=un; k=5*mus*G/(2*R)
        A[a,0]=-mus*G*ux; A[a,1]=-mus*G*uy; A[a,2]=-k*uy; A[a,3]=k*ux
        TE[a]=tt+un/(3.5*mus*G); PH[a]=2
    elif sp>=VMIN:
        Y[a,4]=-vy/R; Y[a,5]=vx/R
        A[a,0]=-mur*G*vx/sp; A[a,1]=-mur*G*vy/sp; A[a,2]=-A[a,1]/R; A[a,3]=A[a,0]/R
        TE[a]=tt+sp/(mur*G); PH[a]=3
    else:
        Y[a,2]=0.0; Y[a,3]=0.0; Y[a,4]=0.0; Y[a,5]=0.0
        A[a,0]=0.0; A[a,1]=0.0; A[a,2]=0.0; A[a,3]=0.0; TE[a]=1e300; PH[a]=0

@njit(cache=True)
def pack_free(n,Y,mode,A,PH,TE,FR,tt,P):
    """Balls that have just become free of every contact (FR 0 -> 1) take up their cloth state; FR is updated."""
    for a in range(n):
        f=1
        for b in range(n):
            if (b>a and mode[a,b]!=0) or (b<a and mode[b,a]!=0): f=0; break
        if f==1 and FR[a]==0: pack_phase(a,Y,A,PH,TE,tt,P)
        FR[a]=f

@njit(cache=True)
def pack(S,i,j,P,mem,LN,AR,cnt):
    """Ball-ball contact, solved accurately, with every ball on the table in motion. Hertz force k d^1.5 plus damping, never
    attractive (Eq. 4 of the paper: see pack_deriv), and regularised Coulomb friction between balls. 4th-order Runge-Kutta;
    every instant at which a contact begins or ends, or a ball reaches a cushion, is located (regula falsi) and the step is cut
    there. Returns (duration, balls on the table, ok); cnt[b] is increased by the cushion hits of ball b.
    Earlier versions moved only the balls linked to the colliding pair by gaps below 5 mm and held all others still while the clock
    ran on (the sixth error of Section III B). Now there is no group and no link distance. The cloth acts on every free ball with the
    phases of simulate, also on balls that leave the contact before it is over; a ball keeps its cloth force of the moment before
    while it is pressed by another (0.3 ms). A pressed ball meets a cushion when it is free again. Pocket entries are left to simulate, which sees a ball inside a pocket at once."""
    N=S.shape[0]; R=P[0]; cdamp=1.5*P[16]; fa=P[4]; fb=P[5]; fc=P[6]; km=P[12]; dt=P[14]
    n=0
    for b in range(N):
        if S[b,12]!=4: mem[n]=b; n+=1
    Y=np.zeros((n,7)); Yo=np.zeros((n,7)); Yt=np.zeros((n,7)); A=np.zeros((n,4))
    PH=np.zeros(n,np.int8); TE=np.zeros(n); FR=np.ones(n,np.int8); cb=np.zeros(n,np.int64)
    K1=np.zeros((n,7)); K2=np.zeros((n,7)); K3=np.zeros((n,7)); K4=np.zeros((n,7))
    mode=np.zeros((n,n),np.int8)
    for a in range(n):
        for c in range(7): Y[a,c]=S[mem[a],c]
        PH[a]=int(S[mem[a],12]); TE[a]=1e300
        if PH[a]==2 or PH[a]==3:
            for c in range(4): A[a,c]=S[mem[a],7+c]
            TE[a]=S[mem[a],11]
    # initial modes: overlapping pairs are in contact
    for a in range(n):
        for b in range(a+1,n):
            nx=Y[b,0]-Y[a,0]; ny=Y[b,1]-Y[a,1]
            if 2*R-math.sqrt(nx*nx+ny*ny)>0.0: mode[a,b]=1
    PA=np.empty(n*(n-1)//2+1,np.int64); PB=np.empty(n*(n-1)//2+1,np.int64)
    np_,tl,emax=pack_pairs(n,Y,R,PA,PB,0.0)
    for a in range(n):
        for b in range(a+1,n):
            if mode[a,b]!=0: FR[a]=0; FR[b]=0
    tt=0.0; steps=0; ok=1; had=False; tmax=0.02
    while tt<tmax and steps<500000:   # step cap (2026-12-12): steps can shrink toward zero and never reach tmax
        if tt+dt>=tl:
            np_,tl,emax=pack_pairs(n,Y,R,PA,PB,emax); tl+=tt
        for q in range(6):
            G0,act=pack_g(n,Y,mode,R,False,PA,PB,np_); C0=pack_c(n,Y,mem,cnt,LN,AR,P,False,FR)
            if G0>=0.0 and C0>=0.0: break
            for a in range(n): cb[a]=cnt[mem[a]]
            pack_g(n,Y,mode,R,True,PA,PB,np_); pack_c(n,Y,mem,cnt,LN,AR,P,True,FR)
            for a in range(n):
                if cnt[mem[a]]!=cb[a] and FR[a]==1: pack_phase(a,Y,A,PH,TE,tt,P)
            pack_free(n,Y,mode,A,PH,TE,FR,tt,P)
        G0,act=pack_g(n,Y,mode,R,False,PA,PB,np_); C0=pack_c(n,Y,mem,cnt,LN,AR,P,False,FR)
        if C0<G0: G0=C0
        if act>0: had=True
        if act==0 and (had or tt>1e-4): break
        h=dt
        for a in range(n):   # the cloth phase of a free ball ends (sliding -> rolling -> rest): cut the step there
            if FR[a]==1 and TE[a]-tt<h: h=TE[a]-tt
        if h<0.0: h=0.0
        pack_rk4(n,Y,h,Yo,K1,K2,K3,K4,Yt,mode,R,km,cdamp,fa,fb,fc,A,PA,PB,np_)
        G1,a1=pack_g(n,Yo,mode,R,False,PA,PB,np_); C1=pack_c(n,Yo,mem,cnt,LN,AR,P,False,FR)
        if C1<G1: G1=C1
        ev=False
        if G1<0.0:
            lo=0.0; Glo=G0 if G0>0.0 else 0.0; hi=h; Ghi=G1; side=0
            for it in range(80):
                if hi-lo<=1e-10*dt: break
                c=hi-Ghi*(hi-lo)/(Ghi-Glo) if Ghi!=Glo else 0.5*(lo+hi)
                if not (c>lo and c<hi): c=0.5*(lo+hi)
                if it>40: c=0.5*(lo+hi)
                pack_rk4(n,Y,c,Yo,K1,K2,K3,K4,Yt,mode,R,km,cdamp,fa,fb,fc,A,PA,PB,np_)
                Gc,ac=pack_g(n,Yo,mode,R,False,PA,PB,np_); Cc=pack_c(n,Yo,mem,cnt,LN,AR,P,False,FR)
                if Cc<Gc: Gc=Cc
                if Gc<0.0:
                    hi=c; Ghi=Gc
                    if side==-1: Glo*=0.5
                    side=-1
                else:
                    lo=c; Glo=Gc
                    if side==1: Ghi*=0.5
                    side=1
            h=hi
            pack_rk4(n,Y,h,Yo,K1,K2,K3,K4,Yt,mode,R,km,cdamp,fa,fb,fc,A,PA,PB,np_)
            for a in range(n): cb[a]=cnt[mem[a]]
            pack_g(n,Yo,mode,R,True,PA,PB,np_); pack_c(n,Yo,mem,cnt,LN,AR,P,True,FR)
            ev=True
        for a in range(n):
            for c in range(7): Y[a,c]=Yo[a,c]
        tt+=h; steps+=1
        for a in range(n):   # cloth: phase ends, exactly as in simulate (kind 1)
            if FR[a]==1 and TE[a]-tt<=1e-17:
                if PH[a]==2: Y[a,4]=-Y[a,3]/R; Y[a,5]=Y[a,2]/R
                else: Y[a,2]=0.0; Y[a,3]=0.0; Y[a,4]=0.0; Y[a,5]=0.0
                pack_phase(a,Y,A,PH,TE,tt,P)
        if ev:
            for a in range(n):
                if cnt[mem[a]]!=cb[a] and FR[a]==1: pack_phase(a,Y,A,PH,TE,tt,P)
            pack_free(n,Y,mode,A,PH,TE,FR,tt,P)
    if tt>=tmax or steps>=500000: ok=0
    asp=P[11]
    for a in range(n):
        for c in range(6): S[mem[a],c]=Y[a,c]
        w=abs(Y[a,6])-asp*tt
        S[mem[a],6]=math.copysign(w,Y[a,6]) if w>0.0 else 0.0
    if ok==0:
        for a in range(n):
            ia=mem[a]
            for b in range(a+1,n):
                jb=mem[b]
                nx=S[jb,0]-S[ia,0]; ny=S[jb,1]-S[ia,1]; dd=math.hypot(nx,ny)
                if dd<2*R:
                    nx/=dd; ny/=dd; ov=0.5*(2*R-dd)+1e-9
                    S[ia,0]-=ov*nx; S[ia,1]-=ov*ny; S[jb,0]+=ov*nx; S[jb,1]+=ov*ny
                    rate=(S[ia,2]-S[jb,2])*nx+(S[ia,3]-S[jb,3])*ny
                    if rate>0:
                        S[ia,2]-=0.5*rate*nx; S[ia,3]-=0.5*rate*ny; S[jb,2]+=0.5*rate*nx; S[jb,3]+=0.5*rate*ny
    return tt,n,ok

@njit(cache=True)
def third_near(S,i,j,P):
    N=S.shape[0]; R=P[0]; GC=P[13]
    for b in range(N):
        if b==i or b==j or S[b,12]==4: continue
        if math.hypot(S[i,0]-S[b,0],S[i,1]-S[b,1])-2*R<GC: return True
        if math.hypot(S[j,0]-S[b,0],S[j,1]-S[b,1])-2*R<GC: return True
    return False


@njit(cache=True)
def simulate(S,P,LN,AR,PK,max_events,pot,stats):
    """Run to rest. pot[i]=pocket index+1. stats: [events, time, bb collisions, cushion hits]."""
    N=S.shape[0]; R=P[0]; mus=P[1]; Rc=P[10]; asp=P[11]
    for i in range(N):
        pot[i]=0; set_phase(S,i,P)
    t=0.0; nev=0; nbb=0; ncu=0; mem2=np.empty(N+1,np.int64); cnt=np.zeros(N,np.int64); stats[3]=0; stats[1]=0.0
    while nev<max_events and t<900.0:
        bt=1e300; kind=0; ea=-1; eb=-1; enx=0.0; eny=0.0
        anymov=False
        for i in range(N):
            if S[i,12]==2 or S[i,12]==3:
                anymov=True
                if S[i,11]<bt: bt=S[i,11]; kind=1; ea=i
        if not anymov: break
        imm=False
        # ball-ball
        for i in range(N):
            if imm: break
            pi=S[i,12]
            if pi==4: continue
            mi=(pi==2 or pi==3)
            for j in range(i+1,N):
                pj=S[j,12]
                if pj==4: continue
                mj=(pj==2 or pj==3)
                if not mi and not mj: continue
                dpx=S[i,0]-S[j,0]; dpy=S[i,1]-S[j,1]
                dist=math.hypot(dpx,dpy); gap=dist-2*R
                dvx=S[i,2]-S[j,2]; dvy=S[i,3]-S[j,3]
                if gap<CT:
                    if -(dpx*dvx+dpy*dvy)/dist>1e-8:
                        bt=0.0; kind=2; ea=i; eb=j; imm=True; break
                    if dpx*dvx+dpy*dvy<=0.0: continue
                    # Fix 2026-12-14: a touching pair that is separating can be brought back together by curved
                    # sliding paths (double kiss). With c0 ~ 0 the contact polynomial is t*g(t); find g's first root.
                    tmax=bt
                    if mi and S[i,11]<tmax: tmax=S[i,11]
                    if mj and S[j,11]<tmax: tmax=S[j,11]
                    if tmax<=TOL: continue
                    dqx=0.5*(S[i,7]-S[j,7]); dqy=0.5*(S[i,8]-S[j,8])
                    tt=first_root(0.0,dqx*dqx+dqy*dqy,2*(dvx*dqx+dvy*dqy),dvx*dvx+dvy*dvy+2*(dpx*dqx+dpy*dqy),2*(dpx*dvx+dpy*dvy),tmax)
                    if tt<0: continue
                    bt=tt; kind=2; ea=i; eb=j
                    continue
                tmax=bt
                if mi and S[i,11]<tmax: tmax=S[i,11]
                if mj and S[j,11]<tmax: tmax=S[j,11]
                if tmax<=TOL: continue
                si=math.hypot(S[i,2],S[i,3])+mus*G*tmax*(1.0 if pi==2 else 0.0)
                sj=math.hypot(S[j,2],S[j,3])+mus*G*tmax*(1.0 if pj==2 else 0.0)
                if gap>(si+sj)*tmax: continue
                dqx=0.5*(S[i,7]-S[j,7]); dqy=0.5*(S[i,8]-S[j,8])
                c4=dqx*dqx+dqy*dqy; c3=2*(dvx*dqx+dvy*dqy)
                c2=dvx*dvx+dvy*dvy+2*(dpx*dqx+dpy*dqy)
                c1=2*(dpx*dvx+dpy*dvy); c0=dpx*dpx+dpy*dpy-4*R*R
                if c0<=0.0: continue
                tt=first_root(c4,c3,c2,c1,c0,tmax)
                if tt<0: continue
                bt=tt; kind=2; ea=i; eb=j
        if not imm:
            for b in range(N):
                pb=S[b,12]
                if pb!=2 and pb!=3: continue
                tmax=min(bt,S[b,11])
                if tmax<=TOL: continue
                x=S[b,0]; y=S[b,1]; vx=S[b,2]; vy=S[b,3]; qx=0.5*S[b,7]; qy=0.5*S[b,8]
                reach=(math.hypot(vx,vy)+mus*G*tmax*(1.0 if pb==2 else 0.0))*tmax
                # pockets
                done=False
                for k in range(PK.shape[0]):
                    dpx=x-PK[k,0]; dpy=y-PK[k,1]; r=PK[k,2]
                    d0=math.hypot(dpx,dpy)-r
                    if d0<=0.0:
                        bt=0.0; kind=4; ea=b; eb=k; done=True; break
                    if d0>reach: continue
                    tt=first_root(qx*qx+qy*qy,2*(vx*qx+vy*qy),vx*vx+vy*vy+2*(dpx*qx+dpy*qy),2*(dpx*vx+dpy*vy),dpx*dpx+dpy*dpy-r*r,min(tmax,bt))
                    if tt>=0 and tt<bt: bt=tt; kind=4; ea=b; eb=k
                if done: break
                tmax=min(bt,S[b,11])
                # line segments
                for k in range(LN.shape[0]):
                    nx=LN[k,5]; ny=LN[k,6]
                    d0=(x-LN[k,0])*nx+(y-LN[k,1])*ny
                    side=1.0 if d0>=0 else -1.0
                    if abs(d0)-Rc>reach: continue
                    vn=vx*nx+vy*ny; an=qx*nx+qy*ny
                    cc=d0-side*Rc
                    best=-1.0
                    if side*cc<0.0:
                        # already inside contact distance: collide now if moving in and within the segment
                        if side*vn<0.0: best=0.0
                        elif side*an<0.0:
                            # Fix 2026-12-14: leaving the cushion line but accelerating back toward it: re-contact
                            tt=-vn/an
                            if TOL<tt<=tmax: best=tt
                    else:
                        if abs(an)<1e-300:
                            if abs(vn)>1e-300:
                                tt=-cc/vn
                                if TOL<tt<=tmax and side*vn<0: best=tt
                        else:
                            disc=vn*vn-4*an*cc
                            if disc>=0:
                                sq=math.sqrt(disc)
                                qq=-0.5*(vn+math.copysign(sq,vn))
                                for rr in range(2):
                                    if rr==0: tt=qq/an
                                    else: tt=cc/qq if qq!=0.0 else -1.0
                                    if TOL<tt<=tmax and side*(vn+2*an*tt)<0:
                                        if best<0 or tt<best: best=tt
                    if best<0: continue
                    px=x+vx*best+qx*best*best; py=y+vy*best+qy*best*best
                    sproj=(px-LN[k,0])*LN[k,2]+(py-LN[k,1])*LN[k,3]
                    if sproj<-1e-9 or sproj>LN[k,4]+1e-9: continue
                    if best<bt:
                        bt=best; kind=3; ea=b; enx=-side*nx; eny=-side*ny
                        tmax=min(bt,S[b,11])
                # arcs
                for k in range(AR.shape[0]):
                    cx=AR[k,0]; cy=AR[k,1]; rr_=AR[k,2]+Rc
                    dpx=x-cx; dpy=y-cy; d0=math.hypot(dpx,dpy)-rr_
                    if d0>reach: continue
                    c0=dpx*dpx+dpy*dpy-rr_*rr_
                    tt=-1.0
                    if c0<=0.0:
                        if dpx*vx+dpy*vy<0.0: tt=0.0
                        else:
                            # Fix 2026-12-14: leaving a jaw arc while still touching: can the path curve back?
                            tt=first_root(0.0,qx*qx+qy*qy,2*(vx*qx+vy*qy),vx*vx+vy*vy+2*(dpx*qx+dpy*qy),2*(dpx*vx+dpy*vy),min(tmax,bt))
                    else:
                        tt=first_root(qx*qx+qy*qy,2*(vx*qx+vy*qy),vx*vx+vy*vy+2*(dpx*qx+dpy*qy),2*(dpx*vx+dpy*vy),c0,min(tmax,bt))
                    if tt<0 or tt>=bt: continue
                    px=x+vx*tt+qx*tt*tt-cx; py=y+vy*tt+qy*tt*tt-cy
                    ax_=AR[k,3]-cx; ay_=AR[k,4]-cy; bx_=AR[k,5]-cx; by_=AR[k,6]-cy
                    cab=ax_*by_-ay_*bx_
                    if (ax_*py-ay_*px)*cab<-1e-12 or (px*by_-py*bx_)*cab<-1e-12: continue
                    dn=math.hypot(px,py)
                    bt=tt; kind=3; ea=b; enx=-px/dn; eny=-py/dn
                    tmax=min(bt,S[b,11])
        # advance
        if bt>0.0:
            for i in range(N):
                ph=S[i,12]
                if ph==2 or ph==3:
                    S[i,0]+=S[i,2]*bt+0.5*S[i,7]*bt*bt; S[i,1]+=S[i,3]*bt+0.5*S[i,8]*bt*bt
                    S[i,2]+=S[i,7]*bt; S[i,3]+=S[i,8]*bt
                    S[i,4]+=S[i,9]*bt; S[i,5]+=S[i,10]*bt
                    S[i,11]-=bt
                if ph!=4 and S[i,6]!=0.0:
                    w=abs(S[i,6])-asp*bt
                    S[i,6]=math.copysign(w,S[i,6]) if w>0 else 0.0
            t+=bt
        if kind==1:
            i=ea
            if S[i,12]==2:
                S[i,4]=-S[i,3]/R; S[i,5]=S[i,2]/R
            else:
                S[i,2]=0.0; S[i,3]=0.0; S[i,4]=0.0; S[i,5]=0.0
            set_phase(S,i,P)
        elif kind==2:
            dpx_=S[ea,0]-S[eb,0]; dpy_=S[ea,1]-S[eb,1]
            clos=-((S[ea,2]-S[eb,2])*dpx_+(S[ea,3]-S[eb,3])*dpy_)/math.hypot(dpx_,dpy_)
            if (P[15]>0.5 and clos>=0.02) or (P[15]<=0.5 and P[13]>0 and third_near(S,ea,eb,P)):
                if P[15]>0.5:
                    dtt,ncl,okp=pack(S,ea,eb,P,mem2,LN,AR,cnt)
                    if okp==0: stats[1]=-1.0
                else:
                    dtt,ncl=dem(S,ea,eb,P,mem2)
                t+=dtt
                for q in range(ncl): set_phase(S,mem2[q],P)
                stats[3]+=1
            else:
                ball_ball(S,ea,eb,P); set_phase(S,ea,P); set_phase(S,eb,P)
            nbb+=1
        elif kind==3:
            cushion(S,ea,enx,eny,P); set_phase(S,ea,P); ncu+=1
        elif kind==4:
            b=ea; pot[b]=eb+1; S[b,12]=4; S[b,2]=0.0; S[b,3]=0.0; S[b,11]=1e300
        nev+=1
    stats[0]=nev; stats[2]=nbb
    if stats[1]>=0.0: stats[1]=t
    return nev

def params(R, mus=0.2, mur=0.01, e_b=0.95, e_c=0.85, f_c=0.2, h=None, musp=None, m=0.142, E=5.84e9, nu=0.34, GC=2e-4, dt=5e-7, solver=0, alpha=0.005, spin_decay=None):
    """alpha >= 0: Hunt-Crossley contact damping; alpha < 0: Tsuji damping with coefficient -alpha (speed-independent
    restitution). spin_decay: table resistance to sidespin in rad/s^2 (default from musp, about 10.9)."""
    import os
    if os.environ.get("REALSIM_PSET","base")=="sourced":
        # literature-sourced set (Mathavan et al. 2009, 2010, 2014); overrides the arguments.
        # Ball-ball restitution 0.89 at all speeds (Tsuji damping, alpha<0), sidespin decay 22 rad/s^2 (2026-12-11).
        mus=0.212; mur=0.0128; f_c=0.14; m=0.1406; alpha=-6.7e-7; spin_decay=22.0
        # Cushion restitution 1.04 (2026-12-16): gives the rebound/incident speed ratio 0.818 of a rolling ball hitting a
        # cushion head-on, Mathavan et al. 2009's straight-line fit. Before this, 0.85 (pooltool's default) gave 0.649.
        # REALSIM_EC overrides it (2026-12-18): REALSIM_EC=0.85 reproduces the results made before 2026-12-16.
        e_c=float(os.environ.get("REALSIM_EC","1.04"))
    elif os.environ.get("REALSIM_PSET","base")=="sourced_hc":
        # earlier sourced set (2026-12-11 morning): Hunt-Crossley damping 0.035, restitution falling with speed
        mus=0.212; mur=0.0128; f_c=0.14; m=0.1406; alpha=0.035
    if h is None: h=0.7*2*R
    sth=h/R-1.0
    if musp is None: musp=(10*2/5/9)*R
    if spin_decay is not None: musp=spin_decay*2*R/(5*G)
    return np.array([R,mus,mur,e_b,0.009951,0.108,1.088,e_c,f_c,sth,R*math.sqrt(1-sth*sth),5*musp*G/(2*R),(4.0/3.0)*(E/(2*(1-nu*nu)))*math.sqrt(R/2)/m,GC,dt,float(solver),alpha])

def table(l,w,cw,pw,ca_deg,cd,cr,rc,sw,sa_deg,sd,sr,rs):
    """Geometry in pooltool's specification convention. x across (0..w), y along (0..l)."""
    ca=math.radians(ca_deg+45); sa=math.radians(sa_deg); pwc=pw*math.cos(math.pi/4)
    dc=rc/math.tan((math.pi/2+ca)/2); ds=rs/math.tan((math.pi/2+sa)/2)
    segs=[]; arcs=[]
    def mir(p,mx,my): return ((w-p[0]) if mx else p[0], (l-p[1]) if my else p[1])
    # main cushions
    segs+=[((0,pwc+dc),(0,(l-sw)/2-ds)),((0,(l+sw)/2+ds),(0,l-pwc-dc)),((w,pwc+dc),(w,(l-sw)/2-ds)),((w,(l+sw)/2+ds),(w,l-pwc-dc)),
           ((pwc+dc,0),(w-pwc-dc,0)),((pwc+dc,l),(w-pwc-dc,l))]
    for mx in (0,1):
        for my in (0,1):
            j1=((pwc-cw*math.tan(ca),-cw),(pwc-dc*math.sin(ca),-dc*math.cos(ca)))
            j2=((-cw,pwc-cw*math.tan(ca)),(-dc*math.cos(ca),pwc-dc*math.sin(ca)))
            segs.append((mir(j1[0],mx,my),mir(j1[1],mx,my))); segs.append((mir(j2[0],mx,my),mir(j2[1],mx,my)))
            arcs.append((mir((pwc+dc,-rc),mx,my),rc,mir((pwc+dc,0),mx,my),mir(j1[1],mx,my)))
            arcs.append((mir((-rc,pwc+dc),mx,my),rc,mir((0,pwc+dc),mx,my),mir(j2[1],mx,my)))
        for sgn in (-1,1):
            yj=l/2+sgn*sw/2
            p1=(-cw,yj-sgn*cw*math.sin(sa)); p2=(-ds*math.cos(sa),yj-sgn*ds*math.sin(sa))
            segs.append((mir(p1,mx,0),mir(p2,mx,0)))
            arcs.append((mir((-rs,yj+sgn*ds),mx,0),rs,mir((0,yj+sgn*ds),mx,0),mir(p2,mx,0)))
    LN=np.zeros((len(segs),7))
    for k,(p1,p2) in enumerate(segs):
        dx=p2[0]-p1[0]; dy=p2[1]-p1[1]; ln=math.hypot(dx,dy)
        LN[k]=(p1[0],p1[1],dx/ln,dy/ln,ln,-dy/ln,dx/ln)
    AR=np.array([(c[0],c[1],r,e1[0],e1[1],e2[0],e2[1]) for c,r,e1,e2 in arcs])
    cD=cd/math.sqrt(2)
    PK=np.array([(-cD,-cD,cr),(w+cD,-cD,cr),(-cD,l+cD,cr),(w+cD,l+cD,cr),(-sd,l/2,sr),(w+sd,l/2,sr)])
    return LN,AR,PK

def snooker_table():
    return table(3.569,1.778,0.04763,0.08014,0,0.06735,0.0889,0.0889,0.08457,0,0.05159,0.05319,0.0669)
def pool_table(l=2.54):
    return table(l,l/2,0.0508,0.118,5.3,0.0417,0.062,0.02095,0.137,7.14,0.0685,0.0645,0.00795)

@njit(cache=True)
def cue_state(S,i,V,phi,a,b,R):
    """Cue ball leaving the tip at speed V, direction phi (rad); tip offsets a (side), b (height) in ball radii."""
    S[i,2]=V*math.cos(phi); S[i,3]=V*math.sin(phi)
    wr=2.5*V*b/R
    S[i,4]=-wr*math.sin(phi); S[i,5]=wr*math.cos(phi); S[i,6]=-2.5*V*a/R
