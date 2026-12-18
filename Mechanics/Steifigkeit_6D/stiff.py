import numpy as np
def skew(r): return np.array([[0,-r[2],r[1]],[r[2],0,-r[0]],[-r[1],r[0],0]])
def beam_k(p1,p2,E,G,A,Iy,Iz,J,up):
    L=np.linalg.norm(p2-p1); ex=(p2-p1)/L
    ey=np.cross(up,ex); ey/=np.linalg.norm(ey); ez=np.cross(ex,ey)
    R=np.array([ex,ey,ez]); k=np.zeros((12,12))
    a=E*A/L; t=G*J/L
    k[0,0]=k[6,6]=a; k[0,6]=k[6,0]=-a
    k[3,3]=k[9,9]=t; k[3,9]=k[9,3]=-t
    for (v,th,I,s) in [(1,5,Iz,1),(2,4,Iy,-1)]:
        c=E*I/L**3
        idx=[v,th,v+6,th+6]
        m=c*np.array([[12,6*L*s,-12,6*L*s],[6*L*s,4*L*L,-6*L*s,2*L*L],[-12,-6*L*s,12,-6*L*s],[6*L*s,2*L*L,-6*L*s,4*L*L]])
        for i in range(4):
            for j in range(4): k[idx[i],idx[j]]+=m[i,j]
    T=np.kron(np.eye(4),R)
    return T.T@k@T
def coil_K(D,n,H,E,G,sec,phase=0.0,nel_per_turn=48):
    """6x6 Steifigkeit am oberen Scheibenmittelpunkt (0,0,H), unten eingespannt."""
    if sec[0]=='sq': a=sec[1]; A=a*a; I=a**4/12; J=0.1406*a**4
    else: d=sec[1]; A=np.pi*d*d/4; I=np.pi*d**4/64; J=2*I
    N=int(n*nel_per_turn)+1; t=np.linspace(0,2*np.pi*n,N)+phase
    P=np.c_[D/2*np.cos(t),D/2*np.sin(t),np.linspace(0,H,N)]
    K=np.zeros((6*N,6*N))
    for i in range(N-1):
        ke=beam_k(P[i],P[i+1],E,G,A,I,I,J,np.array([0,0,1.0]))
        s=np.r_[6*i:6*i+12]; K[np.ix_(s,s)]+=ke
    top=np.r_[6*(N-1):6*N]; inner=np.r_[6:6*(N-1)]
    Kmm=K[np.ix_(top,top)]; Kmi=K[np.ix_(top,inner)]; Kii=K[np.ix_(inner,inner)]
    Kc=Kmm-Kmi@np.linalg.solve(Kii,Kmi.T)
    r=P[-1]-np.array([0,0,H]); T=np.eye(6); T[:3,3:]=-skew(r)   # Endpunkt <- Mittelpunkt
    return T.T@Kc@T
def spring_K(D,n,H,E,G,sec,starts=1):
    return sum(coil_K(D,n,H,E,G,sec,phase=2*np.pi*k/starts) for k in range(starts))
def rotz(K,ang):
    c,s=np.cos(ang),np.sin(ang); R=np.array([[c,-s,0],[s,c,0],[0,0,1]]); RR=np.kron(np.eye(2),R)
    return RR@K@RR.T
def knob_K(Ks,r,H,zP,angles=(90,210,330)):
    Kt=np.zeros((6,6))
    for a in angles:
        ar=np.radians(a); c=np.array([r*np.cos(ar),r*np.sin(ar),H])
        K=rotz(Ks,ar)
        T=np.eye(6); T[:3,3:]=-skew(c-np.array([0,0,zP]))
        Kt+=T.T@K@T
    return Kt
PETG=(2000.,2000/2/1.38); STEEL=(200000.,79000.)
def travels(Kt,F=2.0,Rrim=25.0):
    C=np.linalg.inv(Kt); d=np.diag(C)
    return np.r_[d[:3]*F, d[3:]*F*Rrim*Rrim]   # mm am Knopf / mm am Rand bei 2 N Fingerkraft
def rotmat(axis_from, axis_to):
    a=axis_from/np.linalg.norm(axis_from); b=axis_to/np.linalg.norm(axis_to)
    v=np.cross(a,b); c=a@b
    if np.linalg.norm(v)<1e-12: return np.eye(3)
    V=skew(v); return np.eye(3)+V+V@V*(1/(1+c))
def knob_K_tilt(Ks,r_top,H,zP,beta,gamma,angles=(90,210,330),nsp=None):
    """Federn mit Kopf bei Radius r_top, Achse um beta radial (nach außen +) und gamma tangential geneigt.
    angles: Positionen; gamma alternierend wenn nsp=6 (Hexapod)."""
    Kt=np.zeros((6,6))
    for i,a in enumerate(angles):
        ar=np.radians(a); er=np.array([np.cos(ar),np.sin(ar),0]); et=np.array([-np.sin(ar),np.cos(ar),0])
        g=gamma*((-1)**i if nsp==6 else 1)
        ax=np.cos(np.radians(beta))*np.cos(np.radians(g))*np.array([0,0,1.])+np.sin(np.radians(beta))*er+np.cos(np.radians(beta))*np.sin(np.radians(g))*et
        top=r_top*er+np.array([0,0,H])
        R=rotz(np.eye(6),0)[:3,:3]
        Rm=rotmat(np.array([0,0,1.]),ax)@np.array([[np.cos(ar),-np.sin(ar),0],[np.sin(ar),np.cos(ar),0],[0,0,1]])
        RR=np.kron(np.eye(2),Rm); K=RR@Ks@RR.T
        T=np.eye(6); T[:3,3:]=-skew(top-np.array([0,0,zP]))
        Kt+=T.T@K@T
    return Kt
