import numpy as np
from stiff import beam_k, skew, PETG, travels, spring_K, knob_K_tilt
E_, G_ = PETG
def rect(w,t):
    a,b=max(w,t),min(w,t)
    J=a*b**3*(1/3-0.21*b/a*(1-b**4/(12*a**4)))
    return dict(A=w*t, Iy=w*t**3/12, Iz=t*w**3/12, J=J)
def structure_K(nodes, elems, fixed, master, ref, E=E_, G=G_):
    """elems: (i,j,sec) sec dict mit A,Iy,Iz,J; Iy: Biegung um horizontale Querachse (z-Durchbiegung).
    fixed: Knoten eingespannt; master: Knoten starr an ref gekoppelt. Rückgabe 6x6 an ref."""
    N=len(nodes); nodes=np.asarray(nodes,float)
    K=np.zeros((6*N,6*N))
    for i,j,s in elems:
        ke=beam_k(nodes[i],nodes[j],E,G,s['A'],s['Iy'],s['Iz'],s['J'],np.array([0,0,1.0]))
        idx=np.r_[6*i:6*i+6,6*j:6*j+6]; K[np.ix_(idx,idx)]+=ke
    fixed=set(fixed); master=list(master)
    free=[n for n in range(N) if n not in fixed and n not in master]
    nf=6*len(free)
    T=np.zeros((6*N,nf+6))
    for k,n in enumerate(free): T[6*n:6*n+6,6*k:6*k+6]=np.eye(6)
    for n in master:
        Tm=np.eye(6); Tm[:3,3:]=-skew(nodes[n]-np.asarray(ref)); T[6*n:6*n+6,nf:]=Tm
    Kr=T.T@K@T
    Kff=Kr[:nf,:nf]; Kfm=Kr[:nf,nf:]; Kmm=Kr[nf:,nf:]
    return Kmm-Kfm.T@np.linalg.solve(Kff,Kfm)
def spiral_plate(r_in=6, r_out=27, arms=3, sweep=270, w=2.0, t=1.6, z=0, nel=40, ref=(0,0,0), ease=False):
    """Planare Spiralfeder: innen Nabe (master), außen eingespannt. ease: Arm läuft tangential in Nabe und Ring ein."""
    nodes=[];elems=[];fixed=[];master=[]
    s=rect(w,t)
    for a in range(arms):
        ph=2*np.pi*a/arms; base=len(nodes)
        for k in range(nel+1):
            f=k/nel; g=3*f*f-2*f**3 if ease else f; r=r_in+(r_out-r_in)*g; th=ph+np.radians(sweep)*f
            nodes.append([r*np.cos(th),r*np.sin(th),z])
        for k in range(nel): elems.append((base+k,base+k+1,s))
        master.append(base); fixed.append(base+nel)
    return structure_K(nodes,elems,fixed,master,ref)
def blade(p0,p1,width_dir,w,t,nel=20):
    """Blattfeder als Balken von p0 nach p1; w = Breite (in width_dir), t = Dicke."""
    return p0,p1,width_dir,w,t,nel
def blades_K(blades, ref, fixed_end=0):
    """Blattfedern: p0 eingespannt, p1 starr an ref. Breitenrichtung beliebig -> eigener Frame."""
    Kt=np.zeros((6,6))
    for p0,p1,wd,w,t,nel in blades:
        p0=np.asarray(p0,float);p1=np.asarray(p1,float);wd=np.asarray(wd,float)
        # beam_k nutzt up=z zur Querachse; für beliebige Breite: lokale Geometrie so drehen, dass Breite in Querrichtung ey liegt
        ex=(p1-p0)/np.linalg.norm(p1-p0); ey=wd-(wd@ex)*ex; ey/=np.linalg.norm(ey); ez=np.cross(ex,ey)
        # im lokalen System: Balken entlang x, Breite entlang y (Iz=t w^3/12 für Biegung in y), Dicke entlang z
        L=np.linalg.norm(p1-p0); s=rect(w,t)
        nodes=[[L*k/nel,0,0] for k in range(nel+1)]
        el=[(k,k+1,s) for k in range(nel)]
        Kl=structure_K(nodes,el,[0],[nel],[L,0,0])
        R=np.array([ex,ey,ez]).T  # local->global
        RR=np.kron(np.eye(2),R); Kg=RR@Kl@RR.T
        Tm=np.eye(6); Tm[:3,3:]=-skew(p1-np.asarray(ref)); Kt+=Tm.T@Kg@Tm
    return Kt
def series(K1,K2): return np.linalg.inv(np.linalg.inv(K1)+np.linalg.inv(K2))
