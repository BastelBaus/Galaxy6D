import numpy as np, trimesh, manifold3d as mf
P, D, B = 3.0, 0.75, 1.3          # Steigung, Gangtiefe, Zahnbasis (axial)
def helix_tooth(r_root, r_tip, z0, z1, n_per_turn=180):
    turns=(z1-z0)/P; N=int(turns*n_per_turn)+1
    th=np.linspace(0, 2*np.pi*turns, N); zc=z0+th/(2*np.pi)*P
    prof=[(r_root,-B/2),(r_tip,0.0),(r_root,B/2)]
    V=[]
    for t,z in zip(th,zc):
        for r,dz in prof: V.append((r*np.cos(t), r*np.sin(t), z+dz))
    V=np.array(V); F=[]
    for i in range(N-1):
        a=3*i; b=3*(i+1)
        for k in range(3):
            k2=(k+1)%3; F+= [[a+k,b+k,b+k2],[a+k,b+k2,a+k2]]
    F+= [[0,2,1],[3*(N-1),3*(N-1)+1,3*(N-1)+2]]
    m=trimesh.Trimesh(V,np.array(F),process=True); trimesh.repair.fix_winding(m); trimesh.repair.fix_normals(m)
    if m.volume<0: m.invert()
    return m
def to_mf(m): return mf.Manifold(mf.Mesh(np.asarray(m.vertices,np.float32),np.asarray(m.faces,np.uint32)))
def from_mf(M):
    k=M.to_mesh(); return trimesh.Trimesh(np.asarray(k.vert_properties)[:,:3],np.asarray(k.tri_verts))
def cyl(r,z0,z1): return mf.Manifold.cylinder(z1-z0,r,r,256).translate((0,0,z0))
