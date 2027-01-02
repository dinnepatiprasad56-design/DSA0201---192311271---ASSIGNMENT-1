import cv2, glob, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import Delaunay
os.makedirs('output', exist_ok=True); cv2.setRNGSeed(0)
K = np.array([[1452.94, 0, 708], [0, 1452.94, 532], [0, 0, 1.]])
files = sorted(glob.glob('input/*.JPG')); imgs = [cv2.imread(f) for f in files]
clahe = cv2.createCLAHE(2.0, (8, 8)); sift = cv2.SIFT_create(8000)
feat = [sift.detectAndCompute(clahe.apply(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)), None) for i in imgs]
def match(a, b):
    return [(m.queryIdx, m.trainIdx) for m, n in cv2.BFMatcher().knnMatch(feat[a][1], feat[b][1], k=2) if m.distance < 0.75*n.distance]
pt = lambda i, ids: np.float64([feat[i][0][j].pt for j in ids])
poses, X, col, obs, owner = {}, [], [], [], {}      # obs: (camera, point, xy); owner: (camera, keypoint) -> point
def project(P, Xs):
    x = Xs @ P[:, :3].T + P[:, 3]; x = x @ K.T
    return x[:, :2] / x[:, 2:], x[:, 2]
def add_points(a, b, m):
    m = [(i, j) for i, j in m if (a, i) not in owner and (b, j) not in owner]
    if not m: return
    p1, p2 = pt(a, [i for i, _ in m]), pt(b, [j for _, j in m])
    Y = cv2.triangulatePoints(K @ poses[a], K @ poses[b], p1.T, p2.T); Y = (Y[:3]/Y[3]).T
    r1, z1 = project(poses[a], Y); r2, z2 = project(poses[b], Y)
    ok = (z1 > 0) & (z2 > 0) & (np.linalg.norm(r1-p1, axis=1) < 2) & (np.linalg.norm(r2-p2, axis=1) < 2)
    for k in np.flatnonzero(ok):
        i, j = m[k]; n = len(X); X.append(Y[k]); x, y = p1[k].astype(int); col.append(imgs[a][y, x][::-1])
        owner[(a, i)] = owner[(b, j)] = n; obs.extend([(a, n, p1[k]), (b, n, p2[k])])
m = match(0, 1); p1, p2 = pt(0, [i for i, _ in m]), pt(1, [j for _, j in m])
E, mask = cv2.findEssentialMat(p1, p2, K, cv2.RANSAC, 0.999, 1.0)
_, R, t, mask = cv2.recoverPose(E, p1, p2, K, mask=mask)
poses[0] = np.eye(3, 4); poses[1] = np.c_[R, t]
add_points(0, 1, [mm for mm, s in zip(m, mask.ravel()) if s])
print(f'initial pair: {len(X)} points')
for c in range(2, len(files)):
    m = match(c-1, c)
    known = [(owner[(c-1, i)], j) for i, j in m if (c-1, i) in owner]
    P3 = np.float64([X[n] for n, _ in known]); P2 = pt(c, [j for _, j in known])
    ok, r, t, inl = cv2.solvePnPRansac(P3, P2, K, None, reprojectionError=4, iterationsCount=1000)
    poses[c] = np.c_[cv2.Rodrigues(r)[0], t]
    for k in inl.ravel():
        n, j = known[k]
        if (c, j) not in owner: owner[(c, j)] = n; obs.append((c, n, P2[k]))
    before = len(X); add_points(c-1, c, m)
    if c >= 2: add_points(c-2, c, match(c-2, c))
    print(f'camera {c}: PnP inliers {len(inl)}/{len(known)}, new points {len(X)-before}')

# bundle adjustment (refine all cameras and points together)
X = np.array(X); nc = len(files)
ci = np.array([o[0] for o in obs]); pi = np.array([o[1] for o in obs]); uv = np.array([o[2] for o in obs])
cam = np.array([np.r_[cv2.Rodrigues(poses[c][:, :3])[0].ravel(), poses[c][:, 3]] for c in range(nc)])
def residual(v):
    cm = v[:6*nc].reshape(nc, 6); P = v[6*nc:].reshape(-1, 3)
    rv = cm[ci, :3]; th = np.linalg.norm(rv, axis=1, keepdims=True); k = rv / (th + 1e-12); q = P[pi]
    q = q*np.cos(th) + np.cross(k, q)*np.sin(th) + k*np.sum(k*q, 1, keepdims=True)*(1-np.cos(th)) + cm[ci, 3:]
    return (K[0, 0]*q[:, :2]/q[:, 2:] + K[:2, 2] - uv).ravel()
S = lil_matrix((2*len(obs), 6*nc + 3*len(X)), dtype=int); row = np.arange(len(obs))
for s in range(6): S[2*row, 6*ci+s] = 1; S[2*row+1, 6*ci+s] = 1
for s in range(3): S[2*row, 6*nc+3*pi+s] = 1; S[2*row+1, 6*nc+3*pi+s] = 1
x0 = np.r_[cam.ravel(), X.ravel()]
rms = lambda r: np.sqrt(np.mean(np.sum(r.reshape(-1, 2)**2, 1)))
before = rms(residual(x0))
sol = least_squares(residual, x0, jac_sparsity=S, loss='huber', max_nfev=40, x_scale='jac', method='trf')
cam = sol.x[:6*nc].reshape(nc, 6); X = sol.x[6*nc:].reshape(-1, 3)
print(f'points {len(X)}, observations {len(obs)}, reprojection RMS {before:.3f} -> {rms(residual(sol.x)):.3f} px')
C = np.array([-cv2.Rodrigues(c[:3])[0].T @ c[3:] for c in cam])
np.savetxt('output/camera_positions.csv', C, delimiter=',', header='X,Y,Z', comments='')

# remove outliers, then build a surface by Delaunay triangulation seen from the middle camera
col = np.array(col)
med = np.median(X, 0); d = np.linalg.norm(X-med, axis=1); keep = d < np.percentile(d, 96)
P, Cc = X[keep], col[keep]
mid = nc//2; Pm = np.c_[cv2.Rodrigues(cam[mid, :3])[0], cam[mid, 3:]]
u, z = project(Pm, P); tri = Delaunay(u).simplices
edge = np.max([np.linalg.norm(P[tri[:, i]]-P[tri[:, (i+1) % 3]], axis=1) for i in range(3)], axis=0)
tri = tri[edge < 4*np.median(edge)]
print(f'point cloud {len(P)} points, mesh {len(tri)} triangles')
def ply(name, faces):
    with open(name, 'w') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n')
        if faces is not None: f.write(f'element face {len(faces)}\nproperty list uchar int vertex_indices\n')
        f.write('end_header\n')
        for p, c in zip(P, Cc): f.write('%.5f %.5f %.5f %d %d %d\n' % (*p, *c))
        if faces is not None:
            for t in faces: f.write('3 %d %d %d\n' % tuple(t))
ply('output/point_cloud.ply', None); ply('output/mesh.ply', tri)
def view(name, mesh):
    fig = plt.figure(figsize=(12, 5))
    for i, (el, az, title) in enumerate([(0, -90, 'elevated / top'), (-60, -75, 'oblique')]):
        a = fig.add_subplot(1, 2, i+1, projection='3d')
        Q = P[:, [0, 2, 1]] * [1, 1, -1]
        if mesh:
            fc = Cc[tri].mean(1)/255
            s = a.plot_trisurf(Q[:, 0], Q[:, 1], Q[:, 2], triangles=tri, linewidth=0); s.set_facecolors(fc)
        else:
            a.scatter(*Q.T, c=Cc/255, s=0.6)
            CQ = C[:, [0, 2, 1]] * [1, 1, -1]; a.scatter(*CQ.T, c='red', marker='^', s=40)
        a.view_init(90 if i == 0 else 30, az); a.set_title(title)
    plt.tight_layout(); plt.savefig(name, dpi=140)
view('output/point_cloud.png', False); view('output/mesh.png', True)
k1 = feat[0][0]; k2 = feat[1][0]
mm = [cv2.DMatch(i, j, 0) for i, j in match(0, 1)]
cv2.imwrite('output/matches.jpg', cv2.drawMatches(imgs[0], k1, imgs[1], k2, mm[::max(1, len(mm)//60)], None, flags=2))
