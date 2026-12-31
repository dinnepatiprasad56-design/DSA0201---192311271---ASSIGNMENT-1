import cv2, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.makedirs('output', exist_ok=True); cv2.setRNGSeed(0)

# A) castle: sparse 3D point cloud from two views
K = np.array([[1452.94, 0, 708], [0, 1452.94, 532], [0, 0, 1.]])
sift = cv2.SIFT_create(8000)
def recon(a, b, draw=False):
    A, B = cv2.imread(f'input/100_71{a}.JPG'), cv2.imread(f'input/100_71{b}.JPG')
    k1, d1 = sift.detectAndCompute(A, None); k2, d2 = sift.detectAndCompute(B, None)
    good = [m for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2) if m.distance < 0.75 * n.distance]
    p1 = np.float64([k1[m.queryIdx].pt for m in good]); p2 = np.float64([k2[m.trainIdx].pt for m in good])
    E, mask = cv2.findEssentialMat(p1, p2, K, cv2.RANSAC, 0.999, 1.0)
    _, R, t, mask = cv2.recoverPose(E, p1, p2, K, mask=mask)
    s = mask.ravel() > 0
    P1 = K @ np.eye(3, 4); P2 = K @ np.c_[R, t]
    X = cv2.triangulatePoints(P1, P2, p1[s].T, p2[s].T); X = (X[:3] / X[3]).T
    def rep(P, p):
        x = P @ np.c_[X, np.ones(len(X))].T
        return np.linalg.norm((x[:2] / x[2]).T - p, axis=1)
    err = (rep(P1, p1[s]) + rep(P2, p2[s])) / 2
    C2 = -R.T @ t.ravel()
    v1, v2 = X, X - C2
    ang = np.degrees(np.arccos(np.sum(v1 * v2, 1) / np.linalg.norm(v1, axis=1) / np.linalg.norm(v2, axis=1)))
    keep = (err < 2) & (X[:, 2] > 0) & (X[:, 2] < 50)
    print(f'views {a}-{b}: matches {len(good)}, 3D points {keep.sum()}, mean reprojection {err[keep].mean():.3f} px, median triangulation angle {np.median(ang[keep]):.1f} deg')
    if draw:
        inl = [m for m, ok in zip(good, s) if ok]
        cv2.imwrite('output/matches.jpg', cv2.drawMatches(A, k1, B, k2, inl[::max(1, len(inl)//60)], None, flags=2))
        col = np.array([A[int(y), int(x)][::-1] for x, y in p1[s][keep]]) / 255
        P = X[keep]
        fig = plt.figure(figsize=(14, 5))
        for i, (el, az, tit) in enumerate([(-90, -90, 'front'), (0, -90, 'top'), (-55, -60, 'oblique')]):
            ax = fig.add_subplot(1, 3, i+1, projection='3d'); ax.scatter(*P.T, c=col, s=1)
            ax.view_init(el, az); ax.set_title(tit); ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        plt.tight_layout(); plt.savefig('output/point_cloud.png', dpi=130)
        np.savetxt('output/points3d.csv', P, delimiter=',', header='X,Y,Z', comments='')
recon('01', '02', True)
recon('01', '04')

# B) accuracy check against a real reference: chessboard squares (true side = 1 unit)
obj = np.zeros((54, 3), np.float32); obj[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2)
def corners(f):
    g = cv2.imread(f, 0); ok, c = cv2.findChessboardCorners(g, (9, 6))
    return cv2.cornerSubPix(g, c, (11, 11), (-1, -1), (3, 30, 0.001)) if ok else None
L, R = [], []
for i in ['01', '02', '03', '04', '05', '06', '07', '08', '11', '12', '13', '14']:   # pair 09 is held out
    a, b = corners(f'input/stereo/left{i}.jpg'), corners(f'input/stereo/right{i}.jpg')
    if a is not None and b is not None: L.append(a); R.append(b)
O = [obj] * len(L); size = (640, 480)
_, K1, D1, _, _ = cv2.calibrateCamera(O, L, size, None, None)
_, K2, D2, _, _ = cv2.calibrateCamera(O, R, size, None, None)
_, K1, D1, K2, D2, Rm, T, _, _ = cv2.stereoCalibrate(O, L, R, K1, D1, K2, D2, size, flags=cv2.CALIB_FIX_INTRINSIC)
pl = cv2.undistortPoints(corners('input/stereo/left09.jpg'), K1, D1)[:, 0]
pr = cv2.undistortPoints(corners('input/stereo/right09.jpg'), K2, D2)[:, 0]
X = cv2.triangulatePoints(np.eye(3, 4), np.c_[Rm, T], pl.T, pr.T); X = (X[:3] / X[3]).T
G = X.reshape(6, 9, 3)
for name, meas, true in [('one square (mean of horizontal edges)', np.linalg.norm(np.diff(G, axis=1), axis=2).mean(), 1),
                         ('board width, 8 squares', np.linalg.norm(G[0, 8] - G[0, 0]), 8),
                         ('board height, 5 squares', np.linalg.norm(G[5, 0] - G[0, 0]), 5),
                         ('board diagonal', np.linalg.norm(G[5, 8] - G[0, 0]), np.sqrt(89))]:
    print(f'{name}: estimated {meas:.4f}, reference {true:.4f}, error {100*abs(meas-true)/true:.2f}%')
