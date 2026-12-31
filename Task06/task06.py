import cv2, glob, os, numpy as np
os.makedirs('output', exist_ok=True)
COLS, ROWS, SQUARE = 9, 6, 1.0          # inner corners; SQUARE = side length (1 = "square units")
obj = np.zeros((COLS * ROWS, 3), np.float32)
obj[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2) * SQUARE
objp, imgp, names = [], [], []
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
files = sorted(glob.glob('input/*.jpg'))
for f in files:
    g = cv2.imread(f, 0)
    ok, c = cv2.findChessboardCorners(g, (COLS, ROWS))
    if not ok: continue
    c = cv2.cornerSubPix(g, c, (11, 11), (-1, -1), crit)
    objp.append(obj); imgp.append(c); names.append(os.path.basename(f))
rms, K, dist, rv, tv = cv2.calibrateCamera(objp, imgp, g.shape[::-1], None, None)
np.set_printoptions(suppress=True, precision=4)
print(f'Used {len(names)} of {len(files)} images, RMS reprojection error {rms:.4f} px')
print('Intrinsic matrix K:\n', K)
print(f'fx={K[0,0]:.2f} fy={K[1,1]:.2f} cx={K[0,2]:.2f} cy={K[1,2]:.2f}')
print('Distortion (k1 k2 p1 p2 k3):', dist.ravel())
print('Extrinsics (rotation vector, translation in square units) and per-image error:')
for n, o, p, r, t in zip(names, objp, imgp, rv, tv):
    proj, _ = cv2.projectPoints(o, r, t, K, dist)
    err = np.sqrt(np.mean(np.sum((proj - p) ** 2, axis=2)))
    print(f'{n}: r={r.ravel().round(3)} t={t.ravel().round(2)} err={err:.3f}px')

# world -> camera -> image for one point, step by step
R0 = cv2.Rodrigues(rv[0])[0]; Xw = np.array([4.0, 2.0, 0.0])
Xc = R0 @ Xw + tv[0].ravel(); x, y = Xc[0] / Xc[2], Xc[1] / Xc[2]
k1, k2, p1, p2, k3 = dist.ravel()
r2 = x*x + y*y; radial = 1 + k1*r2 + k2*r2**2 + k3*r2**3
xd = x*radial + 2*p1*x*y + p2*(r2 + 2*x*x); yd = y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y
u, v = K[0,0]*xd + K[0,2], K[1,1]*yd + K[1,2]
det = imgp[0][2 * COLS + 4, 0]
print('R =\n', R0, '\nXw =', Xw, ' Xc =', Xc, f'\nnormalised ({x:.4f}, {y:.4f}) r^2={r2:.4f}')
print(f'projected pixel ({u:.2f}, {v:.2f}), detected ({det[0]:.2f}, {det[1]:.2f})')

def bend(pts):      # mean distance of chessboard rows from a straight line
    out = []
    for row in pts.reshape(ROWS, COLS, 2):
        q = row - row.mean(0)
        out.append(np.abs(q @ np.linalg.svd(q)[2][1]).mean())
    return np.mean(out)
before = np.mean([bend(p) for p in imgp])
after = np.mean([bend(cv2.undistortPoints(p, K, dist, P=K)) for p in imgp])
print(f'Row straightness error: {before:.3f} px before, {after:.3f} px after undistortion')

for n in names[:3]:
    img = cv2.imread('input/' + n)
    cv2.imwrite('output/undist_' + n, np.hstack([img, cv2.undistort(img, K, dist)]))
    i = names.index(n); vis = img.copy()
    cv2.drawChessboardCorners(vis, (COLS, ROWS), imgp[i], True)
    cv2.drawFrameAxes(vis, K, dist, rv[i], tv[i], 3)
    cv2.imwrite('output/pose_' + n, vis)
np.savez('output/calibration.npz', K=K, dist=dist, rvecs=rv, tvecs=tv)
