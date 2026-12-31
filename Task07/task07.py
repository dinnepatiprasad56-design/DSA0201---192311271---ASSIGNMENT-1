import cv2, glob, os, numpy as np
os.makedirs('output', exist_ok=True)
obj = np.zeros((54, 3), np.float32); obj[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2)   # unit = 1 square
crit = (3, 30, 0.001)
O, L, R, ids = [], [], [], []
for fl in sorted(glob.glob('input/left*.jpg')):
    fr = fl.replace('left', 'right')
    a, b = cv2.imread(fl, 0), cv2.imread(fr, 0)
    okl, cl = cv2.findChessboardCorners(a, (9, 6)); okr, cr = cv2.findChessboardCorners(b, (9, 6))
    if not (okl and okr): continue
    L.append(cv2.cornerSubPix(a, cl, (11, 11), (-1, -1), crit)); R.append(cv2.cornerSubPix(b, cr, (11, 11), (-1, -1), crit))
    O.append(obj); ids.append(fl[-6:-4])
size = a.shape[::-1]
_, K1, D1, rv, tv = cv2.calibrateCamera(O, L, size, None, None)
_, K2, D2, _, _ = cv2.calibrateCamera(O, R, size, None, None)
rms, K1, D1, K2, D2, Rm, T, E, F = cv2.stereoCalibrate(O, L, R, K1, D1, K2, D2, size, flags=cv2.CALIB_FIX_INTRINSIC)
R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, size, Rm, T, alpha=0)
f, B = P1[0, 0], -P2[0, 3] / P2[0, 0]
print(f'pairs {len(ids)}, stereo RMS {rms:.3f} px, rectified f = {f:.1f} px, baseline B = {B:.3f} squares')
m1 = cv2.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_32FC1)
m2 = cv2.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_32FC1)
sgbm = cv2.StereoSGBM_create(0, 224, 7, P1=8*49, P2=32*49, uniquenessRatio=5, speckleWindowSize=100, speckleRange=2)
errs, derr, verr = [], [], []
print('pair | disparity(px) | Z stereo | Z reference | error % | Z dense map')
for k, i in enumerate(ids):
    a = cv2.remap(cv2.imread(f'input/left{i}.jpg', 0), *m1, cv2.INTER_LINEAR)
    b = cv2.remap(cv2.imread(f'input/right{i}.jpg', 0), *m2, cv2.INTER_LINEAR)
    pl = cv2.undistortPoints(L[k], K1, D1, R=R1, P=P1)[:, 0]; pr = cv2.undistortPoints(R[k], K2, D2, R=R2, P=P2)[:, 0]
    verr.append(np.abs(pl[:, 1] - pr[:, 1]).mean())
    disp = pl[:, 0] - pr[:, 0]
    Z = np.median(f * B / disp)
    ref_pts = (cv2.Rodrigues(rv[k])[0] @ obj.T + tv[k]).T @ R1.T     # board pose from left camera only
    ref = np.median(ref_pts[:, 2]); errs.append(100 * abs(Z - ref) / ref)
    D = sgbm.compute(a, b) / 16.0
    mask = np.zeros(a.shape, np.uint8); cv2.fillConvexPoly(mask, cv2.convexHull(pl.astype(np.int32)), 1)
    v = D[(mask == 1) & (D > 0)]
    Zd = f * B / np.median(v) if len(v) > 500 else float('nan')
    if len(v) > 500: derr.append(100 * abs(Zd - ref) / ref)
    print(f'{i}   | {np.median(disp):6.1f} | {Z:6.2f} | {ref:6.2f} | {errs[-1]:5.2f} | {Zd:6.2f}')
    if i in ('01', '04', '09'):
        pair = cv2.cvtColor(np.hstack([a, b]), cv2.COLOR_GRAY2BGR)
        for y in range(30, size[1], 40): cv2.line(pair, (0, y), (pair.shape[1], y), (0, 255, 0), 1)
        cv2.imwrite(f'output/rectified{i}.jpg', pair)
        col = cv2.applyColorMap(np.uint8(np.clip(D, 0, 224) * 255 / 224), cv2.COLORMAP_JET)
        cv2.putText(col, f'board Z = {Z:.2f} squares', (20, 40), 0, 1, (255, 255, 255), 2)
        cv2.imwrite(f'output/disparity{i}.jpg', np.hstack([cv2.cvtColor(a, cv2.COLOR_GRAY2BGR), col]))
        orb = cv2.ORB_create(1000); k1, d1 = orb.detectAndCompute(a, None); k2, d2 = orb.detectAndCompute(b, None)
        good = [m for m in cv2.BFMatcher(cv2.NORM_HAMMING, True).match(d1, d2) if abs(k1[m.queryIdx].pt[1] - k2[m.trainIdx].pt[1]) < 2]
        cv2.imwrite(f'output/matches{i}.jpg', cv2.drawMatches(a, k1, b, k2, good[:60], None, flags=2))
print(f'mean vertical misalignment after rectification {np.mean(verr):.3f} px')
print(f'mean distance error: corners {np.mean(errs):.2f}%, dense map {np.mean(derr):.2f}% over {len(derr)} pairs')
