import cv2, os, numpy as np
os.makedirs('output', exist_ok=True); cv2.setRNGSeed(0)
K = np.array([[1452.94, 0, 708], [0, 1452.94, 532], [0, 0, 1.]])
I = {n: cv2.imread(f'input/100_71{n}.JPG') for n in ('00', '02', '04')}
I['02dark'] = np.uint8(255 * (I['02'] / 255.) ** 2.5)
dets = {'SIFT': (cv2.SIFT_create(6000), cv2.NORM_L2), 'ORB': (cv2.ORB_create(6000), cv2.NORM_HAMMING), 'AKAZE': (cv2.AKAZE_create(), cv2.NORM_HAMMING)}
print('method pair        matches inliers ratio% epi_err(px)')
for name, (det, norm) in dets.items():
    feat = {n: det.detectAndCompute(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), None) for n, i in I.items()}
    for a, b in [('00', '02'), ('02', '04'), ('00', '04'), ('00', '02dark')]:
        (k1, d1), (k2, d2) = feat[a], feat[b]
        good = [p[0] for p in cv2.BFMatcher(norm).knnMatch(d1, d2, k=2) if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        p1 = np.float32([k1[m.queryIdx].pt for m in good]); p2 = np.float32([k2[m.trainIdx].pt for m in good])
        F, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 1.0, 0.999)
        s = mask.ravel() == 1; q1, q2 = p1[s], p2[s]
        l = cv2.computeCorrespondEpilines(q1.reshape(-1, 1, 2), 1, F)[:, 0]
        err = np.mean(np.abs(np.sum(l[:, :2] * q2, 1) + l[:, 2]))
        print(f'{name:6s} {a}-{b:8s} {len(good):7d} {s.sum():7d} {100*s.mean():5.1f} {err:8.3f}')
        if name == 'SIFT' and (a, b) in [('00', '02'), ('00', '04')]:
            inl = [m for m, ok in zip(good, s) if ok]
            cv2.imwrite(f'output/matches_{a}_{b}.jpg', cv2.drawMatches(I[a], k1, I[b], k2, inl[::max(1, len(inl)//60)], None, flags=2))
            A, Bm = I[a].copy(), I[b].copy()
            rng = np.random.default_rng(1)
            for j in rng.choice(len(q1), 12, replace=False):
                col = [int(c) for c in rng.integers(0, 255, 3)]
                for img, pt, other, which in [(Bm, q2[j], q1[j], 1), (A, q1[j], q2[j], 2)]:
                    x = cv2.computeCorrespondEpilines(other.reshape(1, 1, 2), which, F)[0, 0]
                    w = img.shape[1]
                    cv2.line(img, (0, int(-x[2]/x[1])), (w, int(-(x[2]+x[0]*w)/x[1])), col, 2)
                    cv2.circle(img, (int(pt[0]), int(pt[1])), 8, col, -1)
            cv2.imwrite(f'output/epilines_{a}_{b}.jpg', np.hstack([A, Bm]))
            E = K.T @ F @ K
            _, R, t, _ = cv2.recoverPose(E, q1, q2, K)
            np.set_printoptions(precision=5, suppress=True)
            print('F =\n', np.array2string(F, formatter={'float_kind': lambda v: f'{v:.4e}'}), '\nE =\n', E / np.linalg.norm(E), '\nR =\n', R, '\nt (unit) =', t.ravel(),
                  '\nrotation angle %.1f deg' % np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])))
