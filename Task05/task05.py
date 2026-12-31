import cv2, glob, os, time, numpy as np
from skimage.feature import local_binary_pattern
os.makedirs('output', exist_ok=True)
times = {}
def timed(name, t0): times[name] = (time.time() - t0) * 1000

# 1. medical: highlight bright candidate regions in MRI (not a diagnosis)
t0 = time.time()
for k in (1, 2):
    g = cv2.resize(cv2.imread(f'input/mri{k}.jpg', 0), (400, 400))
    brain = cv2.threshold(g, 20, 255, 0)[1]
    brain = cv2.erode(brain, np.ones((25, 25), np.uint8))          # drop skull rim
    m = ((g > np.percentile(g[brain > 0], 95)) & (brain > 0)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    out = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(out, cv2.findContours(m, 0, 2)[0], -1, (0, 0, 255), 2)
    cv2.imwrite(f'output/medical{k}.jpg', np.hstack([cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), out]))
    print(f'MRI {k}: candidate area {100 * (m > 0).sum() / (brain > 0).sum():.1f}% of eroded brain mask')
timed('medical', t0)

# 2. content-based image retrieval: colour + texture + shape
def desc(img):
    img = cv2.resize(img, (256, 256)); g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    col = cv2.calcHist([cv2.cvtColor(img, cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    tex = np.histogram(local_binary_pattern(g, 8, 1, 'uniform'), bins=10, range=(0, 10))[0].astype(float)
    hu = cv2.HuMoments(cv2.moments(cv2.Canny(g, 80, 160))).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    return col / col.sum(), tex / tex.sum(), hu
dist = lambda a, b: 0.6 * np.abs(a[0]-b[0]).sum() + 0.3 * np.abs(a[1]-b[1]).sum() + 0.01 * np.abs(a[2]-b[2]).mean()
files = sorted(glob.glob('input/db/*.jpg'))
db = [desc(cv2.imread(f)) for f in files]
t0 = time.time()
for q in (0, 40, 80):
    order = np.argsort([dist(db[q], d) for d in db])[:5]
    cv2.imwrite(f'output/cbir{q}.jpg', np.hstack([cv2.resize(cv2.imread(files[i]), (200, 160)) for i in order]))
timed('cbir_search', t0)
hit = 0
for i, f in enumerate(files):     # query = cropped and brightened copy
    im = cv2.imread(f); h, w = im.shape[:2]
    q = desc(cv2.convertScaleAbs(im[h//20:-h//20, w//20:-w//20], alpha=1.1, beta=8))
    hit += i == int(np.argmin([dist(q, d) for d in db]))
print(f'CBIR: database {len(files)}, altered-copy top-1 accuracy {100 * hit / len(files):.1f}%')

# 3. video processing: motion detection and high-activity event
cap = cv2.VideoCapture('input/vtest.avi'); bg = cv2.createBackgroundSubtractorMOG2(300, 40)
levels, keys, last, keyimgs, peak = [], [], None, [], (0, None)
t0 = time.time(); i = 0
while True:
    ok, f = cap.read()
    if not ok: break
    m = cv2.morphologyEx((bg.apply(f) == 255).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    a = (m > 0).mean(); levels.append(a)
    if i >= 50 and a > peak[0]: peak = (a, np.hstack([f, cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)]), i)
    # 4. multimedia: key frame when the colour histogram changes, or every 200 frames
    h = cv2.normalize(cv2.calcHist([cv2.cvtColor(f, cv2.COLOR_BGR2HSV)], [0, 2], None, [30, 32], [0, 180, 0, 256]), None)
    if last is None or cv2.compareHist(last, h, cv2.HISTCMP_BHATTACHARYYA) > 0.08 or i - keys[-1] >= 200:
        keys.append(i); keyimgs.append(cv2.resize(f, (240, 180))); last = h
    i += 1
timed('video+keyframes', t0)
lv = np.array(levels[50:]); thr = lv.mean() + lv.std()
cv2.imwrite('output/activity.jpg', peak[1]); cv2.imwrite('output/keyframes.jpg', np.hstack(keyimgs[:5]))
print(f'Video: {i} frames, mean moving area {100*lv.mean():.2f}%, high-activity frames {(lv > thr).sum()}, peak frame {peak[2]}')
print(f'Multimedia: {len(keys)} key frames from {i} frames')

# 5. virtual reality: scene depth from a stereo pair
t0 = time.time()
L = cv2.resize(cv2.imread('input/aloeL.jpg', 0), None, fx=.5, fy=.5)
R = cv2.resize(cv2.imread('input/aloeR.jpg', 0), None, fx=.5, fy=.5)
d = cv2.StereoSGBM_create(0, 128, 5, P1=200, P2=800, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2).compute(L, R) / 16.0
timed('vr_depth', t0)
vis = cv2.applyColorMap(np.uint8(np.clip(d, 0, 128) * 255 / 128), cv2.COLORMAP_JET)
cv2.imwrite('output/vr_depth.jpg', np.hstack([cv2.cvtColor(L, cv2.COLOR_GRAY2BGR), vis]))
print(f'VR: valid disparity pixels {100 * (d > 0).mean():.1f}%')

# 6. augmented reality: detect an object and overlay virtual information
t0 = time.time()
obj, sc = cv2.imread('input/box.png', 0), cv2.imread('input/box_in_scene.png', 0)
sift = cv2.SIFT_create(); k1, d1 = sift.detectAndCompute(obj, None); k2, d2 = sift.detectAndCompute(sc, None)
good = [a for a, b in cv2.BFMatcher().knnMatch(d1, d2, k=2) if a.distance < 0.75 * b.distance]
src = np.float32([k1[a.queryIdx].pt for a in good]); dst = np.float32([k2[a.trainIdx].pt for a in good])
H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4)
h, w = obj.shape
label = np.zeros((h, w, 3), np.uint8); label[:] = (0, 140, 255)
cv2.putText(label, 'PRODUCT INFO', (15, h // 2), 0, 1.0, (255, 255, 255), 2)
scene = cv2.cvtColor(sc, cv2.COLOR_GRAY2BGR); size = sc.shape[::-1]
warp = cv2.warpPerspective(label, H, size); mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, size) > 0
scene[mask] = (0.4 * scene[mask] + 0.6 * warp[mask]).astype(np.uint8)
timed('ar', t0)
cv2.imwrite('output/ar_overlay.jpg', scene)
print(f'AR: {len(good)} good matches, {int(inl.sum())} RANSAC inliers')
print('time (ms):', {k: round(v) for k, v in times.items()})
