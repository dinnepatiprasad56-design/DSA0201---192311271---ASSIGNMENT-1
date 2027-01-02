import os, cv2, numpy as np
os.makedirs('output', exist_ok=True); rng = np.random.default_rng(0)
tex = cv2.cvtColor(cv2.resize(cv2.imread('input/texture.jpg'), (500, 400)), cv2.COLOR_BGR2GRAY).astype(np.float32)
tex += rng.normal(0, 18, tex.shape).astype(np.float32)          # fine detail
depths = [30, 45, 60, 75, 90]                                    # cm, known for each strip
Z = np.zeros(tex.shape, np.float32)
for i, d in enumerate(depths): Z[:, i*100:(i+1)*100] = d
focus = [30, 37.5, 45, 52.5, 60, 67.5, 75, 82.5, 90]
def capture(fd):      # thin lens: blur grows with |1/focus - 1/depth|
    out = np.zeros_like(tex)
    for d in depths:
        s = 250 * abs(1/fd - 1/d)
        b = cv2.GaussianBlur(tex, (0, 0), s) if s > 0.05 else tex
        out[Z == d] = b[Z == d]
    return np.clip(out + rng.normal(0, 1, tex.shape), 0, 255).astype(np.uint8)
stack = [capture(f) for f in focus]
def lap_energy(im):
    return cv2.boxFilter(cv2.Laplacian(im.astype(np.float32), cv2.CV_32F)**2, -1, (21, 21))
def grad_energy(im):
    g = im.astype(np.float32)
    return cv2.boxFilter(cv2.Sobel(g, cv2.CV_32F, 1, 0)**2 + cv2.Sobel(g, cv2.CV_32F, 0, 1)**2, -1, (21, 21))
for f, im in zip(focus, stack): cv2.imwrite(f'input/focus_{int(f*10):04d}.png', im)
print('variance of Laplacian per strip (rows = focus distance, columns = object distance):')
print('focus ' + ' '.join(f'{d:>8d}' for d in depths))
for f, im in zip(focus, stack):
    v = [cv2.Laplacian(im[:, i*100+10:(i+1)*100-10], cv2.CV_64F).var() for i in range(5)]
    print(f'{f:5.1f} ' + ' '.join(f'{a:8.0f}' for a in v))
def estimate(meas):
    S = np.stack([meas(im) for im in stack]); k = np.clip(S.argmax(0), 1, len(focus)-2)
    a, b, c = [np.log(np.take_along_axis(S, (k+o)[None], 0)[0] + 1e-6) for o in (-1, 0, 1)]
    off = np.clip(0.5*(a - c) / (a - 2*b + c - 1e-9), -1, 1)     # sub-step interpolation
    idx = np.where(S.argmax(0) == k, k + off, S.argmax(0))
    return np.interp(idx, np.arange(len(focus)), focus).astype(np.float32)
for name, m in [('variance of Laplacian', lap_energy), ('gradient energy', grad_energy)]:
    D = estimate(m)
    per = [np.median(D[20:-20, i*100+20:(i+1)*100-20]) for i in range(5)]
    mae = np.mean([np.abs(D[20:-20, i*100+20:(i+1)*100-20] - d).mean() for i, d in enumerate(depths)])
    print(f'{name}: estimated strip depths {np.round(per, 1).tolist()} cm, true {depths}, mean pixel error {mae:.2f} cm')
    col = cv2.applyColorMap(np.uint8(255*(90 - D)/60), cv2.COLORMAP_TURBO)
    cv2.imwrite(f'output/depth_{name.split()[0]}.png', np.hstack([cv2.cvtColor(stack[0], cv2.COLOR_GRAY2BGR), col]))
cv2.imwrite('output/stack.png', np.hstack([stack[0], stack[4], stack[8]]))

# two-image depth-from-defocus: ratio of sharpness, looked up in a calibration table
cal = np.arange(30, 90.1, 2.5); ref = np.fliplr(tex)
def ratio(a, b):
    m1, m2 = lap_energy(a), lap_energy(b); return (m1 - m2) / (m1 + m2 + 1e-6)
def shot(img, fd, d):
    s = 250 * abs(1/fd - 1/d)
    b = cv2.GaussianBlur(img, (0, 0), s) if s > 0.05 else img
    return np.clip(b + rng.normal(0, 1, img.shape), 0, 255).astype(np.uint8)
f1, f2 = 37.5, 75
table = np.array([np.median(ratio(shot(ref, f1, d), shot(ref, f2, d))) for d in cal])
r = ratio(capture(f1), capture(f2))
D = cal[np.abs(r[..., None] - table).argmin(-1)].astype(np.float32)
per = [float(np.median(D[20:-20, i*100+20:(i+1)*100-20])) for i in range(5)]
mae = np.mean([np.abs(D[20:-20, i*100+20:(i+1)*100-20] - d).mean() for i, d in enumerate(depths)])
print(f'two-image DFD (focus {f1} and {f2} cm): strip depths {per} cm, mean pixel error {mae:.2f} cm')
cv2.imwrite('output/depth_dfd.png', cv2.applyColorMap(np.uint8(255*(90 - D)/60), cv2.COLORMAP_TURBO))
