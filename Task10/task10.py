import os, cv2, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.makedirs('output', exist_ok=True); os.makedirs('input', exist_ok=True)
rng = np.random.default_rng(0); N = 256
# synthetic machine part (height in pixels): raised boss, two dents, a groove
y, x = np.mgrid[0:N, 0:N].astype(float)
gauss = lambda cx, cy, s: np.exp(-((x-cx)**2 + (y-cy)**2) / (2*s*s))
Z = 40*gauss(128, 128, 38) - 12*gauss(65, 70, 12) - 9*gauss(190, 185, 9) - 4*np.exp(-((y-205)**2)/18)
def normals(z):
    zy, zx = np.gradient(z); n = np.dstack([-zx, -zy, np.ones_like(z)])
    return n / np.linalg.norm(n, axis=2, keepdims=True)
Ngt = normals(Z)
lights = np.array([[0.5, 0, 1], [-0.5, 0, 1], [0, 0.5, 1], [0, -0.5, 1]], float); lights /= np.linalg.norm(lights, axis=1)[:, None]
imgs = []
for i, l in enumerate(lights):
    I = np.clip(0.8*np.clip(Ngt @ l, 0, None) + rng.normal(0, 0.005, Z.shape), 0, 1)
    imgs.append(I); cv2.imwrite(f'input/light{i+1}.png', np.uint8(I*255))
def integrate(n):      # Frankot-Chellappa: integrate normals into height
    p = -n[..., 0] / np.clip(n[..., 2], 0.1, None); q = -n[..., 1] / np.clip(n[..., 2], 0.1, None)
    u, v = np.meshgrid(2*np.pi*np.fft.fftfreq(2*N), 2*np.pi*np.fft.fftfreq(2*N))
    P = np.fft.fft2(np.block([[p, -p[:, ::-1]], [p[::-1], -p[::-1, ::-1]]]))
    Qf = np.fft.fft2(np.block([[q, q[:, ::-1]], [-q[::-1], -q[::-1, ::-1]]]))
    d = u*u + v*v; d[0, 0] = 1
    F = (-1j*u*P - 1j*v*Qf) / d; F[0, 0] = 0
    return np.real(np.fft.ifft2(F))[:N, :N]
# photometric stereo: I = L (rho n)
G = np.linalg.lstsq(lights, np.stack([i.ravel() for i in imgs]), rcond=None)[0]
rho = np.linalg.norm(G, axis=0); Nps = (G / (rho + 1e-9)).T.reshape(N, N, 3); Zps = integrate(Nps)
# shape from shading using ONE image (light 1): fit a height map that reproduces the shading.
# Priors: the surface is smooth and the border of the plate is flat (height 0).
from scipy.optimize import minimize
l = lights[0]; M = 128
E = cv2.resize(imgs[0] / 0.8, (M, M), interpolation=cv2.INTER_AREA)
def cost(v, lam):
    z = v.reshape(M, M)
    p = np.zeros_like(z); q = np.zeros_like(z)
    p[:, :-1] = z[:, 1:] - z[:, :-1]; q[:-1] = z[1:] - z[:-1]
    nrm = np.sqrt(p*p + q*q + 1); dot = -l[0]*p - l[1]*q + l[2]
    r = dot / nrm - E
    gp = r * (-l[0] / nrm - dot * p / nrm**3); gq = r * (-l[1] / nrm - dot * q / nrm**3)
    gp += lam * p; gq += lam * q                                   # smoothness
    g = np.zeros_like(z)
    g[:, 1:] += gp[:, :-1]; g[:, :-1] -= gp[:, :-1]; g[1:] += gq[:-1]; g[:-1] -= gq[:-1]
    border = np.ones_like(z); border[2:-2, 2:-2] = 0
    g += 0.01 * border * z
    f = 0.5*np.sum(r*r) + 0.5*lam*np.sum(p*p + q*q) + 0.005*np.sum(border*z*z)
    return f, g.ravel()
v = np.zeros(M*M)
for lam in [0.03, 0.01, 0.003, 0.001]:
    v = minimize(cost, v, args=(lam,), jac=True, method='L-BFGS-B', options={'maxiter': 800}).x
Zs = cv2.resize(v.reshape(M, M), (N, N), interpolation=cv2.INTER_CUBIC) * (N / M)
Ns = normals(Zs)
for name, n, z in [('Shape-from-shading (1 image)', Ns, Zs), ('Photometric stereo (4 images)', Nps, Zps)]:
    ang = np.degrees(np.arccos(np.clip(np.sum(n*Ngt, 2), -1, 1)))
    a, b = z - z.mean(), Z - Z.mean()
    print(f'{name}: mean normal error {ang.mean():.2f} deg, height RMSE {np.sqrt(np.mean((a-b)**2)):.2f} px, correlation {np.corrcoef(a.ravel(), b.ravel())[0,1]:.3f}')
cv2.imwrite('output/inputs.png', np.uint8(np.hstack(imgs)*255))
fig, ax = plt.subplots(2, 3, figsize=(11, 7))
for a, (im, t) in zip(ax.ravel(), [((Ngt+1)/2, 'true normals'), ((Ns+1)/2, 'SfS normals'), ((Nps+1)/2, 'PS normals'), (Z, 'true height'), (Zs, 'SfS height'), (Zps, 'PS height')]):
    h = a.imshow(np.clip(im, 0, 1) if im.ndim == 3 else im, cmap='viridis'); a.set_title(t); a.axis('off')
    if im.ndim == 2: fig.colorbar(h, ax=a, shrink=.7)
plt.tight_layout(); plt.savefig('output/maps.png', dpi=130)
fig = plt.figure(figsize=(12, 4))
for i, (z, t) in enumerate([(Z, 'ground truth'), (Zs, 'SfS'), (Zps, 'photometric stereo')]):
    a = fig.add_subplot(1, 3, i+1, projection='3d'); a.plot_surface(x[::4, ::4], y[::4, ::4], (z - z.mean())[::4, ::4], cmap='viridis'); a.set_title(t); a.view_init(45, -60)
plt.tight_layout(); plt.savefig('output/surfaces.png', dpi=130)
