# Eigenvalues and eigenvectors of the steady matrix K on the 96 x 408 grid (same cells as problem.h).
# K = Tz (x) diag(D * end / h) + I (x) Kr, so the eigenvalues come from 408 small 96 x 96 problems
# instead of one 39168 x 39168 problem, and each eigenvector is (z shape) x (r shape).
# Writes figures/eigenvalues.png (histogram) and figures/modes.png (5 eigenvectors + sorted eigenvalues).
import os
import numpy as np
import matplotlib.pyplot as plt

NR, NZ = 96, 408
R, D = 0.0475, 3.561
h = R / NR
r = (np.arange(NR) + 0.5) * h
z = -NZ * h / 2 + (np.arange(NZ) + 0.5) * h
r_in, r_out = r - h / 2, r + h / 2
inner, outer = 2 * np.pi * r_in * h, 2 * np.pi * r_out * h     # side face areas
end = np.pi * (r_out**2 - r_in**2)                              # top/bottom face area

# z part: second difference with n = 0 at both ends
Tz = 2 * np.eye(NZ) - np.eye(NZ, k=1) - np.eye(NZ, k=-1)
Tz[0, 0] = Tz[-1, -1] = 3

# r part: fluxes through the side faces, n = 0 at r = R, no flux through the axis
Kr = np.zeros((NR, NR))
for i in range(NR):
    if i > 0:
        Kr[i, i - 1] = -D * inner[i] / h
        Kr[i, i] += D * inner[i] / h
    if i < NR - 1:
        Kr[i, i + 1] = -D * outer[i] / h
        Kr[i, i] += D * outer[i] / h
    else:
        Kr[i, i] += D * outer[i] / (h / 2)

mus, U = np.linalg.eigh(Tz)
values, shapes = [], []
for m, mu in enumerate(mus):
    lam, W = np.linalg.eigh(Kr + np.diag(mu * D * end / h))
    for j in range(NR):
        values.append(lam[j])
        shapes.append((m, W[:, j]))
order = np.argsort(values)
values = np.array(values)[order]
shapes = [shapes[k] for k in order]
print(f"{len(values)} eigenvalues from {values[0]:.3e} to {values[-1]:.3e}, condition number {values[-1] / values[0]:.3e}")

os.makedirs("figures", exist_ok=True)

# histogram of all eigenvalues
plt.figure(figsize=(6, 4))
plt.hist(values, bins=np.logspace(np.log10(values[0]), np.log10(values[-1]), 200), color="#3E4A9C")
plt.xscale("log")
plt.xlabel("eigenvalue")
plt.ylabel("count")
plt.text(0.03, 0.95, r"$D\,\Delta t / h^2 \to \infty$ (steady: $A = K$)", transform=plt.gca().transAxes,
         fontsize=12, va="top")
plt.tight_layout()
plt.savefig("figures/eigenvalues.png", dpi=200)


def lam_title(v):
    if v >= 0.1:
        return rf"$\lambda = {v:.3f}$"
    e = int(np.floor(np.log10(v)))
    return rf"$\lambda = {v / 10**e:.3f} \times 10^{{{e}}}$"


# 5 eigenvectors spread evenly (log scale) from the smallest to the largest eigenvalue
targets = np.logspace(np.log10(values[0]), np.log10(values[-1]), 5)
picks = [int(np.argmin(np.abs(np.log(values) - np.log(t)))) for t in targets]

Z, Rr = np.meshgrid(z, r, indexing="ij")
fig = plt.figure(figsize=(18, 10))
for n, p in enumerate(picks):
    m, w = shapes[p]
    mode = np.outer(U[:, m], w)
    slot = n + 1                      # slot 0 (top left) is the sorted eigenvalues
    ax = fig.add_axes([(slot % 3) * 0.333, 0.52 - (slot // 3) * 0.52, 0.333, 0.48], projection="3d")
    ax.set_facecolor("none")
    ax.plot_surface(Z * 100, Rr * 100, mode / np.abs(mode).max(), cmap="viridis", rstride=1, cstride=1, linewidth=0)
    ax.set_title(lam_title(values[p]), fontsize=16, y=0.98)
    ax.set_xticks([-10, -5, 0, 5, 10])
    ax.set_yticks([0, 2, 4])
    ax.set_zticks([-1, 0, 1])
    ax.set_zlim(-1, 1)
    ax.tick_params(labelsize=9, pad=1)
    ax.set_xlabel("z [cm]", labelpad=4)
    ax.set_ylabel("r [cm]", labelpad=2)
    ax.set_box_aspect((4, 1.5, 1.2), zoom=1.2)
    ax.view_init(elev=30, azim=-35)

ax = fig.add_axes([0.05, 0.6, 0.265, 0.36])
ax.semilogy(values, lw=1.5)
ax.plot(picks, values[picks], "o", color="C3")
for n, p in enumerate(picks):
    ax.annotate(f" {n + 1}", (p, values[p]), color="C3")
ax.set_xlabel("index (smallest to largest)")
ax.set_ylabel(r"$\lambda$")
ax.set_title("Sorted eigenvalues", fontsize=16)
ax.grid(True, which="both", alpha=0.3)
plt.savefig("figures/modes.png", dpi=150, bbox_inches="tight", pad_inches=0.1)
