# Condition number of A = K + V/dt against the diffusion number d = D dt / h^2 (96 x 408 grid, D and h fixed).
# Same cells as problem.h. V/dt only changes the r part, so the eigenvalues of A still come from
# 408 small 96 x 96 problems: A = Tz (x) diag(D * end / h) + I (x) (Kr + diag(V) / dt).
# Writes figures/condition_number.png (kappa on the left axis, the range lambda_min..lambda_max shaded on the right).
import os
import numpy as np
import matplotlib.pyplot as plt

NR, NZ = 96, 408
R, D = 0.0475, 3.561
h = R / NR
r = (np.arange(NR) + 0.5) * h
r_in, r_out = r - h / 2, r + h / 2
inner, outer = 2 * np.pi * r_in * h, 2 * np.pi * r_out * h
end = np.pi * (r_out**2 - r_in**2)
V = end * h

Tz = 2 * np.eye(NZ) - np.eye(NZ, k=1) - np.eye(NZ, k=-1)
Tz[0, 0] = Tz[-1, -1] = 3
mus = np.linalg.eigvalsh(Tz)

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


def extremes(d):
    dt = d * h**2 / D
    lo, hi = np.inf, 0.0
    for mu in mus:
        lam = np.linalg.eigvalsh(Kr + np.diag(mu * D * end / h + V / dt))
        lo, hi = min(lo, lam[0]), max(hi, lam[-1])
    return lo, hi


d = np.logspace(-3, 8, 45)
lam_min, lam_max = np.array([extremes(x) for x in d]).T
kappa = lam_max / lam_min
lo, hi = extremes(np.inf)
kappa_K = hi / lo
sweep_d = np.array([0.1, 1, 10, 1e2, 1e3, 1e4, 1e5])          # the d values in the time-step sweep
sweep_kappa = np.array([b / a for a, b in (extremes(x) for x in sweep_d)])
print(f"kappa(K) = {kappa_K:.4e}, kappa at d = {d[0]:g}: {kappa[0]:.1f}")

fig, ax = plt.subplots(figsize=(8, 5))
ax.set_ylim(kappa.min() / 1.5, kappa_K * 1.5)
ax.loglog(d, kappa, "-", color="#1B1A2E", lw=2.2)
ax.axhline(kappa_K, color="#3E4A9C", ls="--", lw=1.4)          # the steady matrix K
ax.plot(sweep_d, sweep_kappa, "o", color="#D62728", ms=7, zorder=3)
ax.set_xlabel(r"diffusion number $D\,\Delta t / h^2$")
ax.set_ylabel(r"condition number $\kappa$")
ax.set_title(rf"Condition number vs diffusion number ({NR} $\times$ {NZ} grid, $D$ and $h$ fixed)")
ax.grid(True, which="both", alpha=0.3)
plt.tight_layout()

right = ax.twinx()
right.set_yscale("log")
right.fill_between(d, lam_min, lam_max, color="#AECBEB", alpha=0.45, lw=0)
right.plot(d, lam_max, color="#6FA8DC", lw=1.4)
right.plot(d, lam_min, color="#6FA8DC", lw=1.4)
right.text(d[-3], lam_max[-3] * 1.6, r"$\lambda_{max}$", color="#6FA8DC", fontsize=13, va="bottom", ha="right")
right.text(d[-3], lam_min[-3] * 1.6, r"$\lambda_{min}$", color="#6FA8DC", fontsize=13, va="bottom", ha="right")
right.set_ylabel(r"$\lambda$", color="#6FA8DC", fontsize=14, rotation=0, labelpad=12)
right.tick_params(axis="y", colors="#6FA8DC")
ax.set_zorder(right.get_zorder() + 1)
ax.patch.set_visible(False)
plt.tight_layout()

os.makedirs("figures", exist_ok=True)
plt.savefig("figures/condition_number.png", dpi=200)
