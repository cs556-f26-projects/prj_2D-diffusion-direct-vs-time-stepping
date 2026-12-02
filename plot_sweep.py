# Time-marching to steady state vs the steady solve, for every method (96 x 408 grid).
# Reads results/sweep_<method>_96x408.csv, writes figures/sweep_96x408.png
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R, D = 0.0475, 3.561
h = R / 96
d_ember = D * 147.5e-9 / h**2        # EMBER's coupling step (2 RF cycles at 13.56 MHz)

methods = [("Gauss–Seidel", "gs", "#1B2A5E", "o"), ("CG", "cg", "#3A78C9", "s"),
           ("AMG", "amg", "#13968A", "^"), ("Cholesky", "cholesky", "#4FC3E6", "D")]
xlabel = r"Diffusion number $D\,\Delta t / h^2$"

fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
for name, key, color, marker in methods:
    data = np.genfromtxt(f"results/sweep_{key}_96x408.csv", delimiter=",", names=True)
    steady = data[np.isinf(data["d"])][0]
    data = np.sort(data[np.isfinite(data["d"])], order="d")
    d = data["d"]

    axes[1].loglog(d, data["seconds"], marker=marker, ls="-", color=color, ms=6)
    axes[1].axhline(steady["seconds"], color=color, ls="--", lw=1.2)
    if key == "cholesky":
        continue
    axes[0].loglog(d, data["iterations"], marker=marker, ls="-", color=color, ms=6)
    axes[0].axhline(steady["iterations"], color=color, ls="--", lw=1.2)
    axes[2].loglog(d, data["iterations"] / data["steps"], marker=marker, ls="-", color=color, ms=6)

axes[2].loglog(d, data["steps"], "o:", color="gray", ms=5)

for ax in axes:
    ax.axvline(d_ember, color="gray", ls="-", lw=0.8, alpha=0.6)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.grid(True, which="both", alpha=0.3)
axes[0].set_ylabel("Total iterations", fontsize=12)
axes[0].set_title("Iterations to reach steady state", fontsize=13)
axes[1].set_ylabel("Time [s]", fontsize=12)
axes[1].set_title("Time to reach steady state", fontsize=13)
axes[2].set_ylabel("Count", fontsize=12)
axes[2].set_title("Iterations per step (solid) and time steps (dotted)", fontsize=13)

handles = [Line2D([], [], color=c, marker=m, ls="-", ms=7, label=n) for n, _, c, m in methods]
handles += [Line2D([], [], color="black", ls="--", lw=1.2, label="steady solve"),
            Line2D([], [], color="gray", marker="o", ls=":", ms=5, label="time steps (same for all methods)"),
            Line2D([], [], color="gray", ls="-", lw=0.8, alpha=0.6, label=f"Production plasma code (d ≈ {d_ember:.1f})")]
fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=11, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.12, 1, 1))

os.makedirs("figures", exist_ok=True)
plt.savefig("figures/sweep_96x408.png", dpi=150, bbox_inches="tight")
