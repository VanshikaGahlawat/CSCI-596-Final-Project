"""Plot results/strouhal_sweep.csv against Roshko (1954).  Usage: python3 tools/plot_sweep.py"""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rows = list(csv.DictReader(open("results/strouhal_sweep.csv")))
fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
re = np.linspace(50, 200, 200)
ax.plot(re[re <= 150], 0.212 - 4.5 / re[re <= 150], "k-", lw=1.5, label="Roshko (1954), experiment")
ax.plot(re[re >= 150], 0.212 - 4.5 / re[re >= 150], "k--", lw=1, label="Roshko fit, extrapolated")
for scheme, color, marker, label in [("maccormack", "#1f77b4", "o", "MacCormack (this work)"),
                                     ("semi-lagrangian", "#d62728", "s", "semi-Lagrangian (original scheme)")]:
    rr = [r for r in rows if r["scheme"] == scheme]
    ax.plot([float(r["Re"]) for r in rr], [float(r["St_measured"]) for r in rr], marker, color=color, ms=6, label=label)
r0 = rows[0]
ax.set_title(f"Vortex shedding behind a circular cylinder ({r0['grid_W']}x{r0['grid_H']} grid, D = {r0['D_cells']} cells)", fontsize=9)
ax.set_xlabel("Reynolds number Re = UD/\u03bd")
ax.set_ylabel("Strouhal number St = fD/U")
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="lower right")
ax.set_ylim(0.12, 0.2)
fig.tight_layout()
fig.savefig("results/strouhal_vs_re.png")
print("wrote results/strouhal_vs_re.png")
