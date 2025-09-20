import numpy as np
import matplotlib.pyplot as plt
from phonopy import PhonopyYaml
import glob, os

def plot_dispersion(ax, base_path, strain_values, cmap):
    for s in strain_values:
        path = os.path.join(base_path, f"strain_{s}", "phonopy.yaml")
        ph = PhonopyYaml()
        ph.read(path)
        bands = ph.phonon_band.get_band()  # list of q-paths
        distances = ph.phonon_band.get_distance()
        freqs = ph.phonon_band.get_frequencies()
        color = cmap((s - min(strain_values)) / (max(strain_values) - min(strain_values)))
        for b, d in zip(freqs, distances):
            ax.plot(d, b, color=color, lw=1)

fig, axes = plt.subplots(2, 1, figsize=(6, 8), sharex=True)

strain_vals = list(range(0, -11, -1))  # 0, -1, ..., -10 %

cmap = plt.cm.coolwarm

# Panel (a) – AFM
plot_dispersion(axes[0], "FeRh/AFM", strain_vals, cmap)
axes[0].set_ylabel("Frequency (THz)")
axes[0].set_title("(a) AFM")

# Panel (e) – FM
plot_dispersion(axes[1], "FeRh/FM", strain_vals, cmap)
axes[1].set_ylabel("Frequency (THz)")
axes[1].set_title("(e) FM")
axes[1].set_xlabel("Wave vector")

# Optional: add custom ticks to mimic Z–Γ–X–M–Γ–A–R–Γ
axes[1].set_xticks([0,1,2,3,4,5,6,7])
axes[1].set_xticklabels(["Z","Γ","X","M","Γ","A","R","Γ"])

fig.tight_layout()
plt.show()