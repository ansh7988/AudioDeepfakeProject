"""Figure for the codec shortcut diagnostic (reads results/codec_shortcut_diagnostic/)."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(r"E:\AudioDeepfakeProject\results\codec_shortcut_diagnostic")
CONDS = ["original", "mp3_24k_48kbps", "opus_48k_18kbps", "aac_44k_128kbps"]
LABELS = ["Original", "MP3 24 kHz\n48 kbps", "Opus 48 kHz\n18 kbps", "AAC 44.1 kHz\n128 kbps"]

df = pd.read_csv(OUT / "per_recording_scores.csv")
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for label, color, name in [(0, "#2b6cb0", "REAL"), (1, "#c53030", "FAKE")]:
    g = df[df.label == label].pivot(index="file", columns="condition", values="p_mean")[CONDS]
    for _, row in g.iterrows():
        ax.plot(range(len(CONDS)), row.values, color=color, alpha=0.35, lw=1, marker="o", ms=3)
    ax.plot([], [], color=color, marker="o", label=f"{name} (n={len(g)})")
ax.axhline(0.26, ls="--", color="grey", lw=1, label="Decision threshold (0.26)")
ax.set_xticks(range(len(CONDS)), LABELS, fontsize=8)
ax.set_ylabel("Recording-level P(fake), mean aggregation")
ax.set_ylim(0, 1)
ax.set_title("E4 + GAN scores after re-encoding the external test set")
ax.legend(fontsize=8, loc="center right")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"codec_diagnostic.{ext}", dpi=300, bbox_inches="tight")
print("saved", OUT / "codec_diagnostic.png")
