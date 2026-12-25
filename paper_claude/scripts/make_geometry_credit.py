"""Generate the three-panel geometry and credit figure from locked numerical records."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "geometry_credit" / "evidence.json").read_bytes())
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 14, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 1.3, "svg.fonttype": "none", "svg.hashsalt": "ridge-geometry",
                     "legend.frameon": False, "xtick.major.width": 1.2, "ytick.major.width": 1.2})
panels = [
    ("projection_geometry", ["Original", "W", "T"],
     ["native_quad_learned_s3000_" + s for s in ("original", "W", "T")],
     (0, 1.04), [0, .25, .50, .75, 1]),
    ("credit_paths", ["00", "10", "01", "11"], [s + "_R32" for s in ("00", "10", "01", "11")],
     (.12, .54), [.15, .25, .35, .45]),
    ("geometry_confirmation", ["Native", "Centered", "PC-8", "PC-32"],
     ["native_quad_learned_s3000_selected", "centered_quad_learned_s3000_selected",
      "pcalm_prox_R8_selected", "pcalm_prox_R32_selected"], (.165, .215), [.17, .18, .19, .20, .21]),
]
fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.45))
fig.subplots_adjust(left=.072, right=.989, top=.81, bottom=.145, wspace=.31)
for i, (ax, (stage, labels, methods, limits, ticks)) in enumerate(zip(axes, panels)):
    for seed, shift, color, symbol in [(101301, -.085, "#0F4D92", "o"), (101302, .085, "#B64342", "D")]:
        group = data[stage]["results"][f"{seed}/128"]["means"]
        ax.scatter([j+shift for j in range(len(labels))], [group[k] for k in methods],
                   color=color, marker=symbol, s=94, linewidths=.8, edgecolors="white",
                   label=f"Seed {seed}", zorder=3)
    ax.set_title(f"({chr(97+i)})", loc="left", fontsize=15, pad=7)
    ax.set_xticks(range(len(labels)), labels, fontsize=13)
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_ylim(*limits)
    ax.set_xlim(-.53, len(labels)-.47)
    ax.grid(axis="y", color="#DEE3E9", linewidth=.8)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Query NMSE")
fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.03))
(ROOT / "figures").mkdir(exist_ok=True)
for ext, metadata in [("pdf", {"CreationDate": None}), ("svg", {"Date": None}), ("png", {})]:
    fig.savefig(ROOT / "figures" / ("fig_geometry_credit." + ext), dpi=300, metadata=metadata)
plt.close(fig)
