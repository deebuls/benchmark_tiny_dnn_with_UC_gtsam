import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv('summary_by_method.csv')
loc = df[(df['task'] == 'localization') & (df['association'] == 'gated_nn')].copy()
loc['params_m'] = loc['params'] / 1e6

# Filter specifically to learned family + resnet50 mse_fixed reference
points = [
    ("ResNet-50 mse_fixed (Mode A)", "resnet50", "mse_fixed", "A", "tab:gray", "s", (-15, 10)),
    ("ResNet-18 mse_fixed (Mode A)", "resnet18", "mse_fixed", "A", "tab:blue", "o", (-18, 10)),
    ("ResNet-18 student_t (Mode B)", "resnet18", "student_t_fixed", "B", "tab:purple", "^", (8, 7)),
    ("ResNet-18 cauchy (Mode B)", "resnet18", "cauchy", "B", "tab:green", "D", (8, -14)),
    ("ResNet-9 mse_fixed (Mode A)", "resnet9", "mse_fixed", "A", "tab:orange", "o", (8, 6)),
    ("ResNet-9 cauchy (Mode B)", "resnet9", "cauchy", "B", "tab:red", "D", (8, -12)),
]

resolved = []
for label, bb, meth, md, color, marker, offset in points:
    sub = loc[(loc['backbone'] == bb) & (loc['method'] == meth) & (loc['mode'] == md)]
    if len(sub) > 1 and 'learned' in sub['family'].values:
        sub = sub[sub['family'] == 'learned']
    assert len(sub) == 1, f"Expected 1 row for {label}, got {len(sub)}"
    row = sub.iloc[0]
    resolved.append((label, float(row['params_m']), float(row['ate_mean']), color, marker, offset))

fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=160)

ref_ate = resolved[0][2]
ax.axhline(ref_ate, color="tab:gray", linestyle="--", linewidth=1.2, alpha=0.8, label=f"ResNet-50 mse_fixed ATE ({ref_ate:.4f} m)")
ax.axhspan(0.0195, ref_ate, color="tab:green", alpha=0.06)
ax.text(25.8, ref_ate - 0.00035, "Better accuracy (lower ATE) ↓", ha="right", va="top", fontsize=8.5, color="darkgreen", fontweight="bold")

for label, p_m, ate, color, marker, offset in resolved:
    ax.scatter(p_m, ate, s=95, color=color, marker=marker, edgecolors="black", linewidth=0.7, zorder=4, label=label)
    short_name = label.split(" (")[0]
    ax.annotate(
        f"{short_name}\n({p_m:.1f}M params | {ate:.4f} m)",
        xy=(p_m, ate),
        xytext=offset,
        textcoords="offset points",
        fontsize=8,
        fontweight="bold" if "cauchy" in label or "ResNet-50" in label else "normal",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=color, alpha=0.92, lw=0.85),
        zorder=5,
    )

r9_cauchy = [r for r in resolved if "ResNet-9 cauchy" in r[0]][0]
ax.annotate(
    "",
    xy=(r9_cauchy[1], r9_cauchy[2]),
    xytext=(resolved[0][1], resolved[0][2]),
    arrowprops=dict(arrowstyle="->", color="crimson", lw=1.6, ls=":", shrinkA=6, shrinkB=6),
    zorder=3,
)
pct_smaller = (1 - r9_cauchy[1] / resolved[0][1]) * 100
pct_better = (1 - r9_cauchy[2] / resolved[0][2]) * 100
ax.text(14.2, 0.0274, f"{pct_smaller:.0f}% smaller & {pct_better:.0f}% lower ATE\n(ResNet-9 cauchy Mode B)", color="crimson", fontsize=8, ha="center", fontweight="bold")

ax.set_title("Localization ATE vs. Model Size: Smaller Models Achieve Lower Error", fontsize=11, fontweight="bold", pad=12)
ax.set_xlabel("Model Size — Parameters in Millions (Smaller is Left ←)", fontsize=9.5, fontweight="bold")
ax.set_ylabel("Localization Mean ATE in Meters (Lower Error = Better ↓)", fontsize=9.5, fontweight="bold")
ax.set_xlim(1.5, 26.5)
ax.set_ylim(0.0195, 0.0338)
ax.grid(True, linestyle=":", alpha=0.5)

plt.tight_layout()
plt.savefig("localization_size_vs_ate.png", dpi=160)
print("Saved localization_size_vs_ate.png successfully.")

