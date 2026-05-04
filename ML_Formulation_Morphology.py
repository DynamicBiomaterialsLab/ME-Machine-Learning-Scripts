import os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance

# Change Desired Path Directory
FILE = r"C:\Users\badil\OneDrive\Desktop\ME Project Scripts\Dataset1_all variants\Dataset1_Features_.xlsx"
df = pd.read_excel(FILE)
OUT = os.path.join(os.path.dirname(FILE), "Formulation to Morphology Outputs")
os.makedirs(OUT, exist_ok=True)

GROUP, RNG = "VariantFolder", 42
plot_metrics = ["Area", "Perimeter", "Length of Major Axis"]
spearman_metrics = ["Area", "Eccentricity", "Solidity", "Length of Major Axis", "Length of Minor Axis", "Perimeter"]
metric_colours = {
    "Area": "#1f77b4",
    "Perimeter": "#ff7f0e",
    "Length of Major Axis": "#2ca02c",
}

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 20,
    "axes.titlesize": 18,
    "axes.labelsize": 18,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 18,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

X_all = pd.DataFrame(index=df.index)

for col, val, name in [
    ("Protein", "sdrG", "sdrG"),
    ("Ligand", "FgB", "FgB"),
    ("Spacer", "ELP", "ELP"),
    ("Spacer", "PEG", "PEG"),
    ("Spacer", "Unfunctionalised", "Unfunctionalised"),
    ("pH additive 1", "SHC", "SHC"),
    ("pH additive 2", "BGP", "BGP"),
    ("Scaffold", "Matrigel", "Matrigel"),
    ("Scaffold", "Chitosan", "Chitosan"),
]:
    if col in df.columns:
        X_all[name] = df[col].astype(str).str.lower().eq(str(val).lower()).astype(int)

if "Functional density" in df.columns:
    for v in [1, 2, 10, 30]:
        X_all[f"Functional density {v}x"] = (pd.to_numeric(df["Functional density"], errors="coerce") == v).astype(int)

if "Chain Length" in df.columns:
    for v in [60, 150]:
        X_all[f"Chain Length {v}kDa"] = (pd.to_numeric(df["Chain Length"], errors="coerce") == v).astype(int)

if "Weight %" in df.columns:
    for v in [2, 1]:
        X_all[f"weight {v}%"] = np.isclose(pd.to_numeric(df["Weight %"], errors="coerce"), v).astype(int)

X_all = X_all.loc[:, X_all.nunique(dropna=True) > 1]

for m in spearman_metrics:
    for a, b in [(2, 1), (5, 2), (5, 1)]:
        c1, c2 = f"Day {a} {m}", f"Day {b} {m}"
        if c1 in df.columns and c2 in df.columns:
            df[f"Delta Day{a}-Day{b} {m}"] = pd.to_numeric(df[c1], errors="coerce") - pd.to_numeric(df[c2], errors="coerce")

static_cols = {"Day 1": "Day 1 {m}", "Day 2": "Day 2 {m}", "Day 5": "Day 5 {m}"}
growth_cols = {
    "Early Growth\n(Day 2-Day 1)": "Delta Day2-Day1 {m}",
    "Mid Growth\n(Day 5-Day 2)": "Delta Day5-Day2 {m}",
    "Late Growth\n(Day 5-Day 1)": "Delta Day5-Day1 {m}",
}

spearman_targets = [
    template.format(m=m)
    for m in spearman_metrics
    for template in list(static_cols.values()) + list(growth_cols.values())
    if template.format(m=m) in df.columns and pd.to_numeric(df[template.format(m=m)], errors="coerce").notna().sum() > 0
]

def make_model():
    return ExtraTreesRegressor(
        n_estimators=1000,
        random_state=RNG,
        min_samples_leaf=2,
        max_features="sqrt",
        bootstrap=False,
        n_jobs=-1,
    )

def clean_xy(target):
    y = pd.to_numeric(df[target], errors="coerce")
    valid = y.notna() & df[GROUP].notna()
    X = X_all.loc[valid].copy()
    y = y.loc[valid].copy()
    g = df.loc[valid, GROUP].astype(str).copy()
    return X.loc[:, X.nunique(dropna=True) > 1], y, g

corr = pd.DataFrame(index=X_all.columns)

for t in spearman_targets:
    y = pd.to_numeric(df[t], errors="coerce")
    mask = y.notna()
    X = X_all.loc[mask].loc[:, lambda z: z.nunique(dropna=True) > 1]
    corr.loc[X.columns, t] = X.apply(lambda c: c.corr(y.loc[mask], method="spearman"))
corr.to_csv(os.path.join(OUT, "spearman_correlation.csv"))

plt.figure(figsize=(24, 12))
sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    linewidths=0.2,
    annot_kws={"size": 9},
    cbar_kws={"label": "Spearman ρ"},
)
plt.title("Spearman Correlation: Formulation vs Morphology", fontweight="bold")
plt.xticks(rotation=90, ha="center")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "spearman_correlation.png"), dpi=300, bbox_inches="tight")
plt.close()

def perm_imp(target):
    X, y, g = clean_xy(target)
    if len(X) < 10 or g.nunique() < 2:
        return pd.Series(dtype=float)
    imps = []
    for tr, te in GroupKFold(n_splits=min(5, g.nunique())).split(X, y, g):
        model = make_model()
        model.fit(X.iloc[tr], y.iloc[tr])
        pi = permutation_importance(
            model,
            X.iloc[te],
            y.iloc[te],
            scoring="r2",
            n_repeats=30,
            random_state=RNG,
            n_jobs=-1,
        )
        imps.append(pi.importances_mean)

    s = pd.Series(np.mean(imps, axis=0), index=X.columns).clip(lower=0)
    return (s / s.sum()).sort_values(ascending=False) if s.sum() > 0 else s.sort_values(ascending=False)

def combined_perm_for_panel(cols_dict, label, top_n_each=5):
    metric_imps, selected_features = {}, []
    for metric in plot_metrics:
        target = cols_dict[label].format(m=metric)
        if target in df.columns:
            imp = perm_imp(target)
            if not imp.empty:
                metric_imps[metric] = imp
                selected_features.extend(imp.head(top_n_each).index.tolist())
    if not metric_imps:
        return None

    selected_features = list(dict.fromkeys(selected_features))
    P = pd.DataFrame(metric_imps).fillna(0).loc[selected_features]
    return P.loc[P.max(axis=1).sort_values(ascending=True).index]

def plot_perm_3x2_combined():
    fig, axes = plt.subplots(2, 3, figsize=(24, 13))

    for r, (row_title, cols_dict) in enumerate([("Static morphology", static_cols), ("Organoid growth", growth_cols)]):
        for c, label in enumerate(cols_dict):
            ax = axes[r, c]
            P = combined_perm_for_panel(cols_dict, label, top_n_each=5)

            if P is None or P.empty:
                ax.axis("off")
                continue

            y = np.arange(len(P.index))
            bar_h = 0.23

            for i, metric in enumerate(plot_metrics):
                if metric in P.columns:
                    ax.barh(
                        y + (i - 1) * bar_h,
                        P[metric].values,
                        height=bar_h,
                        label=metric,
                        color=metric_colours[metric],
                        edgecolor="black",
                        linewidth=0.7,
                        alpha=0.95,
                    )

            ax.set_yticks(y)
            ax.set_yticklabels(P.index)
            ax.set_xlabel("Relative permutation importance")
            ax.set_title(f"{row_title}\n{label}", fontweight="bold")
            ax.grid(axis="x", alpha=0.25)

            if c == 0:
                ax.set_ylabel("Formulation feature")

            if r == 0 and c == 2:
                ax.legend(frameon=True, title="Morphology output", loc="lower right")

    fig.suptitle("Permutation Importance: Formulation Drivers of Organoid Morphology and Growth", fontsize=22, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(OUT, "ExtraTrees_Permutation_FormMorphPlots.png"), dpi=600, bbox_inches="tight")
    plt.close()

plot_perm_3x2_combined()

def shap_pack(target):
    X, y, _ = clean_xy(target)
    if len(X) < 10 or X.shape[1] < 2:
        return None
    model = make_model()
    model.fit(X, y)
    sv = shap.TreeExplainer(model).shap_values(X)
    sv = pd.DataFrame(sv, columns=X.columns, index=X.index)
    top = sv.abs().mean().sort_values(ascending=False).head(5).index
    return X[top], sv[top]

def beeswarm(ax, X, SV, title):
    rng = np.random.default_rng(RNG)
    feats = SV.abs().mean().sort_values().index.tolist()
    vals = np.abs(SV.to_numpy().ravel())
    lim = np.nanpercentile(vals, 98)
    lim = lim if np.isfinite(lim) and lim > 0 else 1
    for yi, feat in enumerate(feats):
        x = SV[feat].to_numpy()
        v = X[feat].to_numpy(dtype=float)
        colour = (v - np.nanmin(v)) / (np.nanmax(v) - np.nanmin(v)) if np.nanmax(v) > np.nanmin(v) else np.zeros_like(v)
        ax.scatter(
            x,
            yi + rng.normal(0, 0.07, len(x)),
            c=colour,
            cmap="coolwarm",
            vmin=0,
            vmax=1,
            s=18,
            alpha=0.9,
            edgecolors="none",
        )
    ax.axvline(0, color="black", linewidth=1.1, alpha=0.8)
    ax.set_xlim(-lim, lim)
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels(feats)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("SHAP value")
    ax.grid(axis="x", alpha=0.25)

def plot_shap_grid(cols, filename, title):
    packs = {}

    for metric in plot_metrics:
        for label, template in cols.items():
            target = template.format(m=metric)
            if target in df.columns:
                pack = shap_pack(target)
                if pack is not None:
                    packs[(metric, label)] = pack

    if not packs:
        return

    fig, axes = plt.subplots(3, 3, figsize=(25, 15))

    for r, metric in enumerate(plot_metrics):
        for c, label in enumerate(cols):
            ax = axes[r, c]

            if (metric, label) not in packs:
                ax.axis("off")
                continue

            X, SV = packs[(metric, label)]
            beeswarm(ax, X, SV, f"{metric}\n{label}")

            if c == 0:
                ax.set_ylabel("Formulation feature")

    cax = fig.add_axes([0.93, 0.22, 0.015, 0.56])
    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Feature value")
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    fig.suptitle(title, fontsize=22, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 0.91, 0.96])
    plt.savefig(os.path.join(OUT, filename), dpi=300, bbox_inches="tight")
    plt.close()

plot_shap_grid(static_cols, "ET_SHAP_static.png", "SHAP Summary: Formulation Drivers of Static Organoid Morphology")
plot_shap_grid(growth_cols, "ET_SHAP_growth.png", "SHAP Summary: Formulation Drivers of Organoid Growth")