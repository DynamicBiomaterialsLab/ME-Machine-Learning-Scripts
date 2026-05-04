import os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance
FILE = r"C:\Users\badil\OneDrive\Desktop\ME Project Scripts\Dataset1_all variants\Dataset1_Features_.xlsx"
df = pd.read_excel(FILE)
OUT = os.path.join(os.path.dirname(FILE), "Formulation to Rheology Outputs")
os.makedirs(OUT, exist_ok=True)
GROUP, RNG = "VariantFolder", 42
import warnings
warnings.filterwarnings(
    "ignore",
    message=".*sklearn.utils.parallel.delayed.*",
    category=UserWarning
)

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
    ("Buffer", "noBuffer", "Buffer"),
    ("Scaffold", "Matrigel", "Matrigel"),
    ("Scaffold", "Chitosan", "Chitosan"),
]:
    if col in df.columns:
        X_all[name] = (~df[col].astype(str).str.lower().eq(str(val).lower())).astype(int) if name == "Buffer" else df[col].astype(str).str.lower().eq(str(val).lower()).astype(int)

if "Functional density" in df.columns:
    for v in [1, 2, 10, 30]:
        X_all[f"Functional density {v}x"] = (pd.to_numeric(df["Functional density"], errors="coerce") == v).astype(int)

if "Chain Length" in df.columns:
    for v in [60, 150]:
        X_all[f"Chain length {v} kDa"] = (pd.to_numeric(df["Chain Length"], errors="coerce") == v).astype(int)

if "Weight %" in df.columns:
    for v in [1, 2]:
        X_all[f"Weight {v}%"] = np.isclose(pd.to_numeric(df["Weight %"], errors="coerce"), v).astype(int)

X_all = X_all.loc[:, X_all.nunique(dropna=True) > 1]
targets = [
    "SM Frequency AUC", "SM Frequency Max", "SM Frequency Min", "SM Frequency mean",
    "SM Frequency at 1 rad/s", "SM Frequency at 10 rad/s",
    "LM Frequency AUC", "LM Frequency Max", "LM Frequency Min", "LM Frequency mean",
    "LM Frequency at 1 rad/s", "LM Frequency at 10 rad/s",
    "TD Frequency AUC", "TD Frequency Max", "TD Frequency Min", "TD Frequency mean",
    "TD Frequency at 1 rad/s", "TD Frequency at 10 rad/s",
    "SM Amplitude AUC", "SM Amplitude Max", "SM Amplitude Min", "SM Amplitude mean",
    "LM Amplitude AUC", "LM Amplitude Max", "LM Amplitude Min", "LM Amplitude mean",
    "TD Amplitude AUC", "TD Amplitude Max", "TD Amplitude Min", "TD Amplitude mean",
]
targets = [t for t in targets if t in df.columns]
shap_targets = [
    "SM Amplitude mean",
    "LM Amplitude mean",
    "TD Frequency at 1 rad/s",
    "TD Frequency at 10 rad/s",
    "SM Frequency at 1 rad/s",
    "LM Frequency at 1 rad/s",
]
shap_targets = [t for t in shap_targets if t in df.columns]
target_titles = {
    "SM Amplitude mean": "G′ amplitude mean (Pa)",
    "LM Amplitude mean": "G″ amplitude mean (Pa)",
    "TD Frequency at 1 rad/s": "tan δ at 1 rad/s",
    "TD Frequency at 10 rad/s": "tan δ at 10 rad/s",
    "SM Frequency at 1 rad/s": "G′ at 1 rad/s (Pa)",
    "LM Frequency at 1 rad/s": "G″ at 1 rad/s (Pa)",
}

def make_model():
    return RandomForestRegressor(
        n_estimators=500,
        random_state=RNG,
        min_samples_leaf=2,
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

for t in targets:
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
    annot_kws={"size": 8},
    cbar_kws={"label": "Spearman ρ"},
)
plt.title("Spearman Correlation: Formulation vs Rheology", fontweight="bold")
plt.xticks(rotation=90, ha="center")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "spearman_correlation.png"), dpi=300, bbox_inches="tight")
plt.close()

def perm_imp(target):
    X, y, g = clean_xy(target)

    if len(X) < 10 or g.nunique() < 2 or X.shape[1] < 2:
        return pd.Series(dtype=float)

    imps = []
    for tr, te in GroupKFold(n_splits=min(5, g.nunique())).split(X, y, g):
        model = make_model()
        model.fit(X.iloc[tr], y.iloc[tr])
        pi = permutation_importance(
            model,
            X.iloc[te],
            y.iloc[te],
            scoring="neg_mean_absolute_error",
            n_repeats=30,
            random_state=RNG,
            n_jobs=-1,
        )
        imps.append(-pi.importances_mean)

    s = pd.Series(np.mean(imps, axis=0), index=X.columns).clip(lower=0)
    return (s / s.sum()).sort_values(ascending=False) if s.sum() > 0 else s.sort_values(ascending=False)

def get_grouped_perm_df(target_dict, top_n=5):
    M = {}
    for label, target in target_dict.items():
        if target in df.columns:
            imp = perm_imp(target)
            if not imp.empty:
                M[label] = imp
    if not M:
        return None

    P = pd.DataFrame(M).fillna(0)
    return P.loc[P.mean(axis=1).sort_values(ascending=False).head(top_n).index]

def plot_perm_2x2():
    groups = [
        ("G′ frequency sweep features", {
            "AUC": "SM Frequency AUC",
            "Max": "SM Frequency Max",
            "Mean": "SM Frequency mean",
            "1 rad/s": "SM Frequency at 1 rad/s",
            "10 rad/s": "SM Frequency at 10 rad/s",
        }),
        ("G″ frequency sweep features", {
            "AUC": "LM Frequency AUC",
            "Max": "LM Frequency Max",
            "Mean": "LM Frequency mean",
            "1 rad/s": "LM Frequency at 1 rad/s",
            "10 rad/s": "LM Frequency at 10 rad/s",
        }),
        ("tan δ frequency sweep features", {
            "AUC": "TD Frequency AUC",
            "Max": "TD Frequency Max",
            "Mean": "TD Frequency mean",
            "1 rad/s": "TD Frequency at 1 rad/s",
            "10 rad/s": "TD Frequency at 10 rad/s",
        }),
        ("Amplitude sweep features", {
            "G′ AUC": "SM Amplitude AUC",
            "G′ Max": "SM Amplitude Max",
            "G′ Mean": "SM Amplitude mean",
            "G″ AUC": "LM Amplitude AUC",
            "G″ Max": "LM Amplitude Max",
            "G″ Mean": "LM Amplitude mean",
            "tan δ AUC": "TD Amplitude AUC",
            "tan δ Max": "TD Amplitude Max",
            "tan δ Mean": "TD Amplitude mean",
        }),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(20, 13))
    axes = axes.ravel()

    for ax, (title, target_dict) in zip(axes, groups):
        P = get_grouped_perm_df(target_dict, top_n=5)
        if P is None:
            ax.axis("off")
            ax.set_title(title + "\nNo valid data", fontweight="bold")
            continue
        P.plot(kind="bar", ax=ax, edgecolor="black", linewidth=0.9, width=0.82)
        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_ylabel("Relative permutation importance")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=45)
        ax.set_xticklabels(ax.get_xticklabels(), ha="right")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=True, loc="best")
    fig.suptitle("Permutation Importance: Formulation Drivers of Rheological Properties", fontsize=22, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(OUT, "RF_Permutation_Rheology.png"), dpi=600, bbox_inches="tight")
    plt.close()

plot_perm_2x2()

def shap_pack(target):
    X, y, _ = clean_xy(target)

    if len(X) < 10 or X.shape[1] < 2:
        return None
    model = make_model()
    model.fit(X, y)
    sv = shap.TreeExplainer(model).shap_values(X)
    sv = pd.DataFrame(sv, columns=X.columns, index=X.index)
    top_features = sv.abs().mean().sort_values(ascending=False).head(5).index

    return X[top_features], sv[top_features]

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
            s=24,
            alpha=0.90,
            edgecolors="none",
        )

    ax.axvline(0, color="black", linewidth=1.1, alpha=0.85)
    ax.set_xlim(-lim, lim)
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels(feats)
    ax.set_title(title, fontweight="bold", pad=8)
    ax.set_xlabel("SHAP value")
    ax.grid(axis="x", alpha=0.25)

def plot_shap_3x2():
    fig, axes = plt.subplots(2, 3, figsize=(21, 11))
    axes = axes.ravel()
    for i, target in enumerate(shap_targets[:6]):
        ax = axes[i]
        pack = shap_pack(target)
        if pack is None:
            ax.axis("off")
            ax.set_title(target_titles.get(target, target), fontweight="bold")
            continue
        X, SV = pack
        beeswarm(ax, X, SV, target_titles.get(target, target))

    for ax in axes[len(shap_targets):]:
        ax.axis("off")
    cax = fig.add_axes([0.93, 0.22, 0.015, 0.56])
    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Feature value")
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    fig.suptitle("SHAP Summary: Formulation Drivers of Key Rheological Features", fontsize=22, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 0.91, 0.96])
    plt.savefig(os.path.join(OUT, "RF_SHAP_Key_Rheology.png"), dpi=600, bbox_inches="tight")
    plt.close()
plot_shap_3x2()