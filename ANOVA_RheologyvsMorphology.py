import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import f_oneway
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from matplotlib.lines import Line2D

# Change Desired Path Directory
FILE_PATH = r"C:\Users\badil\OneDrive\Desktop\ME Project Scripts\Dataset1_all variants\Dataset1_Features_.xlsx"
OUTDIR = r"C:\Users\badil\OneDrive\Desktop\ME Project Scripts\Dataset1_all variants\Anova Analysis Rheology vs Morphology"
RHEO_FEATURE_MAP = {
    "G′": "SM Frequency at 1 rad/s",
    "G″": "LM Frequency at 1 rad/s",
    "tan δ": "TD Frequency at 1 rad/s",
}
MORPH_METRICS = ["Area", "Solidity", "Length of Major Axis", "Perimeter"]
TIMEPOINTS = [1, 2, 5]
ALPHA = 0.05
ONLY_SIGNIFICANT_TUKEY = False
NAME_COL_CANDIDATES = ["BaseName", "FileName", "Filename", "SampleName", "Name"]

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 18,
    "axes.labelsize": 18,
    "xtick.labelsize": 11,
    "ytick.labelsize": 18,
    "figure.titlesize": 18,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
BOX_FACE = "#bdbdbd"
BOX_ALPHA = 0.45
EDGE_COLOR = "black"
POINT_ALPHA = 0.80
GRID_ALPHA = 0.30
BASE_POINT_SIZE = 90
INNER_POINT_SIZE = 42
SPACER_COLORS = {
    "PEG": "#1f77b4",
    "ELP": "#ff7f0e",
    "Unfunctionalised": "#2ca02c",
    "Matrigel": "#d62728",
}
CHAIN_MARKERS = {"60": "o", "150": "^", "Matrigel": "D"}
FD_INNER_MARKERS = {2: "_", 10: "|", 30: "x"}

def get_morph_ylabel(morph_col):
    units = {
        "Area": "µm²",
        "Solidity": "dimensionless",
        "Length of Major Axis": "µm",
        "Perimeter": "µm",
    }

    for metric, unit in units.items():
        if metric in morph_col:
            return f"{morph_col} ({unit})"

    return morph_col


def get_rheo_xlabel(rheo_label):
    units = {
        "G′": "Pa",
        "G″": "Pa",
        "tan δ": "dimensionless",
    }

    unit = units.get(rheo_label, "")
    return f"{rheo_label} ({unit})" if unit else rheo_label

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def safe_name(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s))

def norm_str(x):
    return "" if pd.isna(x) else str(x).strip()

def find_name_col(df):
    for c in NAME_COL_CANDIDATES:
        if c in df.columns:
            return c
    return None

def format_p(p):
    if pd.isna(p):
        return "p = NA"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"

def fmt_num(x):
    if pd.isna(x):
        return "NA"
    x = float(x)
    if abs(x) >= 100:
        return f"{x:.0f}"
    if abs(x) >= 10:
        return f"{x:.1f}"
    if abs(x) >= 1:
        return f"{x:.2f}"
    return f"{x:.3f}"

def classify_from_name(name):
    s = norm_str(name).lower()
    if "matrigel" in s:
        return "Matrigel"
    if "peg" in s:
        return "PEG"
    if "elp" in s:
        return "ELP"
    return "Unfunctionalised"

def infer_chain_from_name(name):
    s = norm_str(name).lower()
    m = re.search(r"(\d+)\s*kda", s)

    if m and m.group(1) in {"60", "150"}:
        return m.group(1)
    if "60" in s:
        return "60"
    if "150" in s:
        return "150"
    return "Matrigel"

def get_group_labels(rheo_label):
    if rheo_label in ["G′", "G″"]:
        return ["Very Low", "Low", "Medium", "High", "Very High"]
    return ["Low", "Medium", "High"]

def get_cutoffs(series, rheo_label):
    s = pd.to_numeric(series, errors="coerce").dropna()

    if s.empty or s.nunique() < 2:
        return None

    if rheo_label in ["G′", "G″"]:
        min_val = float(s.min())
        max_val = float(s.max())

        if max_val <= 4:
            return np.linspace(min_val, max_val, 6)

        upper_bins = np.linspace(4, max_val, 5)
        return np.array([min_val, 4, upper_bins[1], upper_bins[2], upper_bins[3], upper_bins[4]])

    try:
        vals = s.quantile([0, 1/3, 2/3, 1]).astype(float).values
        vals[0] = float(s.min())
        vals[-1] = float(s.max())
        return vals
    except Exception:
        return None

def rheology_group(series, rheo_label):
    labels = get_group_labels(rheo_label)
    s = pd.to_numeric(series, errors="coerce")
    out = pd.Series(index=s.index, dtype="object")
    valid = s.dropna()

    if valid.empty or valid.nunique() < 2:
        return out

    cutoffs = get_cutoffs(valid, rheo_label)

    if cutoffs is None:
        return out

    try:
        groups = pd.cut(
            valid,
            bins=cutoffs,
            labels=labels,
            include_lowest=True,
            duplicates="drop"
        )
        out.loc[groups.index] = groups.astype(str)
    except Exception:
        pass

    return out

def make_range_labels(cutoffs, rheo_label):
    labels = get_group_labels(rheo_label)

    if cutoffs is None or len(cutoffs) != len(labels) + 1:
        return labels

    return [
        f"{labels[i]}\n({fmt_num(cutoffs[i])}–{fmt_num(cutoffs[i + 1])})"
        for i in range(len(labels))
    ]

def run_oneway_and_tukey(df, group_col, value_col):
    d = df[[group_col, value_col]].dropna().copy()

    if d.empty:
        return np.nan, pd.DataFrame()

    order = [
        g for g in ["Very Low", "Low", "Medium", "High", "Very High"]
        if g in d[group_col].dropna().unique()
    ]

    arrays = []

    for g in order:
        vals = pd.to_numeric(d.loc[d[group_col] == g, value_col], errors="coerce").dropna().values
        if len(vals) >= 2:
            arrays.append(vals)

    if len(arrays) < 2:
        p_anova = np.nan
    else:
        try:
            _, p_anova = f_oneway(*arrays)
        except Exception:
            p_anova = np.nan

    counts = d[group_col].value_counts()
    valid_groups = counts[counts >= 2].index.tolist()
    d2 = d[d[group_col].isin(valid_groups)].copy()

    if d2[group_col].nunique() < 2:
        return p_anova, pd.DataFrame()

    tukey = pairwise_tukeyhsd(
        endog=d2[value_col].astype(float),
        groups=d2[group_col].astype(str),
        alpha=ALPHA
    )

    tukey_df = pd.DataFrame(
        tukey._results_table.data[1:],
        columns=tukey._results_table.data[0]
    )

    return p_anova, tukey_df

def style_boxplot(bp):
    for patch in bp["boxes"]:
        patch.set_facecolor(BOX_FACE)
        patch.set_alpha(BOX_ALPHA)
        patch.set_edgecolor(EDGE_COLOR)
        patch.set_linewidth(1.1)

    for key in ["whiskers", "caps"]:
        for item in bp[key]:
            item.set_color(EDGE_COLOR)
            item.set_linewidth(1.0)

    for item in bp["medians"]:
        item.set_color(EDGE_COLOR)
        item.set_linewidth(1.3)

def add_text_box(ax, lines, y=0.98):
    ax.text(
        0.02,
        y,
        "\n".join(lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        bbox=dict(
            boxstyle="round,pad=0.28",
            facecolor="white",
            alpha=0.9,
            edgecolor="0.7"
        )
    )

def add_global_legend(fig):
    spacer_handles = [
        Line2D([0], [0], marker="o", linestyle="None",
               markerfacecolor=color, markeredgecolor="black",
               markersize=8, label=label)
        for label, color in SPACER_COLORS.items()
    ]

    chain_handles = [
        Line2D([0], [0], marker=CHAIN_MARKERS[k], linestyle="None",
               markerfacecolor="white", markeredgecolor="black",
               color="black", markersize=8,
               label=f"{k} kDa" if k != "Matrigel" else "Matrigel")
        for k in ["60", "150", "Matrigel"]
    ]

    fd_handles = [
        Line2D([0], [0], marker="_", linestyle="None", color="black", markersize=14, label="2x"),
        Line2D([0], [0], marker="|", linestyle="None", color="black", markersize=14, label="10x"),
        Line2D([0], [0], marker="x", linestyle="None", color="black", markersize=8, label="30x"),
    ]
    for handles, title, x, ncol in [
        (spacer_handles, "Spacer", 0.24, 4),
        (chain_handles, "Chain length", 0.63, 3),
        (fd_handles, "Functional density", 0.90, 3),
    ]:
        leg = fig.legend(
            handles=handles,
            title=title,
            loc="lower center",
            bbox_to_anchor=(x, 0.01),
            ncol=ncol,
            frameon=True
        )
        fig.add_artist(leg)

def draw_panel(ax, df, rheo_col, morph_col, rheo_label, rng, name_col):
    keep_cols = [rheo_col, morph_col]

    if name_col is not None and name_col in df.columns:
        keep_cols.append(name_col)

    if "Functional density" in df.columns:
        keep_cols.append("Functional density")

    d = df[keep_cols].copy()

    d[rheo_col] = pd.to_numeric(d[rheo_col], errors="coerce")
    d[morph_col] = pd.to_numeric(d[morph_col], errors="coerce")

    d["FD_num"] = (
        pd.to_numeric(d["Functional density"], errors="coerce")
        if "Functional density" in d.columns
        else np.nan
    )
    if name_col is not None and name_col in d.columns:
        d["SpacerClass"] = d[name_col].apply(classify_from_name)
        d["ChainClass"] = d[name_col].apply(infer_chain_from_name)
    else:
        d["SpacerClass"] = "Unfunctionalised"
        d["ChainClass"] = "Matrigel"
    labels = get_group_labels(rheo_label)
    cutoffs = get_cutoffs(d[rheo_col], rheo_label)

    d["RheoGroup"] = rheology_group(d[rheo_col], rheo_label)
    d = d.dropna(subset=["RheoGroup", morph_col]).copy()
    groups = {
        g: d.loc[d["RheoGroup"] == g, morph_col].dropna().values
        for g in labels
    }
    present = [g for g in labels if len(groups[g]) > 0]
    xtick_labels = make_range_labels(cutoffs, rheo_label)

    if present:
        bp = ax.boxplot(
            [groups[g] for g in present],
            positions=np.arange(1, len(present) + 1),
            patch_artist=True,
            widths=0.58
        )
        style_boxplot(bp)

        for i, g in enumerate(present, start=1):
            sub = d.loc[d["RheoGroup"] == g].dropna(subset=[morph_col]).copy()
            x = rng.normal(i, 0.045, size=len(sub))

            for xi, (_, row) in zip(x, sub.iterrows()):
                spacer = row.get("SpacerClass", "Unfunctionalised")
                chain = row.get("ChainClass", "Matrigel")
                fd = row.get("FD_num", np.nan)

                ax.scatter(
                    xi,
                    row[morph_col],
                    s=BASE_POINT_SIZE,
                    marker=CHAIN_MARKERS.get(chain, "D"),
                    c=SPACER_COLORS.get(spacer, "gray"),
                    alpha=POINT_ALPHA,
                    edgecolors="black",
                    linewidths=0.45,
                    zorder=3
                )
                try:
                    fd_int = int(fd)
                except Exception:
                    fd_int = None

                if fd_int in FD_INNER_MARKERS:
                    ax.scatter(
                        xi,
                        row[morph_col],
                        s=INNER_POINT_SIZE,
                        marker=FD_INNER_MARKERS[fd_int],
                        c="black",
                        linewidths=1.2,
                        zorder=4
                    )

        ax.set_xticks(np.arange(1, len(present) + 1))
        ax.set_xticklabels(xtick_labels[:len(present)], rotation=20, ha="right")
    else:
        ax.set_xticks(np.arange(1, len(labels) + 1))
        ax.set_xticklabels(xtick_labels, rotation=20, ha="right")
    p_anova, tukey_df = run_oneway_and_tukey(d, "RheoGroup", morph_col)
    add_text_box(ax, [f"ANOVA: {format_p(p_anova)}"])
    ax.grid(axis="y", linestyle=":", alpha=GRID_ALPHA)
    ax.set_ylabel(get_morph_ylabel(morph_col))

    summary = {
        "RheologyLabel": rheo_label,
        "RheologyFeature": rheo_col,
        "MorphologyTarget": morph_col,
        "ANOVA_p": p_anova,
        "N_total": len(d),
    }
    if cutoffs is not None:
        for i, val in enumerate(cutoffs):
            summary[f"Cutoff_{i}"] = val
    for g in labels:
        summary[f"N_{g}"] = len(groups[g])
    return summary, tukey_df

def make_3x3_figure(df, morph_metric, out_png, out_dir, name_col):
    rng = np.random.default_rng(42)
    rows = [f"Day {day} {morph_metric}" for day in TIMEPOINTS]
    cols = list(RHEO_FEATURE_MAP.items())
    missing_rheo = [col for _, col in cols if col not in df.columns]
    missing_morph = [col for col in rows if col not in df.columns]
    if missing_rheo:
        raise ValueError(f"Missing rheology columns: {missing_rheo}")

    if missing_morph:
        raise ValueError(f"Missing morphology columns: {missing_morph}")

    fig, axes = plt.subplots(3, 3, figsize=(18, 15.5), sharex=False, sharey=False)
    summary_rows = []

    for i, morph_col in enumerate(rows):
        for j, (rheo_label, rheo_col) in enumerate(cols):
            ax = axes[i, j]

            summary, tukey_df = draw_panel(
                ax=ax,
                df=df,
                rheo_col=rheo_col,
                morph_col=morph_col,
                rheo_label=rheo_label,
                rng=rng,
                name_col=name_col
            )

            summary_rows.append(summary)

            if i == 0:
                ax.set_title(rheo_label)

            ax.set_xlabel(get_rheo_xlabel(rheo_label) if i == len(rows) - 1 else "")

            if tukey_df is not None and not tukey_df.empty:
                tukey_df.to_csv(
                    os.path.join(
                        out_dir,
                        f"{safe_name(morph_col)}__vs__{safe_name(rheo_label)}__tukey.csv"
                    ),
                    index=False
                )

    fig.suptitle(f"{morph_metric}", y=0.995)
    add_global_legend(fig)
    plt.tight_layout(rect=[0, 0.08, 1, 0.985])
    plt.savefig(out_png, dpi=600, bbox_inches="tight")
    plt.close()
    return summary_rows

def main():
    ensure_dir(OUTDIR)

    df = pd.read_excel(FILE_PATH)
    name_col = find_name_col(df)
    summary_rows = []

    for morph_metric in MORPH_METRICS:
        out_dir = os.path.join(OUTDIR, safe_name(morph_metric))
        ensure_dir(out_dir)

        out_png = os.path.join(out_dir, f"{safe_name(morph_metric)}__3x3_rheology.png")

        try:
            summary_rows.extend(make_3x3_figure(df, morph_metric, out_png, out_dir, name_col))
        except Exception:
            pass

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(
            os.path.join(OUTDIR, "MASTER_3x3_rheology_morphology_summary.csv"),
            index=False
        )

if __name__ == "__main__":
    main()