import os, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from scipy.stats import f_oneway
from matplotlib.lines import Line2D

# Change Desired Path Directory
FILE_PATH = r"C:\Users\badil\OneDrive\Desktop\ME Project Scripts\Dataset1_all variants\Dataset1_Features_.xlsx"
OUTDIR = r"C:\Users\badil\OneDrive\Desktop\ME Project Scripts\Dataset1_all variants\Anova Analysis Formulation vs Morphology"
METRICS = ["Area", "Solidity", "Length of Major Axis", "Perimeter"]
TIMEPOINTS = [1, 2, 5]
VALID_DENSITIES = [2, 10, 30]
NAME_COL_CANDIDATES = ["BaseName", "FileName", "Filename", "SampleName", "Name"]
ONLY_SIGNIFICANT_COMPARISONS = False
ALPHA = 0.05

plt.rcParams.update({
    "font.size": 20,
    "axes.titlesize": 18,
    "axes.labelsize": 18,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 11,
    "figure.titlesize": 18,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

BOX_FACE, BOX_ALPHA, EDGE_COLOR = "#bdbdbd", 0.45, "black"
POINT_ALPHA, GRID_ALPHA = 0.85, 0.35
BASE_POINT_SIZE, INNER_POINT_SIZE = 90, 42

SPACER_COLORS = {
    "PEG": "#1f77b4",
    "ELP": "#ff7f0e",
    "Unfunctionalised": "#2ca02c",
    "Matrigel": "#d62728",
}
CHAIN_MARKERS = {"60": "o", "150": "^", "Matrigel": "D"}
FD_INNER_MARKERS = {2: "_", 10: "|", 30: "x"}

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
    raise ValueError(f"No sample-name column found. Tried: {NAME_COL_CANDIDATES}")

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

def get_target_col(metric, day):
    return f"Day {day} {metric}"

def format_p(p):
    if pd.isna(p):
        return "p = NA"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"

def get_ylabel(metric, day):
    units = {
        "Area": "µm²",
        "Solidity": "dimensionless",
        "Length of Major Axis": "µm",
        "Perimeter": "µm",
    }

    unit = units.get(metric, "")
    return f"Day {day} {metric} ({unit})" if unit else f"Day {day} {metric}"

def prepare_main_subset(df, target_col, name_col):
    d = df.copy()
    d[target_col] = pd.to_numeric(d[target_col], errors="coerce")
    d["FD_num"] = pd.to_numeric(d["Functional density"], errors="coerce")
    d["NameClass"] = d[name_col].apply(classify_from_name)

    d = d[
        d["NameClass"].isin(["PEG", "ELP"])
        & d["FD_num"].isin(VALID_DENSITIES)
        & d[target_col].notna()
    ].copy()

    if not d.empty:
        d["Spacer_cat"] = d["NameClass"]
        d["Density_cat"] = d["FD_num"].astype(int).astype(str) + "x"

    return d

def fit_two_way_anova(d, target_col):
    model = smf.ols(f'Q("{target_col}") ~ C(Spacer_cat) * C(Density_cat)', data=d).fit()
    return anova_lm(model, typ=2)


def run_oneway_from_groups(data_dict, order):
    arrays = [
        np.asarray(data_dict.get(label, []), dtype=float)
        for label in order
    ]
    arrays = [a[np.isfinite(a)] for a in arrays if np.isfinite(a).sum() >= 2]

    if len(arrays) < 2:
        return np.nan

    try:
        return f_oneway(*arrays)[1]
    except Exception:
        return np.nan

def run_tukey_from_groups(data_dict, order):
    rows = [
        (label, v)
        for label in order
        for v in np.asarray(data_dict.get(label, []), dtype=float)
        if np.isfinite(v)
    ]

    if not rows:
        return pd.DataFrame()

    d = pd.DataFrame(rows, columns=["group", "value"])
    valid_groups = d["group"].value_counts()
    valid_groups = valid_groups[valid_groups >= 2].index
    d = d[d["group"].isin(valid_groups)]

    if d["group"].nunique() < 2:
        return pd.DataFrame()

    tukey = pairwise_tukeyhsd(d["value"], d["group"], alpha=ALPHA)
    return pd.DataFrame(tukey._results_table.data[1:], columns=tukey._results_table.data[0])

def add_tukey_legend_box(ax, one_way_p, tukey_df):
    lines = [f"One-way ANOVA: {format_p(one_way_p)}"]

    if tukey_df is None or tukey_df.empty:
        lines.append("No pairwise comparisons available")
    else:
        shown = False

        for _, row in tukey_df.iterrows():
            p_adj = float(row["p-adj"])
            reject = bool(row["reject"])

            if ONLY_SIGNIFICANT_COMPARISONS and not reject:
                continue

            lines.append(f"{row['group1']} vs {row['group2']}: {format_p(p_adj)}")
            shown = True

        if not shown:
            lines.append("No significant pairwise differences")

    ax.text(
        0.02, 0.98, "\n".join(lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9, edgecolor="0.7")
    )

def style_boxplot(bp):
    for patch in bp["boxes"]:
        patch.set_facecolor(BOX_FACE)
        patch.set_alpha(BOX_ALPHA)
        patch.set_edgecolor(EDGE_COLOR)
        patch.set_linewidth(1.2)

    for key in ["whiskers", "caps"]:
        for item in bp[key]:
            item.set_color(EDGE_COLOR)
            item.set_linewidth(1.1)

    for item in bp["medians"]:
        item.set_color(EDGE_COLOR)
        item.set_linewidth(1.4)


def add_visual_legends(fig):
    spacer_handles = [
        Line2D([0], [0], marker="o", linestyle="None",
               markerfacecolor=color, markeredgecolor="black",
               markersize=8, label=lab)
        for lab, color in SPACER_COLORS.items()
    ]

    chain_handles = [
        Line2D([0], [0], marker=CHAIN_MARKERS[k], linestyle="None",
               markerfacecolor="white", markeredgecolor="black",
               markersize=8, label=f"{k} kDa" if k != "Matrigel" else "Matrigel")
        for k in ["60", "150", "Matrigel"]
    ]

    fd_handles = [
        Line2D([0], [0], marker="_", linestyle="None", color="black", markersize=14, label="2x"),
        Line2D([0], [0], marker="|", linestyle="None", color="black", markersize=14, label="10x"),
        Line2D([0], [0], marker="x", linestyle="None", color="black", markersize=8, label="30x"),
    ]

    legends = [
        (spacer_handles, "Spacer", 0.28, 4),
        (chain_handles, "Chain length", 0.55, 3),
        (fd_handles, "Functional density", 0.78, 3),
    ]

    for handles, title, x, ncol in legends:
        leg = fig.legend(
            handles=handles,
            title=title,
            loc="upper center",
            bbox_to_anchor=(x, 0.025),
            ncol=ncol,
            frameon=True
        )
        fig.add_artist(leg)


def draw_panel(ax, data_df, group_col, order, target_col, panel_title, xlabel, ylabel, rng):
    groups_dict = {
        g: pd.to_numeric(data_df.loc[data_df[group_col] == g, target_col], errors="coerce").dropna().values
        for g in order
    }
    present = [g for g in order if len(groups_dict[g]) > 0]
    if present:
        bp = ax.boxplot([groups_dict[g] for g in present], labels=present, patch_artist=True, widths=0.6)
        style_boxplot(bp)

        for i, g in enumerate(present, start=1):
            sub = data_df.loc[data_df[group_col] == g].copy()
            sub[target_col] = pd.to_numeric(sub[target_col], errors="coerce")
            sub = sub[sub[target_col].notna()]

            x = rng.normal(i, 0.05, size=len(sub))

            for xi, (_, row) in zip(x, sub.iterrows()):
                spacer = row.get("NameClass", "Unfunctionalised")
                chain = row.get("Chain_cat", "Matrigel")
                fd = row.get("FD_num", np.nan)

                ax.scatter(
                    xi,
                    row[target_col],
                    s=BASE_POINT_SIZE,
                    marker=CHAIN_MARKERS.get(chain, "D"),
                    c=SPACER_COLORS.get(spacer, "gray"),
                    alpha=POINT_ALPHA,
                    edgecolors="black",
                    linewidths=0.45,
                    zorder=3,
                )

                try:
                    fd_int = int(fd)
                except Exception:
                    fd_int = None

                if fd_int in FD_INNER_MARKERS:
                    ax.scatter(
                        xi,
                        row[target_col],
                        s=INNER_POINT_SIZE,
                        marker=FD_INNER_MARKERS[fd_int],
                        c="black",
                        linewidths=1.2,
                        zorder=4,
                    )
    else:
        ax.text(0.5, 0.5, f"No {panel_title} data", ha="center", va="center", transform=ax.transAxes)

    one_way_p = run_oneway_from_groups(groups_dict, order)
    tukey_df = run_tukey_from_groups(groups_dict, order)
    add_tukey_legend_box(ax, one_way_p, tukey_df)

    ax.grid(axis="y", linestyle=":", alpha=GRID_ALPHA)
    ax.set_ylabel(ylabel)
    ax.set_title(panel_title)
    ax.set_xlabel(xlabel or "")
    return tukey_df

def prep_plot_df(df, target_col, name_col):
    d = df.copy()
    d[target_col] = pd.to_numeric(d[target_col], errors="coerce")
    d["FD_num"] = pd.to_numeric(d["Functional density"], errors="coerce")
    d["NameClass"] = d[name_col].apply(classify_from_name)
    d["Chain_cat"] = d[name_col].apply(infer_chain_from_name)
    return d

def make_3x3_metric_figure(df, metric, name_col, save_path, outdir_metric):
    rng = np.random.default_rng(42)

    fig, axes = plt.subplots(3, 3, figsize=(17, 15), sharex=False, sharey=False)
    summary_rows = []

    panels = [
        (
            "PEG",
            "Density_cat",
            ["2x", "10x", "30x"],
            lambda d: d[(d["NameClass"] == "PEG") & d["FD_num"].isin(VALID_DENSITIES)]
        ),
        (
            "ELP",
            "Density_cat",
            ["2x", "10x", "30x"],
            lambda d: d[(d["NameClass"] == "ELP") & d["FD_num"].isin(VALID_DENSITIES)]
        ),
        (
            "Controls",
            "NameClass",
            ["Unfunctionalised", "Matrigel"],
            lambda d: d[d["NameClass"].isin(["Unfunctionalised", "Matrigel"])]
        ),
    ]

    for i, day in enumerate(TIMEPOINTS):
        target_col = get_target_col(metric, day)
        if target_col not in df.columns:
            print(f"Missing column: {target_col}")
            continue
        d_main = prepare_main_subset(df, target_col, name_col)
        if not d_main.empty:
            try:
                anova_tbl = fit_two_way_anova(d_main, target_col)

                def get_p(row):
                    return anova_tbl.loc[row, "PR(>F)"] if row in anova_tbl.index else np.nan

                summary_rows.append({
                    "Target": target_col,
                    "N_main_subset": len(d_main),
                    "Spacer_p": get_p("C(Spacer_cat)"),
                    "Density_p": get_p("C(Density_cat)"),
                    "Interaction_p": get_p("C(Spacer_cat):C(Density_cat)"),
                })

            except Exception as e:
                print(f"Two-way ANOVA failed for {target_col}: {e}")
        dd = prep_plot_df(df, target_col, name_col)
        for j, (panel_name, group_col, order, filter_func) in enumerate(panels):
            sub = filter_func(dd)
            sub = sub[sub[target_col].notna()].copy()

            if group_col == "Density_cat" and not sub.empty:
                sub["Density_cat"] = sub["FD_num"].astype(int).astype(str) + "x"
            tukey_df = draw_panel(
                ax=axes[i, j],
                data_df=sub,
                group_col=group_col,
                order=order,
                target_col=target_col,
                panel_title=panel_name if i == 0 else "",
                xlabel="Functional density" if i == 2 and group_col == "Density_cat" else ("Group" if i == 2 else None),
                ylabel=get_ylabel(metric, day),
                rng=rng,
            )
            if not tukey_df.empty:
                tukey_df.to_csv(
                    os.path.join(outdir_metric, f"{safe_name(target_col)}__{panel_name}_tukey.csv"),
                    index=False
                )
    fig.suptitle(metric, y=0.995)
    add_visual_legends(fig)
    plt.tight_layout(rect=[0, 0.08, 1, 0.985])
    plt.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.close()
    return summary_rows

def main():
    ensure_dir(OUTDIR)
    df = pd.read_excel(FILE_PATH)
    name_col = find_name_col(df)
    summary_rows = []

    for metric in METRICS:
        print(f"Processing: {metric}")
        outdir_metric = os.path.join(OUTDIR, safe_name(metric))
        ensure_dir(outdir_metric)
        save_path = os.path.join(outdir_metric, f"{safe_name(metric)}.png")
        try:
            summary_rows.extend(
                make_3x3_metric_figure(
                    df=df,
                    metric=metric,
                    name_col=name_col,
                    save_path=save_path,
                    outdir_metric=outdir_metric,
                )
            )
            print(f"Saved: {save_path}")
        except Exception:
            import traceback
            print(f"\nFAILED while processing: {metric}")
            traceback.print_exc()
    if summary_rows:
        summary_path = os.path.join(OUTDIR, "summary.csv")
        pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

if __name__ == "__main__":
    main()