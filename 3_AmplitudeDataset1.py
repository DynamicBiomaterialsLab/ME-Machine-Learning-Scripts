from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt

BASE = Path(r"C:\Users\badil\OneDrive\Desktop\ME Project Scripts\Dataset1_all variants")
OUT  = BASE / "Amplitude Datasets"; OUT.mkdir(exist_ok=True)
PLOT = OUT / "Plots"; PLOT.mkdir(exist_ok=True)

N_BINS, N_FINE, DEG, FIG = 25, 300, 3, (16, 5)

def read_xlsx(p):
    xls = pd.ExcelFile(p); sh = "raw_11cols" if "raw_11cols" in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(xls, sh)
    ren = {}
    for c in df.columns:
        cl = str(c).strip().lower()
        if "shear" in cl and "stress" in cl: ren[c] = "Shear Stress"
        elif ("storage" in cl and "modulus" in cl) or "g′" in cl or "g'" in cl: ren[c] = "Storage Modulus"
        elif ("loss" in cl and "modulus" in cl) or "g″" in cl or 'g"' in cl: ren[c] = "Loss Modulus"
    return df.rename(columns=ren)

def logbin(df, x="Shear Stress", ys=("Storage Modulus","Loss Modulus"), n=N_BINS):
    d = df[[x,*ys]].apply(pd.to_numeric, errors="coerce").dropna()
    d = d[(d[x] > 0) & (d[ys[0]] > 0) & (d[ys[1]] > 0)]
    if d.empty: return None
    bins = np.logspace(np.log10(d[x].min()), np.log10(d[x].max()), n)
    d["bin"] = pd.cut(d[x], bins=bins)
    out = d.groupby("bin", observed=True).agg({x:"mean", ys[0]:"mean", ys[1]:"mean"}).dropna().reset_index(drop=True)
    return out if len(out) >= 6 else None

def fit_loglog(x, y):
    x,y = np.asarray(x,float), np.asarray(y,float)
    ok = np.isfinite(x)&np.isfinite(y)&(x>0)&(y>0); x,y = x[ok], y[ok]
    lx,ly = np.log10(x), np.log10(y); deg = min(DEG, max(1, x.size-2))
    c = np.polyfit(lx, ly, deg)
    xf = np.logspace(lx.min(), lx.max(), N_FINE)
    yf = 10**np.polyval(c, np.log10(xf))
    return xf, np.where(np.isfinite(yf)&(yf>0), yf, np.nan)

def proc_folder(folder):
    raw = folder/"rawdata"
    files = sorted([p for p in raw.glob("*_rawdata.xlsx") if not p.name.startswith("~$")])
    if not files: return
    out = OUT/folder.name; out.mkdir(exist_ok=True)

    fig,(a,b,c)=plt.subplots(1,3,figsize=FIG,sharex=False)
    for ax in (a,b,c): ax.set_xscale("log"); ax.grid(True, which="both", ls=":")
    a.set_yscale("log"); b.set_yscale("log")
    a.set_title("SM (G′) vs Stress"); b.set_title("LM (G″) vs Stress"); c.set_title("TD (tan δ) vs Stress")
    a.set_xlabel("Shear Stress [Pa]"); b.set_xlabel("Shear Stress [Pa]"); c.set_xlabel("Shear Stress [Pa]")
    a.set_ylabel("G′ [Pa]"); b.set_ylabel("G″ [Pa]"); c.set_ylabel("tan δ [-]")
    fig.suptitle(folder.name, y=1.02)

    anyp = False
    for i,f in enumerate(files):
        col = f"C{i%10}"; lab = f.stem.replace("_rawdata","")
        avg = logbin(read_xlsx(f))
        if avg is None: continue
        s  = avg["Shear Stress"].to_numpy(float)
        sm = avg["Storage Modulus"].to_numpy(float)
        lm = avg["Loss Modulus"].to_numpy(float)
        td = lm/sm
        sf, smf = fit_loglog(s, sm)
        sf, lmf = fit_loglog(s, lm)
        sf, tdf = fit_loglog(s, td)
        pd.DataFrame({"Shear Stress [Pa]": sf, "SM_fit_Gp": smf}).to_csv(out/f"{f.stem}_SM_stress_fit.csv", index=False)
        pd.DataFrame({"Shear Stress [Pa]": sf, "LM_fit_Gpp": lmf}).to_csv(out/f"{f.stem}_LM_stress_fit.csv", index=False)
        pd.DataFrame({"Shear Stress [Pa]": sf, "TD_fit_tan_delta": tdf}).to_csv(out/f"{f.stem}_TD_stress_fit.csv", index=False)
        a.plot(sf, smf, lw=2, color=col, label=lab); b.plot(sf, lmf, lw=2, color=col); c.plot(sf, tdf, lw=2, color=col)
        anyp = True

    if anyp:
        h,l = a.get_legend_handles_labels()
        fig.subplots_adjust(right=0.78)
        if h: fig.legend(h,l,fontsize=7,loc="center left",bbox_to_anchor=(0.79,0.5))
        fig.savefig(PLOT/f"{folder.name}_stress_SM_LM_TD.png", dpi=200)
    plt.close(fig)

for folder in sorted([p for p in BASE.iterdir() if p.is_dir() and (p/"rawdata").is_dir()]): proc_folder(folder)
