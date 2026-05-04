from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt

# Change Desired Path Directory
BASE = Path(r"C:\Users\badil\OneDrive\Desktop\ME Project Scripts\Dataset1_all variants")
OUT  = BASE / "Frequency Datasets"; OUT.mkdir(exist_ok=True)
PLOT = OUT / "Plots"; PLOT.mkdir(exist_ok=True)

STRN, MINF, N, DEG, TAN_MAX, FIG = 3, 6, 300, 3, 100.0, (16, 9)

def read_xlsx(p):
    xls = pd.ExcelFile(p); sh = "raw_11cols" if "raw_11cols" in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(xls, sh)
    ren = {}
    for c in df.columns:
        cl = str(c).lower()
        if ("angular" in cl and "frequency" in cl) or cl in ("w","omega"): ren[c] = "Angular Frequency"
        elif ("shear" in cl and "strain" in cl) or cl == "strain": ren[c] = "Shear Strain"
        elif ("storage" in cl and "modulus" in cl) or "g′" in cl or "g'" in cl: ren[c] = "Storage Modulus"
        elif ("loss" in cl and "modulus" in cl) or "g″" in cl or 'g"' in cl: ren[c] = "Loss Modulus"
    return df.rename(columns=ren)

def block(df):
    d = df[["Angular Frequency","Shear Strain","Storage Modulus","Loss Modulus"]].apply(pd.to_numeric, errors="coerce").dropna()
    d = d[(d["Angular Frequency"]>0)&(d["Storage Modulus"]>0)&(d["Loss Modulus"]>0)]
    d["g"] = d["Shear Strain"].round(STRN)
    best = d.groupby("g")["Angular Frequency"].nunique().idxmax()
    b = d[d["g"]==best].groupby("Angular Frequency", as_index=False).agg({"Storage Modulus":"mean","Loss Modulus":"mean"}).sort_values("Angular Frequency")
    return b if b["Angular Frequency"].nunique() >= MINF else None

def fit(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float); ok=np.isfinite(x)&np.isfinite(y)&(x>0)&(y>0); x,y=x[ok],y[ok]
    lx,ly=np.log10(x),np.log10(y); deg=min(DEG, max(1, x.size-2)); c=np.polyfit(lx,ly,deg)
    xf=np.logspace(lx.min(), lx.max(), N); yf=10**np.polyval(c,np.log10(xf))
    return xf, np.where(np.isfinite(yf)&(yf>0), yf, np.nan)

def proc_folder(folder):
    raw = folder/"rawdata"; files = sorted([p for p in raw.glob("*_rawdata.xlsx") if not p.name.startswith("~$")])
    if not files: return
    out = OUT/folder.name; out.mkdir(exist_ok=True)
    fig,(a,b,c)=plt.subplots(3,1,figsize=FIG,sharex=True)
    for ax in (a,b,c): ax.set_xscale("log"); ax.grid(True, which="both", ls=":")
    a.set_yscale("log"); b.set_yscale("log")
    a.set_ylabel("SM (G′) [Pa]"); b.set_ylabel("LM (G″) [Pa]"); c.set_ylabel("TD (tan δ)"); c.set_xlabel("Angular Frequency [rad/s]")
    fig.suptitle(f"{folder.name} — SM/LM/TD", y=0.995)
    anyp=False

    for i,f in enumerate(files):
        col=f"C{i%10}"; lab=f.stem.replace("_rawdata","")
        blk = block(read_xlsx(f))
        if blk is None: continue
        w=blk["Angular Frequency"].to_numpy(float); sm=blk["Storage Modulus"].to_numpy(float); lm=blk["Loss Modulus"].to_numpy(float)
        td=lm/sm; m=np.isfinite(td)&(td>0)&(td<=TAN_MAX); wtd,td=w[m],td[m]
        if np.unique(wtd).size < MINF: continue
        wsm,smf=fit(w,sm); wlm,lmf=fit(w,lm); wtf,tdf=fit(wtd,td)

        pd.DataFrame({"Angular Frequency [rad/s]": wsm, "SM_fit_Gp": smf}).to_csv(out/f"{f.stem}_SM_fit.csv", index=False)
        pd.DataFrame({"Angular Frequency [rad/s]": wlm, "LM_fit_Gpp": lmf}).to_csv(out/f"{f.stem}_LM_fit.csv", index=False)
        pd.DataFrame({"Angular Frequency [rad/s]": wtf, "TD_fit_tan_delta": tdf}).to_csv(out/f"{f.stem}_TD_fit.csv", index=False)

        a.plot(w,sm,alpha=0.25,color=col); b.plot(w,lm,alpha=0.25,color=col); c.plot(wtd,td,alpha=0.25,color=col)
        a.plot(wsm,smf,linewidth=2,color=col,label=lab); b.plot(wlm,lmf,linewidth=2,color=col); c.plot(wtf,tdf,linewidth=2,color=col)
        anyp=True

    if anyp:
        h,l=a.get_legend_handles_labels()
        fig.subplots_adjust(right=0.78, top=0.95)
        if h: fig.legend(h,l,fontsize=7,loc="center left",bbox_to_anchor=(0.80,0.5))
        fig.savefig(PLOT/f"{folder.name}_SM_LM_TD.png", dpi=200)
    plt.close(fig)

for folder in sorted([p for p in BASE.iterdir() if p.is_dir() and (p/"rawdata").is_dir()]): proc_folder(folder)
