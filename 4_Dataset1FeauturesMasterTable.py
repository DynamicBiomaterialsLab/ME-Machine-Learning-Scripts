from pathlib import Path
import re
import numpy as np
import pandas as pd

# Change Desired Path Directory
FREQ = Path(r"C:\Users\badil\OneDrive\Desktop\ME Project Scripts\Dataset1_all variants\Frequency Datasets")
AMPL = Path(r"C:\Users\badil\OneDrive\Desktop\ME Project Scripts\Dataset1_all variants\Amplitude Datasets")
MORPH_XLSX = Path(r"C:\Users\badil\Downloads\170326 Analysis.xlsx")
OUT  = Path(r"C:\Users\badil\OneDrive\Desktop\ME Project Scripts\Dataset1_all variants\Dataset1_Features_.xlsx")

auc = lambda x,y: float(np.trapezoid(y, x=np.log10(x)))
mG  = lambda y: float(np.nanmean(y))
mT = lambda y: float(np.nanmean(y))
at1 = lambda x,y: float(np.interp(np.log10(1.0),  np.log10(x), y))
at10 = lambda x,y: float(np.interp(np.log10(10.0), np.log10(x), y))

def parse_formulation(stem: str):
    s = stem.lower()
    protein = "sdrG" if "sdrg" in s else "noprotein"
    ligand  = "FgB"  if "fgb"  in s else "noligand"
    fd = 30 if "30x" in s else (10 if "10x" in s else (2 if "2x" in s else 1))
    scaffold = "Matrigel" if "matrigel" in s else ("Chitosan" if ("chitosan" in s or "cs" in s) else "")
    chain = 60 if "60kda" in s else (150 if "150kda" in s else 400)
    spacer  = "none" if "matrigel" in s else ("ELP" if "elp" in s else ("PEG" if "peg" in s else ("unfunctionalised" if ("chitosan" in s or "cs" in s) else "")))
    m = re.search(r"(\d+)pc", s)
    wt = float(m.group(1)) if m else np.nan
    if np.isnan(wt):
        m = re.search(r"(\d+[._]?\d*)mgml", s)
        wt = float(m.group(1).replace("_","."))/10.0 if m else np.nan
    ph1 = "SHC" if "shc" in s else "nopH1"
    ph2 = "BGP" if "bgp" in s else "nopH2"
    temp = 25 if "25c" in s else (37 if "37c" in s else "")
    buffer = "TBS 1mM Ca " if "tbs" in s else "noBuffer"
    return protein, ligand, fd, scaffold, chain, spacer, wt, ph1, ph2, temp, buffer

def load_xy(p: Path):
    d = pd.read_csv(p)
    x = pd.to_numeric(d.iloc[:,0], errors="coerce").to_numpy(float)
    y = pd.to_numeric(d.iloc[:,1], errors="coerce").to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y) & (x>0) & (y>0)
    x,y = x[ok], y[ok]
    i = np.argsort(x)
    return x[i], y[i]

def feats(x, y, kind, axis, include_at):
    pre = f"{kind} {axis}"
    out = {
        f"{pre} AUC": auc(x,y),
        f"{pre} Max": float(np.nanmax(y)),
        f"{pre} Min": float(np.nanmin(y)),
        f"{pre} mean": (mG(y) if kind in ("SM","LM") else mT(y)),
    }
    if include_at:
        out[f"{pre} at 1 rad/s"]  = at1(x,y)  if (x.min() <= 1.0  <= x.max()) else np.nan
        out[f"{pre} at 10 rad/s"] = at10(x,y) if (x.min() <= 10.0 <= x.max()) else np.nan
    return out

def index_fits(root: Path, suffixes):
    idx = {}
    for vf in (p for p in root.iterdir() if p.is_dir()):
        for p in vf.glob("*.csv"):
            for suf in suffixes:
                if p.stem.endswith("_"+suf):
                    base = p.stem[:-(len(suf)+1)]
                    idx.setdefault((vf.name, base), {})[suf] = p
                    break
    return idx

freq_idx = index_fits(FREQ, ["SM_fit","LM_fit","TD_fit"])
ampl_idx = index_fits(AMPL, ["SM_stress_fit","LM_stress_fit","TD_stress_fit"])

rows=[]
for (variant, base) in sorted(set(freq_idx) | set(ampl_idx)):
    protein, ligand, fd, scaffold, chain, spacer, wt, ph1, ph2, temp, buffer = parse_formulation(base)
    r = {
        "VariantFolder":variant,"BaseName":base,"Protein":protein,"Ligand":ligand,"Functional density":fd,
        "Scaffold":scaffold,"Chain Length":chain,"Spacer":spacer,"Weight %":wt,
        "pH additive 1":ph1,"pH additive 2":ph2,"Temperature":temp,"Buffer":buffer
    }

    d = freq_idx.get((variant, base), {})
    for kind,suf in [("SM","SM_fit"),("LM","LM_fit"),("TD","TD_fit")]:
        if suf in d:
            x,y = load_xy(d[suf])
            r.update(feats(x,y,kind,"Frequency",True))

    d = ampl_idx.get((variant, base), {})
    for kind,suf in [("SM","SM_stress_fit"),("LM","LM_stress_fit"),("TD","TD_stress_fit")]:
        if suf in d:
            x,y = load_xy(d[suf])
            r.update(feats(x,y,kind,"Amplitude",False))

    rows.append(r)

df = pd.DataFrame(rows)

morph = pd.read_excel(MORPH_XLSX)
morph["Image origin"] = morph["Image origin"].astype(str)
morph = morph[morph["Image origin"].str.strip().ne("")].copy()

def jpg(p: str) -> str:
    p = str(p).replace("\\","/")
    return p.split("/")[-1].strip()

def lows(s) -> str:
    return str(s).lower()

def densityfilename(fn: str) -> bool:
    return bool(re.search(r"(^|[_-])(2x|10x|30x)([_-]|$)", fn.lower()))

def imgscaffold(img_origin: str) -> str:
    fn = jpg(img_origin).lower()
    if ("chit" in fn) or ("chitosan" in fn) or re.search(r"(^|[_-])cs\d*", fn):
        return "Chitosan"
    if ("matrigel" in fn) or re.search(r"(^|[_-])mg([_-]|$)", fn):
        return "Matrigel"
    return "Unknown"

def imgchain(img_origin: str) -> str:
    fn = jpg(img_origin).lower()
    m = re.search(r"(\d+)\s*kda", fn)
    if m: return m.group(1)
    if "60kda"  in fn or "cs60"  in fn or "chitosan60"  in fn: return "60"
    if "150kda" in fn or "cs150" in fn or "chitosan150" in fn: return "150"
    return "Unknown"

def imgspacer(img_origin: str) -> str:
    fn = jpg(img_origin).lower()
    if ("unfunctionalised" in fn) or re.search(r"(^|[_+\-])unf([_+\-]|$)", fn):
        return "unfunctionalised"
    if "peg" in fn: return "PEG"
    if "elp" in fn: return "ELP"
    return "none"

def imgfunctionaldensity(img_origin: str) -> str:
    fn = jpg(img_origin).lower()
    if re.search(r"(^|[_-])30x([_-]|$)", fn): return "30"
    if re.search(r"(^|[_-])10x([_-]|$)", fn): return "10"
    if re.search(r"(^|[_-])2x([_-]|$)",  fn): return "2"
    return "1"

def imgadditive(img_origin: str) -> str:
    fn = jpg(img_origin).lower()
    has_shc = ("shc" in fn)
    has_bgp = ("bgp" in fn)
    if has_shc and has_bgp: return "SHC+BGP"
    if has_shc: return "SHC"
    if has_bgp: return "BGP"
    return "none"

def basefunctionaldensity(v) -> str:
    try: return str(int(float(v)))
    except: return "1"

def baseadditive(row: pd.Series) -> str:
    ph1 = lows(row.get("pH additive 1",""))
    ph2 = lows(row.get("pH additive 2",""))
    has_shc = ("shc" in ph1) or ("shc" in ph2)
    has_bgp = ("bgp" in ph1) or ("bgp" in ph2)
    if has_shc and has_bgp: return "SHC+BGP"
    if has_shc: return "SHC"
    if has_bgp: return "BGP"
    return "none"

def is_unf_shc_bgp_chit(base_row: pd.Series) -> int | None:
    if str(base_row.get("Scaffold","")).strip().lower() != "chitosan":
        return None
    sp = str(base_row.get("Spacer","")).strip().lower()
    if ("unfunctionalised" not in sp) and (sp != "unf"):
        return None
    if baseadditive(base_row) != "SHC+BGP":
        return None
    try:
        ch = int(float(base_row.get("Chain Length", np.nan)))
    except:
        return None
    return ch if ch in (60,150) else None

def img_is_chit_unf_shc_bgp(img_origin: str, chain_required: int) -> bool:
    fn = jpg(img_origin).lower()
    has_chit  = ("chit" in fn) or ("chitosan" in fn) or bool(re.search(r"(^|[_+\-])cs\d*", fn))
    has_unf   = ("unfunctionalised" in fn) or bool(re.search(r"(^|[_+\-])unf([_+\-]|$)", fn))
    has_shc   = ("shc" in fn)
    has_bgp   = ("bgp" in fn)
    if chain_required == 60:
        has_chain = ("60kda" in fn) or ("cs60" in fn) or bool(re.search(r"(^|[_+\-])60kda([_+\-]|$)", fn))
    else:
        has_chain = ("150kda" in fn) or ("cs150" in fn) or bool(re.search(r"(^|[_+\-])150kda([_+\-]|$)", fn))
    return bool(has_chit and has_chain and has_unf and has_shc and has_bgp)

def is_match(base_row: pd.Series, img_origin: str) -> bool:
    fn = jpg(img_origin).lower()

    special_chain = is_unf_shc_bgp_chit(base_row)
    if special_chain is not None:
        return img_is_chit_unf_shc_bgp(img_origin, special_chain)

    b_scaf = str(base_row.get("Scaffold","")).strip()
    i_scaf = imgscaffold(img_origin)
    if i_scaf != "Unknown" and b_scaf and b_scaf != i_scaf:
        return False

    b_chain = str(base_row.get("Chain Length","")).strip()
    i_chain = imgchain(img_origin)
    if i_chain != "Unknown" and b_chain:
        try:
            if str(int(float(b_chain))) != i_chain:
                return False
        except:
            pass

    b_spacer = lows(base_row.get("Spacer","")).strip()
    i_spacer = imgspacer(img_origin).lower()

    if "unfunctionalised" in b_spacer:
        has_unf = ("unfunctionalised" in fn) or bool(re.search(r"(^|[_+\-])unf([_+\-]|$)", fn))
        if not has_unf: return False
        if ("peg" in fn) or ("elp" in fn) or densityfilename(fn): return False
    else:
        if b_spacer == "peg" and i_spacer != "peg": return False
        if b_spacer == "elp" and i_spacer != "elp": return False
        if b_spacer in ("none","") and i_spacer != "none": return False

    b_fd = basefunctionaldensity(base_row.get("Functional density",1))
    if b_fd != "1" and imgfunctionaldensity(img_origin) != b_fd: return False
    if b_fd == "1" and densityfilename(fn): return False

    if baseadditive(base_row) != imgadditive(img_origin): return False
    return True

def inferday(s: str) -> str:
    s = str(s).replace("\\","/").lower()
    if re.search(r"\bday\s*[_-]?\s*1(?!\d)", s): return "Day1"
    if re.search(r"\bday\s*[_-]?\s*2(?!\d)", s): return "Day2"
    if re.search(r"\bday\s*[_-]?\s*5(?!\d)", s): return "Day5"
    return "Unknown"

morph["Day"] = morph["Image origin"].apply(inferday)

M_METRICS = [
    "Area","Eccentricity","Length of Major Axis","Length of Minor Axis",
    "Perimeter","Solidity",
    "Average Intensity (channel 1)","Average Intensity (channel 2)","Average Intensity (channel 3)",
]
for c in M_METRICS:
    if c in morph.columns:
        morph[c] = pd.to_numeric(morph[c], errors="coerce")

for dnum in ["1","2","5"]:
    for m in M_METRICS:
        col = f"Day {dnum} {m}"
        if col not in df.columns:
            df[col] = np.nan

for c in ["Matching Filenames","Day1 Filenames","Day2 Filenames","Day5 Filenames"]:
    if c not in df.columns:
        df[c] = ""

img_list = morph["Image origin"].astype(str).tolist()

for idx, row in df.iterrows():
    matched = [p for p in img_list if is_match(row, p)]
    if not matched:
        continue

    df.at[idx, "Matching Filenames"] = ", ".join(sorted(set(jpg(p) for p in matched)))

    day1 = sorted(set(jpg(p) for p in matched if inferday(p) == "Day1"))
    day2 = sorted(set(jpg(p) for p in matched if inferday(p) == "Day2"))
    day5 = sorted(set(jpg(p) for p in matched if inferday(p) == "Day5"))
    df.at[idx, "Day1 Filenames"]= ", ".join(day1)
    df.at[idx, "Day2 Filenames"]= ", ".join(day2)
    df.at[idx, "Day5 Filenames"]= ", ".join(day5)

    mm = morph[morph["Image origin"].isin(matched)].copy()
    if mm.empty:
        continue
    for day_label, day_num in [("Day1","1"),("Day2","2"),("Day5","5")]:
        dd = mm[mm["Day"] == day_label]
        if dd.empty:
            continue
        means = dd[M_METRICS].mean(numeric_only=True)
        for m in M_METRICS:
            df.at[idx, f"Day {day_num} {m}"] = float(means.get(m)) if pd.notna(means.get(m)) else np.nan

df.to_excel(OUT, index=False)