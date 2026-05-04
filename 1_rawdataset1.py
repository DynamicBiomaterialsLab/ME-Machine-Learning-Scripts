from __future__ import annotations
from pathlib import Path
from typing import List, Optional
import pandas as pd
import numpy as np

# Change Desired Path Directory
BASE_DIR = Path(r"C:\Users\badil\OneDrive\Desktop\ME Project Scripts\Dataset1_all variants")

TARGET_COLS = [
    "Angular Frequency", "Storage Modulus", "Loss Modulus", "Loss Factor",
    "Shear Strain", "Shear Stress", "Torque", "Status",
    "Complex Viscosity", "Complex Shear Modulus", "Shear Rate"
]

def rowtext(row: pd.Series) -> str:
    return " ".join(map(str, row.values)).lower()

def getnextheaderindex(rows: List[int], val: int) -> Optional[int]:
    return next((x for x in rows if x > val), None)

def intervalblock(df: pd.DataFrame, header_row: int, end_row: int) -> pd.DataFrame:
    data = df.iloc[header_row + 4:end_row].copy()
    data.columns = list(df.loc[header_row])
    return data.dropna(how="all")

def extractintervalblocks(raw_sheet: pd.DataFrame) -> List[pd.DataFrame]:
    interval_pairs, last_int = [], None
    for i in raw_sheet.index:
        row = raw_sheet.loc[i]
        tx = rowtext(row)
        if "interval and data points" in tx:
            try:
                idx = next(j for j, v in enumerate(row) if "interval and data points" in str(v).lower())
                last_int = int(str(row.iloc[idx + 1]).strip())
            except Exception:
                last_int = None
            continue
        if "interval data" in tx:
            interval_pairs.append((i, last_int))
            last_int = None
    if not interval_pairs:
        return []
    datasets, current_tables, last_interval = [], [], None
    header_rows = [h for h, _ in interval_pairs]
    for header_row, interval_num in interval_pairs:
        if interval_num == 1 and last_interval is not None and current_tables:
            datasets.append(pd.concat(current_tables, ignore_index=True))
            current_tables = []
        end_row = getnextheaderindex(header_rows, header_row) or len(raw_sheet)
        tbl = intervalblock(raw_sheet, header_row, end_row)
        if not tbl.empty:
            current_tables.append(tbl)
        last_interval = interval_num
    if current_tables:
        datasets.append(pd.concat(current_tables, ignore_index=True))
    return datasets

def _norm(s: object) -> str:
    return str(s).strip().lower()

def pickcolumn(df: pd.DataFrame, *tokens: str) -> Optional[str]:
    for c in df.columns:
        if all(tok in _norm(c) for tok in tokens):
            return c
    return None

def columnseries(df: pd.DataFrame, col_label: Optional[str]) -> pd.Series:
    if col_label is None or col_label not in df.columns:
        return pd.Series([np.nan] * len(df), index=df.index)
    obj = df[col_label]
    return obj.iloc[:, 0] if isinstance(obj, pd.DataFrame) else obj

def extractcolumns(xlsx_path: Path) -> pd.DataFrame:
    empty = pd.DataFrame(columns=TARGET_COLS)
    try:
        xls = pd.ExcelFile(xlsx_path)
    except Exception:
        return empty
    sheet = next((s for s in xls.sheet_names if s.lower() == "data1"), None)
    if sheet is None:
        return empty
    datasets = extractintervalblocks(pd.read_excel(xls, sheet, header=None))
    chunks = []

    for d in datasets:
        cols = {
            "Angular Frequency": pickcolumn(d, "angular", "frequency") or pickcolumn(d, "frequency"),
            "Storage Modulus": pickcolumn(d, "storage", "modulus"),
            "Loss Modulus": pickcolumn(d, "loss", "modulus"),
            "Loss Factor": pickcolumn(d, "loss", "factor") or pickcolumn(d, "tan"),
            "Shear Strain": pickcolumn(d, "shear", "strain") or pickcolumn(d, "oscillation", "strain") or pickcolumn(d, "strain"),
            "Shear Stress": pickcolumn(d, "shear", "stress") or pickcolumn(d, "stress"),
            "Torque": pickcolumn(d, "torque"),
            "Status": pickcolumn(d, "status"),
            "Complex Viscosity": pickcolumn(d, "complex", "viscosity") or pickcolumn(d, "viscosity"),
            "Complex Shear Modulus": pickcolumn(d, "complex", "shear", "modulus") or pickcolumn(d, "complex", "modulus"),
            "Shear Rate": pickcolumn(d, "shear", "rate") or pickcolumn(d, "rate"),
        }
        out = pd.DataFrame({name: columnseries(d, col) for name, col in cols.items()}).dropna(how="all")
        for c in out.columns:
            if c != "Status":
                out[c] = pd.to_numeric(out[c], errors="coerce")
        out = out.loc[out.drop(columns=["Status"]).notna().any(axis=1) | out["Status"].notna()]
        if not out.empty:
            chunks.append(out)
    return pd.concat(chunks, ignore_index=True) if chunks else empty

def processfolder(folder: Path):
    out_dir = folder / "rawdata"
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(folder.glob("*.xlsx")):
        df = extractcolumns(f)
        if not df.empty:
            df.to_excel(out_dir / f"{f.stem}_rawdata.xlsx", index=False, sheet_name="rawdata")

def main():
    for folder in sorted(p for p in BASE_DIR.iterdir() if p.is_dir()):
        if any(folder.glob("*.xlsx")):
            processfolder(folder)
if __name__ == "__main__":
    main()