"""Build data/bmi_medicine_dose_schedule_dataset.csv from the original single-dose dataset."""
from pathlib import Path
import pandas as pd
from dosing_rules import DRUGS, build_schedule_dataset

ROOT = Path(__file__).parent
src = ROOT / "data" / "bmi_medicine_dose_dataset.csv"
dst = ROOT / "data" / "bmi_medicine_dose_schedule_dataset.csv"

df = pd.read_csv(src)
out = build_schedule_dataset(df)

# sanity checks
assert out["Daily_Total_mg"].le(out["Max_Daily_mg"] + 0.05).all(), "daily total crosses limit"
assert out["Times_Per_Day"].between(1, 4).all()
assert not ((out.Usage_Type == "Occasional") & out.Drug.map(lambda d: not DRUGS[d]["supports_occasional"])).any()
assert not out.isna().any().any()

out.to_csv(dst, index=False)
print(out.shape, "->", dst)
print(out.groupby(["Drug", "Usage_Type"]).agg(rows=("Dose_mg", "size"),
      dose_mean=("Dose_mg", "mean"), times=("Times_Per_Day", lambda s: sorted(s.unique())),
      interval=("Interval_Hours", lambda s: sorted(s.unique())),
      days=("Course_Days", lambda s: sorted(s.unique()))))
