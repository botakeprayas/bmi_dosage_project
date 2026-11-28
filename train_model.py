"""Train the two ML models and save model_pickle + model_options.pkl  (run: python train_model.py)"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dosing_rules import FEATURES

ROOT = Path(__file__).parent
df = pd.read_csv(ROOT / "data" / "bmi_medicine_dose_schedule_dataset.csv")

num = ["Age", "Height_cm", "Weight_kg", "BMI"]
cat = ["Gender", "Drug", "Usage_Type"]

X = df[FEATURES]
y_dose = df["Dose_mg"]
y_times = df["Times_Per_Day"]

# split by patient so the same person never appears in both train and test
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=2)
train_idx, test_idx = next(gss.split(X, groups=df["Patient_ID"]))


def make_preprocessor():
    return ColumnTransformer([
        ("numerical", Pipeline([("imputer", SimpleImputer(strategy="mean")),
                                ("scaling", StandardScaler())]), num),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


dose_model = make_pipeline(make_preprocessor(), RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=42, n_jobs=-1))
freq_model = make_pipeline(make_preprocessor(), RandomForestClassifier(n_estimators=100, min_samples_leaf=3, random_state=42, n_jobs=-1))

dose_model.fit(X.iloc[train_idx], y_dose.iloc[train_idx])
freq_model.fit(X.iloc[train_idx], y_times.iloc[train_idx])

pd_ = dose_model.predict(X.iloc[test_idx])
pt_ = freq_model.predict(X.iloc[test_idx])
print(f"Dose  : R2={r2_score(y_dose.iloc[test_idx], pd_):.4f}  MAE={mean_absolute_error(y_dose.iloc[test_idx], pd_):.2f} mg")
print(f"Times : accuracy={accuracy_score(y_times.iloc[test_idx], pt_):.4f}  macro-F1={f1_score(y_times.iloc[test_idx], pt_, average='macro'):.4f}")

te = df.iloc[test_idx].assign(pred_dose=pd_, pred_times=pt_)
report = te.groupby("Drug").apply(lambda g: pd.Series({
    "rows": len(g),
    "dose_MAE_mg": mean_absolute_error(g.Dose_mg, g.pred_dose),
    "times_acc": accuracy_score(g.Times_Per_Day, g.pred_times)}), include_groups=False).round(3)
print(report)

# final models use all data
dose_model.fit(X, y_dose)
freq_model.fit(X, y_times)

with open(ROOT / "model_pickle", "wb") as f:
    pickle.dump({"dose_model": dose_model, "freq_model": freq_model}, f)
with open(ROOT / "model_options.pkl", "wb") as f:
    pickle.dump({"drugs": sorted(df["Drug"].unique()), "genders": sorted(df["Gender"].unique()),
                 "usage_types": ["Daily", "Occasional"]}, f)
print("saved model_pickle and model_options.pkl")
