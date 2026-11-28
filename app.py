import importlib
import io
import pickle
import subprocess
import sys
from datetime import time
from pathlib import Path

import pandas as pd
import streamlit as st

import dosing_rules
importlib.reload(dosing_rules)      # pick up medicines added through the "Add medicine" tab
from dosing_rules import (DRUGS, CUSTOM_NAMES, bmi_category, clock_times, compute_bmi, delete_custom_drug,
                          recommend, save_custom_drug)

ROOT = Path(__file__).parent

# ---------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------
st.set_page_config(page_title="BMI Medicine Dose & Schedule Predictor", page_icon="💊", layout="centered")

st.title("💊 BMI-based Medicine Dose & Schedule Predictor")
st.caption(
    "ML project demo — predicts the dose per intake (mg), how many times to take it, "
    "the gap between doses, and the daily limit, for **daily** or **occasional** use."
)
st.warning(
    "⚠️ For educational / ML-project purposes only. This is **not** real medical advice — "
    "always consult a doctor or pharmacist for actual dosing decisions.",
    icon="⚠️",
)


# ---------------------------------------------------------------
# Load models (cached)
# ---------------------------------------------------------------
@st.cache_resource
def load_bundle():
    with open(ROOT / "model_pickle", "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_options():
    try:
        with open(ROOT / "model_options.pkl", "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        return {"drugs": list(DRUGS), "genders": ["Male", "Female"], "usage_types": ["Daily", "Occasional"]}


try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error("Model file 'model_pickle' not found. Run `python train_model.py` first, then refresh.")
    st.stop()

options = load_options()
USAGE_LABELS = {
    "Daily": "📅 Daily (regular schedule)",
    "Occasional": "🕒 Occasional (only when needed)",
}

tab1, tab2, tab3 = st.tabs(["🧍 Single Prediction", "📄 Batch Prediction", "➕ Add medicine"])

# ================= SINGLE PREDICTION =================
with tab1:
    st.subheader("Enter patient details")

    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=30)
        height_cm = st.number_input("Height (cm)", min_value=30.0, max_value=250.0, value=170.0)
    with col2:
        gender = st.selectbox("Gender", options["genders"])
        weight_kg = st.number_input("Weight (kg)", min_value=2.0, max_value=300.0, value=70.0)

    categories = ["All categories"] + sorted({DRUGS[d]["category"] for d in options["drugs"]})
    category = st.selectbox("Filter by category", categories)
    drug_list = [d for d in options["drugs"] if category == "All categories" or DRUGS[d]["category"] == category]
    drug = st.selectbox(f"Medicine / Drug ({len(drug_list)} available)", drug_list,
                        format_func=lambda d: f"{d}  —  {DRUGS[d]['category']}")

    usage = st.radio(
        "How will the medicine be taken?",
        options["usage_types"],
        format_func=lambda u: USAGE_LABELS[u],
        horizontal=True,
    )
    can_prn = DRUGS[drug]["supports_occasional"]
    if usage == "Occasional" and not can_prn:
        st.info(DRUGS[drug]["no_occasional_reason"] + " The regular schedule will be shown.")

    first_dose = st.time_input("First dose time", value=time(8, 0)) if usage == "Daily" or not can_prn else None

    min_age = DRUGS[drug].get("min_age")
    if min_age and age < min_age:
        st.warning(f"{drug} is not recommended below {min_age} years of age. "
                   "The numbers below are only an educational estimate - ask a doctor first.")

    bmi = compute_bmi(weight_kg, height_cm)
    st.info(f"Calculated BMI: **{bmi}** ({bmi_category(bmi)})")

    if st.button("🔍 Predict Dose & Schedule", type="primary"):
        patient = pd.DataFrame([{
            "Age": age, "Gender": gender, "Height_cm": height_cm, "Weight_kg": weight_kg,
            "BMI": bmi, "Drug": drug, "Usage_Type": usage,
        }])
        r = recommend(bundle, patient).iloc[0]

        st.success(f"### {drug}: {r['Dose_mg']:.1f} mg per intake")

        m1, m2, m3 = st.columns(3)
        if r["Usage_Type"] == "Daily":
            m1.metric("Times per day", int(r["Times_Per_Day"]))
            m2.metric("Gap between doses", f"{r['Interval_Hours']:g} h")
            m3.metric("Duration", f"{int(r['Course_Days'])} days")
        else:
            m1.metric("Max times in 24 h", int(r["Times_Per_Day"]))
            m2.metric("Minimum gap", f"{r['Interval_Hours']:g} h")
            m3.metric("Max continuous use", f"{int(r['Course_Days'])} days")

        m4, m5 = st.columns(2)
        m4.metric("Total per day (if all doses taken)", f"{r['Daily_Total_mg']:.0f} mg")
        m5.metric("Safe daily limit", f"{r['Max_Daily_mg']:.0f} mg")

        if r["Usage_Type"] == "Daily":
            first = first_dose.strftime("%H:%M")
            times = clock_times(first, int(r["Times_Per_Day"]), float(r["Interval_Hours"]))
            st.markdown("**🗓️ Suggested timetable:** " + "  →  ".join(f"`{t}`" for t in times))
            st.caption(f"Take **{r['Dose_mg']:.1f} mg** at each time. Repeat daily for {int(r['Course_Days'])} days "
                       f"{'(or as prescribed)' if 'course_days' in DRUGS[drug] else '— see a doctor if symptoms continue'}.")
        else:
            st.markdown(
                f"**🕒 Occasional use rule:** take **{r['Dose_mg']:.1f} mg** only when you need it. "
                f"Wait at least **{r['Interval_Hours']:g} hours** before the next dose and take it no more than "
                f"**{int(r['Times_Per_Day'])} times** in 24 hours. If you still need it after "
                f"**{int(r['Course_Days'])} days**, see a doctor."
            )

        for note in r["Notes"].split(" | "):
            st.write(f"• {note}")

# ================= BATCH PREDICTION =================
with tab2:
    st.subheader("Upload a CSV file for multiple patients")
    st.markdown(
        "Required columns: `Age, Gender, Height_cm, Weight_kg, Drug`. "
        "Optional: `Usage_Type` (`Daily` or `Occasional`, default = Daily). "
        "BMI is calculated automatically if not included."
    )

    template_df = pd.DataFrame({
        "Age": [30, 45, 8, 25, 52, 35, 28, 60], "Gender": ["Male", "Female", "Male", "Female", "Male", "Female", "Male", "Female"],
        "Height_cm": [175, 160, 125, 165, 172, 158, 178, 155], "Weight_kg": [90, 55, 25, 60, 78, 52, 82, 64],
        "Drug": ["Paracetamol", "Naproxen", "Amoxicillin", "Levocetirizine", "Pantoprazole",
                 "Ondansetron", "Ciprofloxacin", "Ambroxol"],
        "Usage_Type": ["Daily", "Occasional", "Daily", "Occasional", "Daily", "Occasional", "Daily", "Daily"],
    })
    st.download_button("⬇️ Download sample CSV template", data=template_df.to_csv(index=False),
                       file_name="sample_patients_template.csv", mime="text/csv")

    uploaded_file = st.file_uploader("Upload patient CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            missing = {"Age", "Gender", "Height_cm", "Weight_kg", "Drug"} - set(batch_df.columns)
            if missing:
                st.error(f"Missing required column(s): {', '.join(sorted(missing))}")
            else:
                problems = []
                if not batch_df["Drug"].isin(options["drugs"]).all():
                    problems.append(f"Drug must be one of {options['drugs']}")
                if not batch_df["Gender"].isin(options["genders"]).all():
                    problems.append(f"Gender must be one of {options['genders']}")
                if "Usage_Type" in batch_df.columns and not batch_df["Usage_Type"].isin(options["usage_types"]).all():
                    problems.append(f"Usage_Type must be one of {options['usage_types']}")
                for col in ["Age", "Height_cm", "Weight_kg"]:
                    if pd.to_numeric(batch_df[col], errors="coerce").isna().any() or (batch_df[col] <= 0).any():
                        problems.append(f"{col} must contain positive numbers only")

                if problems:
                    for p in problems:
                        st.error(p)
                else:
                    out = recommend(bundle, batch_df)
                    st.success(f"Schedules predicted for {len(out)} patients ✅")
                    st.dataframe(out, use_container_width=True)

                    buf = io.StringIO()
                    out.to_csv(buf, index=False)
                    st.download_button("⬇️ Download results as CSV", data=buf.getvalue(),
                                       file_name="predicted_dose_schedule.csv", mime="text/csv")
        except Exception as e:
            st.error(f"Could not process file: {e}")

# ================= ADD MEDICINE =================
def retrain_models():
    """Rebuild the dataset and retrain both models so the new medicine becomes predictable."""
    for script in ("build_dataset.py", "train_model.py"):
        res = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"{script} failed:\n{res.stderr[-1500:]}")
    st.cache_resource.clear()


with tab3:
    st.subheader("Add any other medicine")
    st.markdown(
        "Fill in the label-style limits of the medicine. After you press **Add & retrain** the dataset is rebuilt and "
        "the models are retrained (about 1-2 minutes), then the medicine appears in the list. "
        "Values you enter are **your responsibility** - check them with a pharmacist / doctor."
    )

    c1, c2 = st.columns(2)
    with c1:
        new_name = st.text_input("Medicine name", placeholder="e.g. Azelastine")
        new_cat = st.text_input("Category", placeholder="e.g. Allergy (nasal)")
        max_single = st.number_input("Max single dose (mg)", min_value=0.0, value=100.0)
        adult_daily = st.number_input("Max daily dose - adult (mg)", min_value=0.0, value=200.0)
        elderly_daily = st.number_input("Max daily dose - age 65+ (mg)", min_value=0.0, value=200.0)
        per_kg = st.number_input("Max mg per kg per day (0 = no weight limit)", min_value=0.0, value=0.0)
    with c2:
        min_age_in = st.number_input("Minimum age (years, 0 = any)", min_value=0, max_value=100, value=0)
        times_in = st.number_input("Scheduled doses per day", min_value=1, max_value=4, value=2)
        occ_ok = st.checkbox("Can be taken only when needed (occasional)?", value=True)
        if occ_ok:
            prn_times = st.number_input("Occasional: max doses in 24 h", min_value=1, max_value=4, value=2)
            prn_gap = st.number_input("Occasional: minimum gap (hours)", min_value=1, max_value=24, value=8)
            prn_days = st.number_input("Occasional: max continuous days", min_value=1, max_value=30, value=3)
            days_adult = st.number_input("Regular use: days (adult)", min_value=1, max_value=60, value=5)
            days_child = st.number_input("Regular use: days (child under 12)", min_value=1, max_value=60, value=3)
        else:
            course = st.number_input("Full course length (days)", min_value=1, max_value=60, value=7)

    st.markdown("**How is the single dose decided?**")
    dtype = st.selectbox("Dose rule", ["Fixed dose", "mg per kg of body weight", "By age band", "By weight band"])
    if dtype == "Fixed dose":
        dose_fixed = st.number_input("Dose (mg)", min_value=0.0, value=100.0)
    elif dtype == "mg per kg of body weight":
        mg_kg = st.number_input("mg per kg per dose (capped at max single dose)", min_value=0.0, value=5.0)
    else:
        unit = "age (years)" if dtype == "By age band" else "weight (kg)"
        bands_txt = st.text_input(f"Bands as 'below:dose' pairs on {unit}", value="12:50, 40:100" if "age" in unit else "20:50, 40:100",
                                  help="Example '6:2.5, 12:5' means: below 6 -> 2.5 mg, below 12 -> 5 mg")
        band_default = st.number_input("Dose above the last band (mg)", min_value=0.0, value=200.0)
    new_note = st.text_area("Safety note shown to the user", value="Follow the label. Ask a doctor or pharmacist if unsure.")

    if st.button("➕ Add & retrain", type="primary"):
        try:
            name = new_name.strip()
            if not name:
                raise ValueError("Please enter a medicine name.")
            if name in DRUGS and name not in CUSTOM_NAMES:
                raise ValueError(f"'{name}' is already a built-in medicine.")
            if max_single > adult_daily:
                raise ValueError("Max single dose cannot be above the max daily dose.")
            if dtype == "Fixed dose":
                spec = {"type": "fixed", "dose": dose_fixed}
            elif dtype == "mg per kg of body weight":
                spec = {"type": "mg_per_kg", "mg_kg": mg_kg}
            else:
                pairs = [p.split(":") for p in bands_txt.replace(" ", "").split(",") if p]
                bands = sorted([[float(a), float(b)] for a, b in pairs])
                spec = {"type": "age_band" if dtype == "By age band" else "weight_band",
                        "bands": bands, "default": band_default}
            entry = {
                "category": new_cat.strip() or "Other", "max_single_mg": max_single,
                "adult_max_daily_mg": adult_daily, "elderly_max_daily_mg": min(elderly_daily, adult_daily),
                "max_mg_per_kg_day": per_kg or None, "scheduled_max_times": int(times_in),
                "dose_spec": spec, "note": new_note.strip(),
            }
            if min_age_in:
                entry["min_age"] = int(min_age_in)
            if occ_ok:
                entry.update(supports_occasional=True, prn_max_times=int(prn_times), prn_min_gap_h=int(prn_gap),
                             prn_max_days=int(prn_days), scheduled_days_adult=int(days_adult),
                             scheduled_days_child=int(days_child))
            else:
                entry.update(supports_occasional=False, course_days=int(course),
                             no_occasional_reason=f"{name} must be taken as a regular course, not 'only when needed'.")
            save_custom_drug(name, entry)
            with st.spinner("Rebuilding dataset and retraining models... (1-2 minutes)"):
                retrain_models()
            st.success(f"{name} added. Reloading...")
            st.rerun()
        except Exception as e:
            st.error(f"Could not add medicine: {e}")

    if CUSTOM_NAMES:
        st.divider()
        st.markdown("**Medicines you added:** " + ", ".join(CUSTOM_NAMES))
        to_del = st.selectbox("Remove a custom medicine", CUSTOM_NAMES)
        if st.button("🗑️ Remove & retrain"):
            delete_custom_drug(to_del)
            with st.spinner("Retraining..."):
                retrain_models()
            st.rerun()

st.divider()
with st.expander(f"{len(options['drugs'])} medicines supported (click to see by category)"):
    for cat_name in sorted({DRUGS[d]["category"] for d in options["drugs"]}):
        st.markdown(f"**{cat_name}:** " + ", ".join(d for d in options["drugs"] if DRUGS[d]["category"] == cat_name))
st.caption("Built with Streamlit • Models: Random Forest (dose regressor + frequency classifier) "
           "+ rule-based safety limits • Educational project only")
