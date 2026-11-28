# 💊 BMI Medicine Dose & Schedule Predictor (educational ML project)

Predicts, from Age / Gender / Height / Weight / Drug:

| Output | Daily use | Occasional use (only when needed) |
|---|---|---|
| Dose per intake (mg) | ML (Random Forest) | ML (Random Forest) |
| Times | scheduled doses per day (ML) | **max** doses in 24 h (ML) |
| Gap | gap between doses | **minimum** gap between doses |
| Total per day | dose × times | dose × times (upper bound) |
| Safe daily limit | rule layer | rule layer |
| Duration | days of use / course | max continuous days before seeing a doctor |

## Supported medicines (30)
Medicines marked *(new)* were added in the latest update (22 new medicines: pain/NSAIDs, allergy, cough, acidity,
nausea/diarrhoea and more antibiotics). "Min age" is the age below which a warning is shown.

| Medicine | Category | Daily | Occasional | Min age |
|---|---|---|---|---|
| Paracetamol | Pain / fever | ✅ up to 4×/day | ✅ max 3×/24 h, gap ≥ 6 h | - |
| Ibuprofen | Pain / inflammation (NSAID) | ✅ up to 3×/day | ✅ max 2×/24 h, gap ≥ 8 h | - |
| Amoxicillin | Antibiotic | ✅ up to 3×/day, 7 days | ❌ full course only | - |
| Cetirizine | Allergy (antihistamine) | ✅ 1×/day | ✅ max 1×/24 h, gap ≥ 24 h | - |
| Omeprazole | Acidity / reflux (PPI) | ✅ 1×/day, 14 days | ❌ needs days to work | - |
| Diclofenac | Pain / inflammation (NSAID) | ✅ up to 3×/day | ✅ max 2×/24 h, gap ≥ 8 h | - |
| Azithromycin | Antibiotic | ✅ 1×/day, 3 days | ❌ full course only | - |
| Cefixime | Antibiotic | ✅ up to 2×/day, 7 days | ❌ full course only | - |
| Aspirin *(new)* | Pain / fever (NSAID) | ✅ up to 4×/day | ✅ max 3×/24 h, gap ≥ 6 h | 16 |
| Naproxen *(new)* | Pain / inflammation (NSAID) | ✅ up to 2×/day | ✅ max 2×/24 h, gap ≥ 12 h | 12 |
| Nimesulide *(new)* | Pain / fever (NSAID) | ✅ up to 2×/day | ✅ max 2×/24 h, gap ≥ 12 h | 12 |
| Mefenamic Acid *(new)* | Pain / cramps (NSAID) | ✅ up to 3×/day | ✅ max 2×/24 h, gap ≥ 8 h | 6 |
| Aceclofenac *(new)* | Pain / inflammation (NSAID) | ✅ up to 2×/day | ✅ max 2×/24 h, gap ≥ 12 h | 18 |
| Levocetirizine *(new)* | Allergy (antihistamine) | ✅ 1×/day | ✅ max 1×/24 h, gap ≥ 24 h | 2 |
| Loratadine *(new)* | Allergy (antihistamine) | ✅ 1×/day | ✅ max 1×/24 h, gap ≥ 24 h | 2 |
| Fexofenadine *(new)* | Allergy (antihistamine) | ✅ up to 2×/day | ✅ max 1×/24 h, gap ≥ 24 h | 6 |
| Montelukast *(new)* | Asthma / allergic rhinitis | ✅ 1×/day, 14 days | ❌ preventer, not a rescue drug | 2 |
| Dextromethorphan *(new)* | Dry cough (suppressant) | ✅ up to 4×/day | ✅ max 4×/24 h, gap ≥ 6 h | 6 |
| Ambroxol *(new)* | Chesty cough (mucolytic) | ✅ up to 3×/day | ✅ max 2×/24 h, gap ≥ 8 h | 2 |
| Pantoprazole *(new)* | Acidity / reflux (PPI) | ✅ 1×/day, 14 days | ❌ needs days to work | 5 |
| Rabeprazole *(new)* | Acidity / reflux (PPI) | ✅ 1×/day, 14 days | ❌ needs days to work | 12 |
| Famotidine *(new)* | Acidity / heartburn (H2 blocker) | ✅ up to 2×/day | ✅ max 2×/24 h, gap ≥ 12 h | 1 |
| Domperidone *(new)* | Nausea / vomiting | ✅ up to 3×/day | ✅ max 3×/24 h, gap ≥ 8 h | 12 |
| Ondansetron *(new)* | Nausea / vomiting | ✅ up to 3×/day | ✅ max 3×/24 h, gap ≥ 8 h | 4 |
| Loperamide *(new)* | Loose motions (anti-diarrhoeal) | ✅ up to 4×/day | ✅ max 4×/24 h, gap ≥ 4 h | 12 |
| Metronidazole *(new)* | Antibiotic / antiprotozoal | ✅ up to 3×/day, 7 days | ❌ full course only | 1 |
| Ciprofloxacin *(new)* | Antibiotic | ✅ up to 2×/day, 7 days | ❌ full course only | 18 |
| Levofloxacin *(new)* | Antibiotic | ✅ 1×/day, 5 days | ❌ full course only | 18 |
| Doxycycline *(new)* | Antibiotic | ✅ up to 2×/day, 7 days | ❌ full course only | 8 |
| Cefuroxime *(new)* | Antibiotic | ✅ up to 2×/day, 7 days | ❌ full course only | 2 |

Antibiotics, PPIs (Omeprazole / Pantoprazole / Rabeprazole) and Montelukast only have the *Daily* (course) mode.

> ⚠️ Educational only – not medical advice. The dataset is synthetic and the schedule rules are simplified label-style limits.

## Structure
```
app.py                         Streamlit app (single, batch prediction, Add-medicine tab)
custom_drugs.json              medicines you add (starts empty)
dosing_rules.py                drug rules, dataset builder, safety layer, recommend()
build_dataset.py               original CSV -> schedule CSV
train_model.py                 trains + saves model_pickle, model_options.pkl
data/bmi_medicine_dose_dataset.csv            original (single dose, 3 drugs)
data/bmi_medicine_dose_schedule_dataset.csv   schedule dataset (62,597 rows, 30 drugs, with schedule columns)
notebooks/01_data_cleaning.ipynb
notebooks/02_build_schedule_dataset.ipynb
notebooks/03_model_training.ipynb
```

## Run
```bash
pip install -r requirements.txt
python build_dataset.py     # optional - regenerates the schedule CSV
python train_model.py       # IMPORTANT: re-creates model_pickle for YOUR scikit-learn version
streamlit run app.py
```

## How it works
1. The original CSV has only 3 drugs. `build_dataset.py` adds the other 27 drugs by re-using 1,300 random patients each
   (only patients at/above the drug's minimum age) with a **synthetic** single dose (marked `Dose_Source = synthetic`), then expands each
   (patient, drug) into a **Daily** row and (if allowed) an **Occasional** row and adds
   `Times_Per_Day, Interval_Hours, Daily_Total_mg, Max_Daily_mg, Course_Days`.
2. Two models are trained: dose regressor + times-per-day classifier (split by `Patient_ID` to avoid leakage).
3. At prediction time a **safety layer** caps single dose, daily total (adult limit and mg/kg limit, lower for 65+),
   snaps band-type doses to real strengths (e.g. Montelukast 4 / 5 / 10 mg) and limits occasional-use frequency.

## Batch CSV
Required: `Age, Gender, Height_cm, Weight_kg, Drug` · Optional: `Usage_Type` (`Daily`/`Occasional`), `BMI`.
Drug names must match exactly (e.g. `Mefenamic Acid`). See `sample_patients_template.csv`.

## Adding any other medicine (beyond the 30)
**Easiest - inside the app:** open the **➕ Add medicine** tab, fill in the limits (max single / daily dose, times per day,
occasional-use rules, dose rule, minimum age, note) and press **Add & retrain**. The dataset is rebuilt and both models are
retrained automatically (1-2 minutes); the new medicine then appears in the medicine list and in batch CSV prediction.
You can also remove a custom medicine from the same tab.

**Or by file:** add an entry to `custom_drugs.json` (see `custom_drugs.example.json` for the format), then run
`python build_dataset.py` and `python train_model.py`. Custom medicines are loaded automatically and never overwrite the built-in 30.

**Dose rule types:** `fixed` (same dose for everyone), `mg_per_kg` (weight x mg/kg, capped), `age_band`, `weight_band`.
Entries are validated before they are saved (e.g. single dose must not exceed the daily limit).

## Honest limitations
- Frequency, interval, limits and duration are **rule-derived**, so the high accuracy (≈99%) shows the model learned the rules – not clinical validity.
- All medicines except Paracetamol / Ibuprofen / Amoxicillin have **synthetic doses** (mg/kg or age/weight bands) – their near-perfect scores only
  show that the model learned the generator rule. Replace them with real data when you have it.
- The rules are simplified label-style limits written for a student project. They must be reviewed by a qualified pharmacist/doctor before any real use.
- Some children in the data have adult-like weights (synthetic data).
