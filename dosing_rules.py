"""
dosing_rules.py
===============
Shared logic for the BMI Medicine Dose project (EDUCATIONAL USE ONLY).

What this module does
---------------------
1. Holds drug-wise rules (max single dose, max daily dose, how many times a day,
   minimum gap, duration) for 30 common medicines (pain, allergy, cough, stomach, antibiotics).
2. Builds the *schedule dataset* from the original single-dose dataset:
      - Usage_Type = "Daily"      -> person takes the medicine every day on a schedule
      - Usage_Type = "Occasional" -> person takes it only when needed (kadhi tari)
3. Provides `recommend()` which takes the trained ML models, predicts
   dose + times/day and then applies a safety layer (hard limits).

The rules are typical label-style limits written for a student ML project.
They are NOT a substitute for a doctor / pharmacist.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# ---------------------------------------------------------------
# Drug rules
# ---------------------------------------------------------------
# Keys
#   max_single_mg / adult_max_daily_mg / elderly_max_daily_mg (65+) / max_mg_per_kg_day (None = no weight limit)
#   scheduled_max_times : doses per day when taken regularly
#   times_if_dose_ge    : (dose_mg, times) -> use fewer, bigger doses when dose >= threshold
#   prn_*               : occasional ("only when needed") limits  - only if supports_occasional
#   course_days         : fixed course length (antibiotics, PPI)   - else scheduled_days_* / prn_max_days
#   age_daily_limits    : [(age_below, daily_cap_mg)]
#   dose_step_mg        : round predicted dose to a practical tablet / measure
DRUGS = {
    # ---------- original 3 drugs ----------
    "Paracetamol": {
        "category": "Pain / fever",
        "max_single_mg": 1000, "adult_max_daily_mg": 4000, "elderly_max_daily_mg": 3000,
        "max_mg_per_kg_day": 75, "scheduled_max_times": 4,
        "supports_occasional": True, "prn_max_times": 3, "prn_min_gap_h": 6, "prn_max_days": 3,
        "scheduled_days_adult": 5, "scheduled_days_child": 3,
        "note": "Do not combine with other products that contain paracetamol.",
    },
    "Ibuprofen": {
        "category": "Pain / inflammation (NSAID)",
        "max_single_mg": 600, "adult_max_daily_mg": 1200, "elderly_max_daily_mg": 1200,
        "max_mg_per_kg_day": 40, "scheduled_max_times": 3,
        "supports_occasional": True, "prn_max_times": 2, "prn_min_gap_h": 8, "prn_max_days": 3,
        "scheduled_days_adult": 5, "scheduled_days_child": 3,
        "note": "Take after food. Avoid if you have stomach ulcer, kidney problems or asthma triggered by painkillers.",
    },
    "Amoxicillin": {
        "category": "Antibiotic",
        "max_single_mg": 875, "adult_max_daily_mg": 1750, "elderly_max_daily_mg": 1750,
        "max_mg_per_kg_day": 45, "scheduled_max_times": 3, "times_if_dose_ge": (600, 2),
        "course_days": 7, "supports_occasional": False,
        "no_occasional_reason": "Amoxicillin is an antibiotic - it must be taken as a full course, not 'only when needed'.",
        "note": "Finish the full course exactly as prescribed, never stop early. Not for penicillin allergy.",
    },
    # ---------- new drugs ----------
    "Cetirizine": {
        "category": "Allergy (antihistamine)",
        "max_single_mg": 10, "adult_max_daily_mg": 10, "elderly_max_daily_mg": 10,
        "max_mg_per_kg_day": None, "age_daily_limits": [(6, 5.0)],
        "scheduled_max_times": 1, "dose_step_mg": 2.5,
        "supports_occasional": True, "prn_max_times": 1, "prn_min_gap_h": 24, "prn_max_days": 3,
        "scheduled_days_adult": 7, "scheduled_days_child": 5,
        "note": "May cause drowsiness - avoid driving. Not for children under 2 years.",
    },
    "Omeprazole": {
        "category": "Acidity / reflux (PPI)",
        "max_single_mg": 20, "adult_max_daily_mg": 40, "elderly_max_daily_mg": 40,
        "max_mg_per_kg_day": 3.5, "scheduled_max_times": 1, "dose_step_mg": 5,
        "course_days": 14, "supports_occasional": False,
        "no_occasional_reason": "Omeprazole needs a few days to work fully - it is not for instant, as-needed relief.",
        "note": "Take 30 minutes before breakfast. See a doctor if symptoms continue after the course.",
    },
    "Diclofenac": {
        "category": "Pain / inflammation (NSAID)",
        "max_single_mg": 50, "adult_max_daily_mg": 150, "elderly_max_daily_mg": 100,
        "max_mg_per_kg_day": 3, "scheduled_max_times": 3,
        "supports_occasional": True, "prn_max_times": 2, "prn_min_gap_h": 8, "prn_max_days": 3,
        "scheduled_days_adult": 5, "scheduled_days_child": 3,
        "note": "Take after food. Avoid with stomach ulcer, heart/kidney disease or asthma triggered by painkillers. "
                "Not recommended for children without a doctor's advice.",
    },
    "Azithromycin": {
        "category": "Antibiotic",
        "max_single_mg": 500, "adult_max_daily_mg": 500, "elderly_max_daily_mg": 500,
        "max_mg_per_kg_day": 12, "scheduled_max_times": 1,
        "course_days": 3, "supports_occasional": False,
        "no_occasional_reason": "Azithromycin is an antibiotic - it must be taken as a full course, not 'only when needed'.",
        "note": "Complete the full course. Tell your doctor about allergies or heart-rhythm problems.",
    },
    "Cefixime": {
        "category": "Antibiotic",
        "max_single_mg": 200, "adult_max_daily_mg": 400, "elderly_max_daily_mg": 400,
        "max_mg_per_kg_day": 8, "scheduled_max_times": 2,
        "course_days": 7, "supports_occasional": False,
        "no_occasional_reason": "Cefixime is an antibiotic - it must be taken as a full course, not 'only when needed'.",
        "note": "Finish the full course. Tell your doctor about any penicillin / cephalosporin allergy.",
    },
    # ================= 22 more medicines (educational label-style rules) =================
    # dose_spec  : how the SYNTHETIC single dose is generated (see synthetic_dose)
    #   {"type":"fixed","dose":x} | {"type":"mg_per_kg","mg_kg":x}
    #   {"type":"age_band","bands":[(age_below,dose),...],"default":x} | {"type":"weight_band",...same with weight}
    # min_age    : below this age the medicine is not recommended (rows excluded from the dataset + warning shown)
    # ---------- pain / fever / inflammation ----------
    "Aspirin": {
        "category": "Pain / fever (NSAID)", "min_age": 16,
        "max_single_mg": 650, "adult_max_daily_mg": 3000, "elderly_max_daily_mg": 2000,
        "max_mg_per_kg_day": None, "scheduled_max_times": 4,
        "dose_spec": {"type": "weight_band", "bands": [(60, 325)], "default": 500},
        "supports_occasional": True, "prn_max_times": 3, "prn_min_gap_h": 6, "prn_max_days": 3,
        "scheduled_days_adult": 5, "scheduled_days_child": 3,
        "note": "Take after food. Never give to children / teenagers under 16 (Reye's syndrome risk). Avoid with ulcer or bleeding problems.",
    },
    "Naproxen": {
        "category": "Pain / inflammation (NSAID)", "min_age": 12,
        "max_single_mg": 500, "adult_max_daily_mg": 1000, "elderly_max_daily_mg": 750,
        "max_mg_per_kg_day": 20, "scheduled_max_times": 2, "dose_step_mg": 125,
        "dose_spec": {"type": "weight_band", "bands": [(25, 125), (50, 250)], "default": 500},
        "supports_occasional": True, "prn_max_times": 2, "prn_min_gap_h": 12, "prn_max_days": 3,
        "scheduled_days_adult": 5, "scheduled_days_child": 3,
        "note": "Take after food. Avoid with stomach ulcer, kidney / heart disease or asthma triggered by painkillers.",
    },
    "Nimesulide": {
        "category": "Pain / fever (NSAID)", "min_age": 12,
        "max_single_mg": 100, "adult_max_daily_mg": 200, "elderly_max_daily_mg": 200,
        "max_mg_per_kg_day": 5, "scheduled_max_times": 2,
        "dose_spec": {"type": "fixed", "dose": 100},
        "supports_occasional": True, "prn_max_times": 2, "prn_min_gap_h": 12, "prn_max_days": 3,
        "scheduled_days_adult": 5, "scheduled_days_child": 3,
        "note": "Use for the shortest time possible - liver risk. Not for children under 12. Avoid with liver disease or alcohol use.",
    },
    "Mefenamic Acid": {
        "category": "Pain / cramps (NSAID)", "min_age": 6,
        "max_single_mg": 500, "adult_max_daily_mg": 1500, "elderly_max_daily_mg": 1000,
        "max_mg_per_kg_day": 25, "scheduled_max_times": 3, "dose_step_mg": 125,
        "dose_spec": {"type": "weight_band", "bands": [(20, 125), (30, 250)], "default": 500},
        "supports_occasional": True, "prn_max_times": 2, "prn_min_gap_h": 8, "prn_max_days": 3,
        "scheduled_days_adult": 5, "scheduled_days_child": 3,
        "note": "Take after food. Do not use for more than 7 days. Stop if you get diarrhoea or rash.",
    },
    "Aceclofenac": {
        "category": "Pain / inflammation (NSAID)", "min_age": 18,
        "max_single_mg": 100, "adult_max_daily_mg": 200, "elderly_max_daily_mg": 200,
        "max_mg_per_kg_day": None, "scheduled_max_times": 2,
        "dose_spec": {"type": "fixed", "dose": 100},
        "supports_occasional": True, "prn_max_times": 2, "prn_min_gap_h": 12, "prn_max_days": 3,
        "scheduled_days_adult": 5, "scheduled_days_child": 3,
        "note": "Take after food. Adults only. Avoid with stomach ulcer, heart or kidney disease.",
    },
    # ---------- allergy / cough / respiratory ----------
    "Levocetirizine": {
        "category": "Allergy (antihistamine)", "min_age": 2,
        "max_single_mg": 5, "adult_max_daily_mg": 5, "elderly_max_daily_mg": 5,
        "max_mg_per_kg_day": None, "age_daily_limits": [(6, 2.5)],
        "scheduled_max_times": 1, "dose_step_mg": 2.5,
        "dose_spec": {"type": "age_band", "bands": [(6, 2.5)], "default": 5},
        "supports_occasional": True, "prn_max_times": 1, "prn_min_gap_h": 24, "prn_max_days": 3,
        "scheduled_days_adult": 7, "scheduled_days_child": 5,
        "note": "Best taken in the evening - may cause drowsiness. Avoid alcohol and driving if sleepy.",
    },
    "Loratadine": {
        "category": "Allergy (antihistamine)", "min_age": 2,
        "max_single_mg": 10, "adult_max_daily_mg": 10, "elderly_max_daily_mg": 10,
        "max_mg_per_kg_day": None, "age_daily_limits": [(6, 5)],
        "scheduled_max_times": 1, "dose_step_mg": 5,
        "dose_spec": {"type": "age_band", "bands": [(6, 5)], "default": 10},
        "supports_occasional": True, "prn_max_times": 1, "prn_min_gap_h": 24, "prn_max_days": 3,
        "scheduled_days_adult": 7, "scheduled_days_child": 5,
        "note": "Non-drowsy for most people. Not for children under 2 years.",
    },
    "Fexofenadine": {
        "category": "Allergy (antihistamine)", "min_age": 6,
        "max_single_mg": 180, "adult_max_daily_mg": 180, "elderly_max_daily_mg": 180,
        "max_mg_per_kg_day": None, "age_daily_limits": [(12, 60)],
        "scheduled_max_times": 2, "times_if_dose_ge": (120, 1), "dose_step_mg": 30,
        "dose_spec": {"type": "age_band", "bands": [(12, 30)], "default": 120},
        "supports_occasional": True, "prn_max_times": 1, "prn_min_gap_h": 24, "prn_max_days": 3,
        "scheduled_days_adult": 7, "scheduled_days_child": 5,
        "note": "Do not take with fruit juice (apple / orange / grapefruit) - it lowers absorption. Take with water.",
    },
    "Montelukast": {
        "category": "Asthma / allergic rhinitis", "min_age": 2,
        "max_single_mg": 10, "adult_max_daily_mg": 10, "elderly_max_daily_mg": 10,
        "max_mg_per_kg_day": None, "age_daily_limits": [(6, 4), (15, 5)],
        "scheduled_max_times": 1,
        "dose_spec": {"type": "age_band", "bands": [(6, 4), (15, 5)], "default": 10},
        "course_days": 14, "supports_occasional": False,
        "no_occasional_reason": "Montelukast is a preventer taken regularly at night - it does not relieve a sudden asthma attack.",
        "note": "Take in the evening. Not a rescue inhaler. Report mood or sleep changes to your doctor.",
    },
    "Dextromethorphan": {
        "category": "Dry cough (suppressant)", "min_age": 6,
        "max_single_mg": 30, "adult_max_daily_mg": 120, "elderly_max_daily_mg": 120,
        "max_mg_per_kg_day": None, "age_daily_limits": [(12, 60)],
        "scheduled_max_times": 4, "dose_step_mg": 5,
        "dose_spec": {"type": "age_band", "bands": [(12, 10)], "default": 20},
        "supports_occasional": True, "prn_max_times": 4, "prn_min_gap_h": 6, "prn_max_days": 3,
        "scheduled_days_adult": 5, "scheduled_days_child": 3,
        "note": "For dry cough only. See a doctor if cough lasts more than 7 days. Do not combine with antidepressants (MAOIs).",
    },
    "Ambroxol": {
        "category": "Chesty cough (mucolytic)", "min_age": 2,
        "max_single_mg": 30, "adult_max_daily_mg": 90, "elderly_max_daily_mg": 90,
        "max_mg_per_kg_day": None, "age_daily_limits": [(6, 22.5), (12, 45)],
        "scheduled_max_times": 3, "dose_step_mg": 7.5,
        "dose_spec": {"type": "age_band", "bands": [(6, 7.5), (12, 15)], "default": 30},
        "supports_occasional": True, "prn_max_times": 2, "prn_min_gap_h": 8, "prn_max_days": 3,
        "scheduled_days_adult": 5, "scheduled_days_child": 5,
        "note": "Take after food with plenty of fluids. See a doctor if cough lasts more than a week.",
    },
    # ---------- stomach / digestion ----------
    "Pantoprazole": {
        "category": "Acidity / reflux (PPI)", "min_age": 5,
        "max_single_mg": 40, "adult_max_daily_mg": 40, "elderly_max_daily_mg": 40,
        "max_mg_per_kg_day": None, "scheduled_max_times": 1, "dose_step_mg": 20,
        "dose_spec": {"type": "weight_band", "bands": [(40, 20)], "default": 40},
        "course_days": 14, "supports_occasional": False,
        "no_occasional_reason": "Pantoprazole needs a few days to work fully - it is not for instant, as-needed relief.",
        "note": "Take 30-60 minutes before breakfast. See a doctor if symptoms continue after the course.",
    },
    "Rabeprazole": {
        "category": "Acidity / reflux (PPI)", "min_age": 12,
        "max_single_mg": 20, "adult_max_daily_mg": 20, "elderly_max_daily_mg": 20,
        "max_mg_per_kg_day": None, "scheduled_max_times": 1,
        "dose_spec": {"type": "fixed", "dose": 20},
        "course_days": 14, "supports_occasional": False,
        "no_occasional_reason": "Rabeprazole needs a few days to work fully - it is not for instant, as-needed relief.",
        "note": "Swallow the tablet whole, do not crush. Take before breakfast. See a doctor if symptoms continue.",
    },
    "Famotidine": {
        "category": "Acidity / heartburn (H2 blocker)", "min_age": 1,
        "max_single_mg": 20, "adult_max_daily_mg": 40, "elderly_max_daily_mg": 40,
        "max_mg_per_kg_day": 1.0, "scheduled_max_times": 2,
        "dose_spec": {"type": "weight_band", "bands": [(40, 10)], "default": 20},
        "supports_occasional": True, "prn_max_times": 2, "prn_min_gap_h": 12, "prn_max_days": 3,
        "scheduled_days_adult": 14, "scheduled_days_child": 7,
        "note": "Can be taken 15-60 minutes before a meal that may cause heartburn. Lower dose needed if kidneys are weak.",
    },
    "Domperidone": {
        "category": "Nausea / vomiting", "min_age": 12,
        "max_single_mg": 10, "adult_max_daily_mg": 30, "elderly_max_daily_mg": 30,
        "max_mg_per_kg_day": 0.75, "scheduled_max_times": 3,
        "dose_spec": {"type": "mg_per_kg", "mg_kg": 0.25},
        "supports_occasional": True, "prn_max_times": 3, "prn_min_gap_h": 8, "prn_max_days": 3,
        "scheduled_days_adult": 5, "scheduled_days_child": 3,
        "note": "Take 15-30 minutes before food. Short-term use only (max 1 week) - heart-rhythm risk. Avoid if you have heart disease.",
    },
    "Ondansetron": {
        "category": "Nausea / vomiting", "min_age": 4,
        "max_single_mg": 8, "adult_max_daily_mg": 24, "elderly_max_daily_mg": 16,
        "max_mg_per_kg_day": 0.6, "scheduled_max_times": 3, "dose_step_mg": 2,
        "dose_spec": {"type": "mg_per_kg", "mg_kg": 0.15},
        "supports_occasional": True, "prn_max_times": 3, "prn_min_gap_h": 8, "prn_max_days": 2,
        "scheduled_days_adult": 3, "scheduled_days_child": 2,
        "note": "May cause constipation or headache. Avoid if you have a heart-rhythm problem.",
    },
    "Loperamide": {
        "category": "Loose motions (anti-diarrhoeal)", "min_age": 12,
        "max_single_mg": 4, "adult_max_daily_mg": 8, "elderly_max_daily_mg": 8,
        "max_mg_per_kg_day": None, "scheduled_max_times": 4,
        "dose_spec": {"type": "fixed", "dose": 2},
        "supports_occasional": True, "prn_max_times": 4, "prn_min_gap_h": 4, "prn_max_days": 2,
        "scheduled_days_adult": 2, "scheduled_days_child": 2,
        "note": "Take only after a loose stool. Drink plenty of fluids / ORS. Do not use if there is blood in stool or high fever.",
    },
    # ---------- more antibiotics ----------
    "Metronidazole": {
        "category": "Antibiotic / antiprotozoal", "min_age": 1,
        "max_single_mg": 500, "adult_max_daily_mg": 1500, "elderly_max_daily_mg": 1500,
        "max_mg_per_kg_day": 30, "scheduled_max_times": 3, "dose_step_mg": 50,
        "dose_spec": {"type": "mg_per_kg", "mg_kg": 10},
        "course_days": 7, "supports_occasional": False,
        "no_occasional_reason": "Metronidazole is an antimicrobial - it must be taken as a full course, not 'only when needed'.",
        "note": "Take after food. Do NOT drink alcohol during the course and for 48 hours after. Finish the full course.",
    },
    "Ciprofloxacin": {
        "category": "Antibiotic", "min_age": 18,
        "max_single_mg": 500, "adult_max_daily_mg": 1000, "elderly_max_daily_mg": 1000,
        "max_mg_per_kg_day": 30, "scheduled_max_times": 2,
        "dose_spec": {"type": "fixed", "dose": 500},
        "course_days": 7, "supports_occasional": False,
        "no_occasional_reason": "Ciprofloxacin is an antibiotic - it must be taken as a full course, not 'only when needed'.",
        "note": "Adults only. Stop and call a doctor if you get tendon pain. Keep 2 hours away from antacids, iron and dairy.",
    },
    "Levofloxacin": {
        "category": "Antibiotic", "min_age": 18,
        "max_single_mg": 500, "adult_max_daily_mg": 500, "elderly_max_daily_mg": 500,
        "max_mg_per_kg_day": None, "scheduled_max_times": 1,
        "dose_spec": {"type": "fixed", "dose": 500},
        "course_days": 5, "supports_occasional": False,
        "no_occasional_reason": "Levofloxacin is an antibiotic - it must be taken as a full course, not 'only when needed'.",
        "note": "Adults only. Stop and call a doctor if you get tendon pain. Keep 2 hours away from antacids and iron.",
    },
    "Doxycycline": {
        "category": "Antibiotic", "min_age": 8,
        "max_single_mg": 100, "adult_max_daily_mg": 200, "elderly_max_daily_mg": 200,
        "max_mg_per_kg_day": 4.4, "scheduled_max_times": 2, "dose_step_mg": 25,
        "dose_spec": {"type": "mg_per_kg", "mg_kg": 2.2},
        "course_days": 7, "supports_occasional": False,
        "no_occasional_reason": "Doxycycline is an antibiotic - it must be taken as a full course, not 'only when needed'.",
        "note": "Swallow with a full glass of water and stay upright. Avoid strong sunlight. Not for pregnancy or children under 8.",
    },
    "Cefuroxime": {
        "category": "Antibiotic", "min_age": 2,
        "max_single_mg": 500, "adult_max_daily_mg": 1000, "elderly_max_daily_mg": 1000,
        "max_mg_per_kg_day": 30, "scheduled_max_times": 2, "dose_step_mg": 125,
        "dose_spec": {"type": "mg_per_kg", "mg_kg": 15},
        "course_days": 7, "supports_occasional": False,
        "no_occasional_reason": "Cefuroxime is an antibiotic - it must be taken as a full course, not 'only when needed'.",
        "note": "Take after food for better absorption. Finish the full course. Tell your doctor about any penicillin allergy.",
    },
}

# ---------------------------------------------------------------
# Custom medicines: anything you add through the app (or by editing custom_drugs.json)
# is merged into DRUGS on import, so you are not limited to the built-in 30.
# ---------------------------------------------------------------
import json
from pathlib import Path

CUSTOM_DRUGS_FILE = Path(__file__).parent / "custom_drugs.json"


def _from_json(entry: dict) -> dict:
    """JSON has no tuples - convert the list-of-lists fields back."""
    c = dict(entry)
    c.pop("name", None)
    if "dose_spec" in c and "bands" in c["dose_spec"]:
        c["dose_spec"] = {**c["dose_spec"], "bands": [tuple(b) for b in c["dose_spec"]["bands"]]}
    if "age_daily_limits" in c:
        c["age_daily_limits"] = [tuple(b) for b in c["age_daily_limits"]]
    if "times_if_dose_ge" in c:
        c["times_if_dose_ge"] = tuple(c["times_if_dose_ge"])
    return c


def load_custom_drugs() -> list[str]:
    """Merge custom_drugs.json into DRUGS. Returns the names that were added."""
    if not CUSTOM_DRUGS_FILE.exists():
        return []
    entries = json.loads(CUSTOM_DRUGS_FILE.read_text(encoding="utf-8") or "[]")
    added = []
    for e in entries:
        if e["name"] not in DRUGS:
            DRUGS[e["name"]] = _from_json(e)
            added.append(e["name"])
    return added


def save_custom_drug(name: str, entry: dict) -> None:
    """Append / replace one medicine in custom_drugs.json (call build_dataset.py + train_model.py afterwards)."""
    if name in DRUGS and name not in CUSTOM_NAMES:
        raise ValueError(f"'{name}' is a built-in medicine and cannot be overwritten.")
    previous = DRUGS.get(name)
    DRUGS[name] = _from_json(entry)                  # check the entry before writing it to disk
    try:
        validate_drugs()
    except AssertionError:
        if previous is None:
            del DRUGS[name]
        else:
            DRUGS[name] = previous
        raise
    entries = json.loads(CUSTOM_DRUGS_FILE.read_text(encoding="utf-8")) if CUSTOM_DRUGS_FILE.exists() else []
    entries = [e for e in entries if e["name"] != name] + [{"name": name, **entry}]
    CUSTOM_DRUGS_FILE.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")


def delete_custom_drug(name: str) -> None:
    entries = json.loads(CUSTOM_DRUGS_FILE.read_text(encoding="utf-8")) if CUSTOM_DRUGS_FILE.exists() else []
    CUSTOM_DRUGS_FILE.write_text(json.dumps([e for e in entries if e["name"] != name], indent=2), encoding="utf-8")


CUSTOM_NAMES = load_custom_drugs()

ORIGINAL_DRUGS = ["Paracetamol", "Ibuprofen", "Amoxicillin"]
NEW_DRUGS = [d for d in DRUGS if d not in ORIGINAL_DRUGS]
USAGE_TYPES = ["Daily", "Occasional"]
DRUG_NOTES = {d: c["note"] for d, c in DRUGS.items()}   # kept for backwards compatibility


def synthetic_dose(drug: str, age: float, weight_kg: float, rng: np.random.Generator) -> float:
    """
    Single-dose generator for the NEW drugs (the original CSV only had 3 drugs).
    Same style as the original data: mg/kg x weight with a little noise, capped at the max single dose.
    """
    noise = rng.uniform(0.93, 1.0)      # never above the mg/kg label dose
    if drug == "Cetirizine":          # fixed dose by age band
        dose = 2.5 if age < 6 else 5 if age < 12 else 10
    elif drug == "Omeprazole":        # fixed dose by weight band
        dose = 5 if weight_kg < 10 else 10 if weight_kg < 20 else 20
    elif drug == "Diclofenac":        # ~1 mg/kg, max 50 mg
        dose = min(50, 1.0 * weight_kg * noise)
    elif drug == "Azithromycin":      # 10 mg/kg once daily, max 500 mg
        dose = min(500, 10.0 * weight_kg * noise)
    elif drug == "Cefixime":          # 4 mg/kg twice daily, max 200 mg
        dose = min(200, 4.0 * weight_kg * noise)
    elif "dose_spec" in DRUGS[drug]:  # data-driven generator used by the 22 later medicines
        spec = DRUGS[drug]["dose_spec"]
        if spec["type"] == "fixed":
            dose = spec["dose"]
        elif spec["type"] == "mg_per_kg":
            dose = spec["mg_kg"] * weight_kg * noise
        elif spec["type"] in ("age_band", "weight_band"):
            value = age if spec["type"] == "age_band" else weight_kg
            dose = spec["default"]
            for below, band_dose in spec["bands"]:
                if value < below:
                    dose = band_dose
                    break
        else:
            raise ValueError(f"Unknown dose_spec type for {drug}")
        dose = min(dose, DRUGS[drug]["max_single_mg"], max_daily_mg(drug, age, weight_kg))
    else:
        raise ValueError(f"No synthetic generator for {drug}")
    return round(float(dose), 1)


# ---------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------
def compute_bmi(weight_kg: float, height_cm: float) -> float:
    height_m = height_cm / 100
    return round(weight_kg / (height_m ** 2), 2)


def bmi_category(bmi: float) -> str:
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25:
        return "Normal"
    if bmi < 30:
        return "Overweight"
    return "Obese"


def max_daily_mg(drug: str, age: float, weight_kg: float) -> float:
    """Hard daily limit = min(adult / elderly limit, age cap, mg/kg limit)."""
    c = DRUGS[drug]
    limit = c["elderly_max_daily_mg"] if age >= 65 else c["adult_max_daily_mg"]
    for age_below, cap in c.get("age_daily_limits", []):
        if age < age_below:
            limit = min(limit, cap)
    if c["max_mg_per_kg_day"]:
        limit = min(limit, c["max_mg_per_kg_day"] * weight_kg)
    return round(limit, 1)


def times_per_day(drug: str, usage: str, dose_mg: float, age: float, weight_kg: float) -> int:
    """
    Daily      -> how many scheduled doses per day
    Occasional -> maximum doses allowed in 24 h
    The number is lowered if dose x times would cross the daily limit.
    """
    c = DRUGS[drug]
    if usage == "Occasional":
        preferred = c["prn_max_times"]
    elif "times_if_dose_ge" in c and dose_mg >= c["times_if_dose_ge"][0]:
        preferred = c["times_if_dose_ge"][1]        # e.g. 875 mg q12h instead of 500 mg q8h
    else:
        preferred = c["scheduled_max_times"]

    allowed_by_limit = math.floor(max_daily_mg(drug, age, weight_kg) / max(dose_mg, 1e-9))
    return int(max(1, min(preferred, allowed_by_limit)))


def interval_hours(drug: str, usage: str, times: int) -> float:
    """Daily -> gap between doses. Occasional -> MINIMUM gap between doses."""
    if usage == "Occasional":
        return float(DRUGS[drug]["prn_min_gap_h"])
    return round(24 / times, 1)


def course_days(drug: str, usage: str, age: float) -> int:
    """Daily -> duration. Occasional -> max continuous days before seeing a doctor."""
    c = DRUGS[drug]
    if "course_days" in c:
        return c["course_days"]
    if usage == "Occasional":
        return c["prn_max_days"]
    return c["scheduled_days_child"] if age < 12 else c["scheduled_days_adult"]


def clock_times(first_dose: str, times: int, interval_h: float) -> list[str]:
    """['08:00', '16:00', '00:00 (+1 day)'] starting from first_dose 'HH:MM'."""
    start = datetime.strptime(first_dose, "%H:%M")
    out = []
    for k in range(times):
        t = start + timedelta(hours=interval_h * k)
        label = t.strftime("%H:%M")
        if t.day > start.day:
            label += " (+1 day)"
        out.append(label)
    return out


# ---------------------------------------------------------------
# Build the schedule dataset from the original single-dose dataset
# ---------------------------------------------------------------
def expand_with_new_drugs(df: pd.DataFrame, seed: int = 42, n_per_drug: int = 1300) -> pd.DataFrame:
    """
    Original CSV has 3 drugs. For every NEW drug we re-use `n_per_drug` randomly chosen patients
    (same Patient_ID -> split by patient later) and generate a synthetic single dose for them.
    """
    base = df.copy().reset_index(drop=True)
    base.insert(0, "Patient_ID", base.index + 1)
    base["Dose_Source"] = "original"

    rng = np.random.default_rng(seed)
    parts = [base]
    for drug in NEW_DRUGS:
        min_age = DRUGS[drug].get("min_age", 0)
        eligible = np.flatnonzero(base["Age"].to_numpy() >= min_age)   # skip patients below the minimum age
        pick = rng.choice(eligible, size=min(n_per_drug, len(eligible)), replace=False)
        part = base.iloc[pick].copy()
        part["Drug"] = drug
        part["Dose_mg"] = [synthetic_dose(drug, a, w, rng) for a, w in zip(part["Age"], part["Weight_kg"])]
        part["Dose_Source"] = "synthetic"
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def build_schedule_dataset(df: pd.DataFrame, include_new_drugs: bool = True) -> pd.DataFrame:
    """
    Input : original dataset  (Age, Gender, Height_cm, Weight_kg, BMI, Drug, Dose_mg)
    Output: one row per (patient, drug, usage type):
        Patient_ID, Age, Gender, Height_cm, Weight_kg, BMI, Drug, Usage_Type,
        Dose_mg          mg per intake
        Times_Per_Day    Daily: scheduled doses | Occasional: max doses in 24 h
        Interval_Hours   Daily: gap | Occasional: minimum gap
        Daily_Total_mg   Dose_mg x Times_Per_Day
        Max_Daily_mg     safety limit for this patient
        Course_Days      Daily: duration | Occasional: max continuous days
        Dose_Source      original / synthetic (new drugs)
    Antibiotics and Omeprazole have only "Daily" rows (course-based, not as-needed).
    """
    if include_new_drugs:
        base = expand_with_new_drugs(df)
    else:
        base = df.copy().reset_index(drop=True)
        base.insert(0, "Patient_ID", base.index + 1)
        base["Dose_Source"] = "original"

    rows = []
    for usage in USAGE_TYPES:
        part = base.copy()
        if usage == "Occasional":
            part = part[part["Drug"].map(lambda d: DRUGS[d]["supports_occasional"])]
        part["Usage_Type"] = usage
        rows.append(part)
    out = pd.concat(rows, ignore_index=True)

    out["Times_Per_Day"] = [
        times_per_day(r.Drug, r.Usage_Type, r.Dose_mg, r.Age, r.Weight_kg) for r in out.itertuples()
    ]
    out["Interval_Hours"] = [
        interval_hours(r.Drug, r.Usage_Type, r.Times_Per_Day) for r in out.itertuples()
    ]
    out["Daily_Total_mg"] = (out["Dose_mg"] * out["Times_Per_Day"]).round(1)
    out["Max_Daily_mg"] = [max_daily_mg(r.Drug, r.Age, r.Weight_kg) for r in out.itertuples()]
    out["Course_Days"] = [course_days(r.Drug, r.Usage_Type, r.Age) for r in out.itertuples()]

    cols = ["Patient_ID", "Age", "Gender", "Height_cm", "Weight_kg", "BMI", "Drug", "Usage_Type",
            "Dose_mg", "Times_Per_Day", "Interval_Hours", "Daily_Total_mg", "Max_Daily_mg",
            "Course_Days", "Dose_Source"]
    out = out[cols].sort_values(["Patient_ID", "Drug", "Usage_Type"]).reset_index(drop=True)
    return out


def dose_choices(drug: str) -> list[float]:
    """Allowed single doses for band / fixed drugs (empty list = continuous mg/kg drug)."""
    spec = DRUGS[drug].get("dose_spec")
    if not spec or spec["type"] == "mg_per_kg":
        return []
    if spec["type"] == "fixed":
        return [float(spec["dose"])]
    return sorted({float(d) for _, d in spec["bands"]} | {float(spec["default"])})


def validate_drugs() -> None:
    """Fail early if a DRUGS entry is missing a key the rest of the code needs."""
    base = {"category", "max_single_mg", "adult_max_daily_mg", "elderly_max_daily_mg", "max_mg_per_kg_day",
            "scheduled_max_times", "supports_occasional", "note"}
    for name, c in DRUGS.items():
        missing = base - set(c)
        assert not missing, f"{name}: missing {sorted(missing)}"
        if c["supports_occasional"]:
            assert {"prn_max_times", "prn_min_gap_h", "prn_max_days"} <= set(c), f"{name}: PRN keys missing"
            assert "course_days" in c or {"scheduled_days_adult", "scheduled_days_child"} <= set(c), f"{name}: days missing"
        else:
            assert "no_occasional_reason" in c and "course_days" in c, f"{name}: course keys missing"
        assert c["max_single_mg"] <= c["adult_max_daily_mg"], f"{name}: single dose above daily limit"
        if name not in ORIGINAL_DRUGS and name not in ("Cetirizine", "Omeprazole", "Diclofenac", "Azithromycin", "Cefixime"):
            assert "dose_spec" in c, f"{name}: dose_spec missing"


# ---------------------------------------------------------------
# Safety layer (applied AFTER the ML prediction)
# ---------------------------------------------------------------
def apply_safety_limits(drug, usage, age, weight_kg, dose_mg, times):
    """Returns (usage, dose_mg, times, notes[list])."""
    c = DRUGS[drug]
    notes = []

    if usage == "Occasional" and not c["supports_occasional"]:
        usage = "Daily"
        notes.append(c["no_occasional_reason"] + " Showing the regular schedule instead.")

    choices = dose_choices(drug)
    if choices:                                      # band-type drugs: snap to a real strength (e.g. 4 / 5 / 10 mg)
        dose_mg = min(choices, key=lambda x: abs(x - dose_mg))

    step = c.get("dose_step_mg")
    if step and not choices:                         # practical tablet / measure
        dose_mg = max(step, round(dose_mg / step) * step)

    if dose_mg > c["max_single_mg"]:
        dose_mg = c["max_single_mg"]
        notes.append(f"Single dose capped at {c['max_single_mg']} mg.")

    if usage == "Occasional" and times > c["prn_max_times"]:
        times = c["prn_max_times"]
        notes.append(f"Occasional use limited to {times} doses in 24 h.")

    limit = max_daily_mg(drug, age, weight_kg)
    if dose_mg * times > limit:
        new_times = max(1, math.floor(limit / dose_mg))
        if dose_mg * new_times > limit:
            dose_mg = limit
        times = new_times
        notes.append(f"Adjusted to stay under the daily limit of {limit:.0f} mg.")

    return usage, round(float(dose_mg), 1), int(times), notes


def general_notes(drug: str, age: float) -> list[str]:
    notes = [DRUGS[drug]["note"]]
    min_age = DRUGS[drug].get("min_age")
    if min_age and age < min_age:
        notes.insert(0, f"⚠️ {drug} is not recommended below {min_age} years of age - ask a doctor before giving it.")
    if age < 12:
        notes.append("Child: dosing depends on weight - confirm with a paediatrician.")
    if age >= 65:
        notes.append("Age 65+: lower daily limit is applied - check with your doctor.")
    return notes


# ---------------------------------------------------------------
# Main entry point used by the app
# ---------------------------------------------------------------
FEATURES = ["Age", "Gender", "Height_cm", "Weight_kg", "BMI", "Drug", "Usage_Type"]


def recommend(bundle: dict, patients: pd.DataFrame) -> pd.DataFrame:
    """
    bundle   : {"dose_model": pipeline, "freq_model": pipeline}
    patients : Age, Gender, Height_cm, Weight_kg, Drug  (+ optional BMI, Usage_Type)
    """
    p = patients.copy().reset_index(drop=True)
    if "BMI" not in p.columns:
        p["BMI"] = [compute_bmi(w, h) for w, h in zip(p["Weight_kg"], p["Height_cm"])]
    if "Usage_Type" not in p.columns:
        p["Usage_Type"] = "Daily"

    X = p[FEATURES]
    raw_dose = bundle["dose_model"].predict(X)
    raw_times = bundle["freq_model"].predict(X)

    results = []
    for i, r in p.iterrows():
        usage, dose, times, notes = apply_safety_limits(
            r["Drug"], r["Usage_Type"], r["Age"], r["Weight_kg"], float(raw_dose[i]), int(raw_times[i])
        )
        results.append({
            "Usage_Type": usage,
            "Dose_mg": dose,
            "Times_Per_Day": times,
            "Interval_Hours": interval_hours(r["Drug"], usage, times),
            "Daily_Total_mg": round(dose * times, 1),
            "Max_Daily_mg": max_daily_mg(r["Drug"], r["Age"], r["Weight_kg"]),
            "Course_Days": course_days(r["Drug"], usage, r["Age"]),
            "Notes": " | ".join(notes + general_notes(r["Drug"], r["Age"])),
        })
    res = pd.DataFrame(results)
    return pd.concat([p.drop(columns=["Usage_Type"]), res], axis=1)


validate_drugs()
