

import json
import os
import numpy as np
import pandas as pd
import joblib

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
DATASET_FILENAME = "Student_Depression_Dataset_1.csv"


def resolve_dataset_path() -> str:
    """Find dataset in mindguard/ or project root."""
    for root in (BASE_DIR, os.path.dirname(BASE_DIR)):
        path = os.path.join(root, DATASET_FILENAME)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        f"Could not find {DATASET_FILENAME}. Place it in mindguard/ or the project root."
    )

# ── Risk thresholds ──
RISK_LEVELS = {
    "Low":    (0.00, 0.35),
    "Medium": (0.35, 0.65),
    "High":   (0.65, 1.01),
}

RISK_COLORS = {
    "Low":    "#3FB950",
    "Medium": "#E3B341",
    "High":   "#F78166",
}

RISK_ICONS = {
    "Low":    "🟢",
    "Medium": "🟡",
    "High":   "🔴",
}


def load_model_artifacts():
    model        = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
    feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
    with open(os.path.join(MODEL_DIR, "meta.json")) as f:
        meta = json.load(f)
    return model, feature_names, meta


def get_risk_level(prob: float) -> str:
    for level, (lo, hi) in RISK_LEVELS.items():
        if lo <= prob < hi:
            return level
    return "High"


def build_feature_vector(inputs: dict, feature_names: list, meta: dict) -> np.ndarray:
    """
    Convert user-friendly inputs dict → model feature vector.
    Mirrors preprocessing in train.py exactly.
    """
    sleep_map = meta["sleep_map"]
    diet_map  = meta["diet_map"]

    sleep_enc = sleep_map.get(inputs.get("Sleep Duration", "7-8 hours"), 3)
    diet_enc  = diet_map.get(inputs.get("Dietary Habits", "Moderate"), 2)
    gender    = 1 if inputs.get("Gender", "Male") == "Male" else 0
    fam_hist  = 1 if inputs.get("Family History of Mental Illness", "No") == "Yes" else 0
    suicidal  = 1 if inputs.get("Have you ever had suicidal thoughts ?", "No") == "Yes" else 0

    acad_p   = float(inputs.get("Academic Pressure", 3))
    cgpa     = float(inputs.get("CGPA", 7.5))
    study_s  = float(inputs.get("Study Satisfaction", 3))
    wsh      = float(inputs.get("Work/Study Hours", 6))
    fin_s    = float(inputs.get("Financial Stress", 2))
    age      = float(inputs.get("Age", 22))

    # Frequency-encoded columns: use median frequency proxy (0.01 = rare)
    city_freq = float(inputs.get("City_freq", 0.02))
    prof_freq = float(inputs.get("Profession_freq", 0.5))
    deg_freq  = float(inputs.get("Degree_freq", 0.08))

    # Engineered features
    pressure_score       = acad_p
    wellbeing_index      = (study_s + sleep_enc + diet_enc) / 3
    stress_burden        = fin_s * wsh
    sleep_pressure_ratio = sleep_enc / (pressure_score + 1e-5)
    risk_composite       = (pressure_score * fin_s * suicidal) + 1

    row = {
        "Gender":                               gender,
        "Age":                                  age,
        "City":                                 city_freq,
        "Profession":                           prof_freq,
        "Academic Pressure":                    acad_p,
        "CGPA":                                 cgpa,
        "Study Satisfaction":                   study_s,
        "Sleep Duration":                       sleep_enc,
        "Dietary Habits":                       diet_enc,
        "Degree":                               deg_freq,
        "Have you ever had suicidal thoughts ?":suicidal,
        "Work/Study Hours":                     wsh,
        "Financial Stress":                     fin_s,
        "Family History of Mental Illness":     fam_hist,
        "Pressure_Score":                       pressure_score,
        "Wellbeing_Index":                      wellbeing_index,
        "Stress_Burden":                        stress_burden,
        "Sleep_Pressure_Ratio":                 sleep_pressure_ratio,
        "Risk_Composite":                       risk_composite,
    }

    df_row = pd.DataFrame([row])[feature_names]
    return df_row  # return DataFrame to preserve feature names for sklearn


def predict(inputs: dict, model, feature_names: list, meta: dict):
    X   = build_feature_vector(inputs, feature_names, meta)
    prob = model.predict_proba(X)[0][1]
    level = get_risk_level(prob)
    return {
        "probability": float(round(prob, 4)),
        "risk_level":  level,
        "color":       RISK_COLORS[level],
        "icon":        RISK_ICONS[level],
    }


def what_if_analysis(base_inputs: dict, model, feature_names: list, meta: dict):
    """
    For each numeric/ordinal feature, test ±1 change and report delta in risk %.
    """
    base_result = predict(base_inputs, model, feature_names, meta)
    base_prob   = base_result["probability"]

    numeric_features = {
        "Academic Pressure":  (1, 5, -1),   # (min, max, direction_for_improvement)
        "Sleep Duration":     (1, 4,  1),
        "Dietary Habits":     (1, 3,  1),
        "Financial Stress":   (1, 5, -1),
        "Work/Study Hours":   (1, 14, -1),
        "Study Satisfaction": (1, 5,  1),
    }

    impacts = {}
    for feat, (lo, hi, improve_dir) in numeric_features.items():
        mod_inputs = base_inputs.copy()

        # Try improving by 1 step
        if feat == "Sleep Duration":
            order = ["Less than 5 hours","5-6 hours","7-8 hours","More than 8 hours"]
            cur_idx = order.index(base_inputs.get(feat, "7-8 hours"))
            new_idx = min(cur_idx + 1, len(order) - 1)
            mod_inputs[feat] = order[new_idx]
        elif feat == "Dietary Habits":
            order = ["Unhealthy", "Moderate", "Healthy"]
            cur = base_inputs.get(feat, "Moderate")
            cur_idx = order.index(cur) if cur in order else 1
            new_idx = min(cur_idx + 1, len(order) - 1)
            mod_inputs[feat] = order[new_idx]
        else:
            cur_val = float(base_inputs.get(feat, (lo + hi) / 2))
            if improve_dir == -1:
                new_val = max(lo, cur_val - 1)
            else:
                new_val = min(hi, cur_val + 1)
            mod_inputs[feat] = new_val

        new_prob  = predict(mod_inputs, model, feature_names, meta)["probability"]
        delta     = base_prob - new_prob   # positive = risk went DOWN
        impacts[feat] = round(delta * 100, 2)

    return impacts


def personalized_recommendations(result: dict, inputs: dict) -> list:
    """Generate actionable, data-driven recommendations."""
    prob  = result["probability"]
    level = result["risk_level"]
    recs  = []

    sleep = inputs.get("Sleep Duration", "7-8 hours")
    diet  = inputs.get("Dietary Habits", "Moderate")
    acad  = float(inputs.get("Academic Pressure", 3))
    work  = float(inputs.get("Work Pressure", 0))
    fin   = float(inputs.get("Financial Stress", 2))
    suic  = inputs.get("Have you ever had suicidal thoughts ?", "No")
    hours = float(inputs.get("Work/Study Hours", 6))
    sat   = float(inputs.get("Study Satisfaction", 3))
    job_s = float(inputs.get("Job Satisfaction", 3))

    # 1. Urgent Crisis Support
    if suic == "Yes":
        recs.append({
            "priority": "URGENT",
            "icon": "🆘",
            "title": "Seek Professional Support Immediately",
            "detail": "You mentioned experiencing suicidal thoughts. Please reach out to iCall (India): 9152987821 or Vandrevala Foundation: 1860-2662-345 (24/7). You are not alone and help is available."
        })

    # 2. High Depression Risk (Disease-specific)
    if level == "High":
        recs.append({
            "priority": "High",
            "icon": "🩺",
            "title": "Proactive Mental Health Consultation",
            "detail": "Your assessment shows elevated risk indicators for depression. We strongly advise reaching out to a mental health professional (counsellor or therapist) for an expert evaluation and supportive coping guidance."
        })

    # 3. Academic Pressure (Students)
    if acad >= 4:
        recs.append({
            "priority": "High",
            "icon": "📚",
            "title": "Manage Academic Stress",
            "detail": "High academic pressure is heavily contributing to your risk. Practice structured time management (like the Pomodoro technique), set clear boundaries between study and rest, and speak with a counsellor or advisor."
        })

    # 4. Workplace Pressure (Workers)
    if work >= 4:
        recs.append({
            "priority": "High",
            "icon": "💼",
            "title": "Address Workplace Overload",
            "detail": "Severe work pressure is a key driver of burnout and depression. Focus on setting strict end-of-day boundaries, delegating tasks where possible, and discussing workload adjustments with your manager."
        })

    # 5. Sleep Hygiene
    if sleep in ["Less than 5 hours", "5-6 hours"]:
        recs.append({
            "priority": "High",
            "icon": "😴",
            "title": "Optimize Sleep Hygiene",
            "detail": "Sleeping under 6 hours raises depression risk by over 20%. Aim for 7-8 hours. Establish a soothing, screen-free routine 1 hour before sleeping, and keep a consistent wake-up time."
        })

    # 6. Financial Stress
    if fin >= 4:
        recs.append({
            "priority": "High",
            "icon": "💸",
            "title": "Manage Financial Stressors",
            "detail": "Financial anxiety is significantly elevating your stress levels. Look into student scholarships, financial aid programs (such as NSP), budgeting apps, or campus/work assistance plans."
        })

    # 7. Study Satisfaction (Students)
    if sat <= 2:
        recs.append({
            "priority": "Medium",
            "icon": "🎯",
            "title": "Reconnect with Academic Goals",
            "detail": "Low study satisfaction can lead to deep demotivation. Try talking to a mentor to realign your academic goals, exploring new subject electives, or joining student groups to find community."
        })

    # 8. Job Satisfaction (Workers)
    if job_s > 0 and job_s <= 2:
        recs.append({
            "priority": "Medium",
            "icon": "🚀",
            "title": "Address Job Dissatisfaction",
            "detail": "Low career satisfaction strongly correlates with depressive symptoms. Consider talking to your manager about shifting responsibilities, seeking new learning projects, or exploring alternative career alignments."
        })

    # 9. Overwork Hours
    if hours >= 10:
        recs.append({
            "priority": "Medium",
            "icon": "⏰",
            "title": "Enforce Rest Hours",
            "detail": f"You are active for {hours:.0f} hours a day, exceeding healthy limits. Ensure you take at least 1 hour of complete leisure/rest daily and designate one day per week for full recovery."
        })

    # 10. Dietary Habits
    if diet == "Unhealthy":
        recs.append({
            "priority": "Medium",
            "icon": "🥗",
            "title": "Improve Nutritional Balance",
            "detail": "Poor nutrition directly impairs gut health and neurotransmitter synthesis (like serotonin). Try adding more whole foods, staying hydrated, and reducing highly processed foods."
        })

    # 11. Medium Depression Risk (Disease-specific)
    if level == "Medium":
        recs.append({
            "priority": "Medium",
            "icon": "🧠",
            "title": "Build Preventive Resilience",
            "detail": "Your assessment indicates moderate risk indicators. We suggest establishing healthy daily routines, practicing daily mindfulness or journaling, and checking in regularly with a trusted friend or mentor."
        })

    # 12. Optimal Baseline
    if level == "Low" and not recs:
        recs.append({
            "priority": "Positive",
            "icon": "🌟",
            "title": "Maintain Your Healthy Balance",
            "detail": "Your mental health indicators are highly positive! Continue practicing your healthy sleep, work, and lifestyle habits, and perform regular monthly checks to maintain this strong foundation."
        })

    return recs[:5]  # Top 5 recommendations
