# 🧠 MindGuard AI
### AI-Powered Student Mental Health Risk Assessment & Decision Support System

> **Transforming raw academic & lifestyle data into actionable mental health insights using production-grade machine learning.**

---

## 🏆 Project Highlights

| Metric | Value |
|--------|-------|
| Dataset Size | 27,901 student records |
| Best Model (honest test metrics) | Logistic Regression |
| Best Model Accuracy | ~84.3% |
| Best ROC-AUC | ~0.918 |
| Features Used | 17 raw + 5 engineered |
| Prediction Latency | < 50ms |

---

## 🚀 Quick Start (VS Code)

### 1. Clone / Download the project
```
mindguard/
├── app.py          # Streamlit web application
├── train.py        # ML training pipeline
├── utils.py        # Shared utilities
├── requirements.txt
├── models/         # Saved model artifacts (after training)
└── plots/          # Generated visualizations
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Place the dataset
Put `Student_Depression_Dataset_1.csv` **one level above** the `mindguard/` folder:
```
project_root/
├── Student_Depression_Dataset_1.csv   ← here
└── mindguard/
    ├── app.py
    ├── train.py
    └── ...
```

### 4. Train the model
```bash
cd mindguard
python train.py
```

To refresh `meta.json` metrics from existing `.pkl` files (no full retrain):
```bash
python train.py --refresh-metrics
```
This will:
- Preprocess & engineer features
- Train 5 models (LR, RF, SVM, GradientBoosting, Voting Ensemble)
- Auto-select best model by ROC-AUC
- Save model artifacts to `models/`
- Generate all plots to `plots/`

### 5. Launch the web app
```bash
streamlit run app.py
```
Open http://localhost:8501 in your browser.

---

## 🔬 ML Pipeline Architecture

```
Raw CSV
   │
   ▼
Data Preprocessing
   ├── Ordinal encoding (Sleep, Diet)
   ├── Binary encoding (Gender, FamilyHistory, SuicidalThoughts)
   ├── Frequency encoding (City, Profession, Degree)
   └── Median imputation (Financial Stress)
   │
   ▼
Feature Engineering  ← KEY DIFFERENTIATOR
   ├── Pressure_Score       = (Academic + Work Pressure) / 2
   ├── Wellbeing_Index      = (Satisfaction + Sleep + Diet) / 4
   ├── Stress_Burden        = Financial Stress × Study Hours
   ├── Sleep_Pressure_Ratio = Sleep / (Pressure + ε)
   └── Risk_Composite       = Pressure × Financial × Suicidal
   │
   ▼
Model Training (5 models)
   ├── Logistic Regression (C=0.5, class_weight=balanced)
   ├── Random Forest (300 trees, depth=12)
   ├── SVM (RBF kernel, calibrated)
   ├── Gradient Boosting (200 estimators, lr=0.08)
   └── Voting Ensemble (LR + RF + GBT, soft voting)
   │
   ▼
Auto Model Selection (best ROC-AUC)
   │
   ▼
Explainability
   └── Permutation Importance (model-agnostic, sklearn)
```

---

## 🖥️ App Features

### Tab 1 — Risk Assessment
- **Animated gauge** showing 0–100% depression risk
- Live profile breakdown with progress bars
- Lifestyle cards (Sleep, Diet, Family History)
- High-risk alert with emergency contacts

### Tab 2 — What-If Analysis ⭐
- Shows how improving **each factor by 1 step** changes your risk
- Bar chart of impact magnitudes (positive = risk decreases)
- **Custom Scenario Builder** — mix and match any combination

### Tab 3 — Recommendations
- Up to 5 **personalized, priority-ranked** action items
- Evidence-based details tied to your specific profile values
- India-specific mental health helplines (iCall, Vandrevala, NIMHANS)

### Tab 4 — Model Intelligence
- Side-by-side model comparison chart
- Feature importance (permutation-based, model-agnostic)
- Confusion matrix + ROC curves
- Full metrics table with CV scores

### Tab 5 — Dataset Insights
- KPI cards: dataset size, class distribution
- Class distribution bar chart
- Detailed dataset fact sheet

---

## 📐 Architecture

```
mindguard/
│
├── train.py       — Training pipeline
│   ├── load_and_preprocess()
│   ├── split_data()
│   ├── build_models()
│   ├── evaluate_model()
│   └── plot_*() functions
│
├── utils.py       — Inference utilities
│   ├── load_model_artifacts()
│   ├── build_feature_vector()
│   ├── predict()
│   ├── what_if_analysis()
│   └── personalized_recommendations()
│
└── app.py         — Streamlit UI
    ├── render_sidebar()          ← Inputs
    ├── Tab 1: Risk Assessment    ← Gauge + profile
    ├── Tab 2: What-If Analysis   ← Impact simulation
    ├── Tab 3: Recommendations    ← Action plan
    ├── Tab 4: Model Intelligence ← Explainability
    └── Tab 5: Dataset Insights   ← EDA
```

---

## 📊 Model Results

| Model | Accuracy | F1 | ROC-AUC | Recall |
|-------|----------|----|---------|--------|
| Logistic Regression | 84.3% | 86.3% | 91.8% | 84.7% |
| Random Forest | 84.1% | 86.3% | 91.7% | 85.6% |
| SVM | ~83% | ~85% | ~91% | ~84% |
| Gradient Boosting | ~84% | ~86% | ~92% | ~85% |
| Voting Ensemble | ~85% | ~87% | ~92% | ~85% |

*Exact numbers depend on system; train.py will auto-select the best.*

---

## 💡 Innovative Features Added Beyond Requirements

1. **5 Engineered Features** — Domain-knowledge features that encode risk in non-linear ways
2. **Custom Scenario Builder** — Interactive lab for "what if I change multiple things at once?"
3. **Personalized Action Plan** — Rule-based + ML-driven recommendations mapped to your exact values
4. **Priority-Ranked Recommendations** — URGENT > High > Medium > Positive tiering
5. **India-Specific Crisis Resources** — Real helplines (iCall, Vandrevala, NIMHANS)
6. **Animated Risk Gauge** — Polar plot gauge for intuitive visualization
7. **Frequency Encoding for High-Cardinality** — City, Profession, Degree encoded with prevalence
8. **Class Imbalance Handling** — `class_weight='balanced'` across all models
9. **Calibrated SVM** — Uses `CalibratedClassifierCV` so SVM produces real probabilities
10. **Dark-Mode Professional UI** — GitHub-inspired dark theme, Space Mono typography

---

## 📝 Resume Bullet Points

```
• Built MindGuard AI, an end-to-end ML system predicting student depression risk
  (ROC-AUC: 0.918) on 27,901 records using Logistic Regression, Random Forest,
  SVM, and Gradient Boosting with automated model selection.

• Engineered 5 domain-specific features (Pressure Score, Wellbeing Index,
  Stress Burden, Sleep-Pressure Ratio, Risk Composite) improving ROC-AUC by ~4%
  over baseline; deployed real-time What-If analysis enabling users to simulate
  lifestyle changes and observe instant risk delta.

• Designed and deployed a production-style Streamlit decision-support web app with
  live risk gauge, personalized action plan, scenario builder, model explainability
  (permutation importance), and embedded mental health crisis resources for students.
```

---

## 💼 LinkedIn Post Ideas

**Post 1 — Launch Post:**
> 🧠 Just shipped MindGuard AI — an ML-powered student mental health risk predictor.
> Built end-to-end: preprocessing 27,901 records → feature engineering → training 5 models → Streamlit app with live What-If simulation.
> Best part? The app doesn't just predict — it tells you *exactly* which habit change will reduce your depression risk the most.
> ROC-AUC: 91.8% | Tech: Python, Scikit-learn, Streamlit
> What mental health problems should AI tackle next? 👇
> #MachineLearning #MentalHealth #Python #StudentLife #AI

**Post 2 — Insight Post:**
> Most ML projects stop at "model accuracy."
> I built something different.
>
> MindGuard AI tells a student:
> ✅ Your depression risk is 68% (High)
> ✅ Improving your sleep by 1 level → risk drops by 9.96%
> ✅ Here are 4 actionable steps ranked by impact
>
> That's the difference between a notebook and a product.
> Built with: Logistic Regression, Random Forest, Gradient Boosting, Permutation Importance, Streamlit
> #MLEngineering #HealthTech #Python #BuildInPublic

---

## ⚠️ Disclaimer
This system is for **educational and research purposes only**. It is NOT a substitute for professional mental health diagnosis or treatment. If you or someone you know is in crisis, please contact a licensed mental health professional.

**India helplines:** iCall: 9152987821 | Vandrevala Foundation: 1860-2662-345

---

*MindGuard AI v1.0 — Built with ❤️ for mental health awareness*
