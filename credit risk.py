import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt  # pyright: ignore[reportMissingModuleSource]
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")


# 1. SAFE DATA LOADING & PRE-PROCESSING

def load_credit_data():
    matches = (
        glob.glob("/kaggle/input/**/*credit_risk*.csv", recursive=True)
        + glob.glob("/kaggle/input/**/*.csv", recursive=True)
        + glob.glob("./*credit_risk*.csv")
        + glob.glob("./*.csv")
    )
    # Exclude any output CSVs we might generate ourselves
    matches = [m for m in matches if "metrics_summary" not in m]

    if matches:
        path = matches[0]
        data = pd.read_csv(path)
        print(f"Loaded '{path}' -> shape={data.shape}")
        return data

    print("No CSV found on disk. Using synthetic credit risk dataset for testing.")
    rng = np.random.default_rng(42)
    n = 5000
    grades = rng.choice(["A", "B", "C", "D", "E", "F", "G"], size=n, p=[0.25, 0.25, 0.18, 0.14, 0.09, 0.06, 0.03])
    grade_risk = {"A": 0.08, "B": 0.14, "C": 0.22, "D": 0.36, "E": 0.50, "F": 0.62, "G": 0.72}
    income = rng.lognormal(mean=10.8, sigma=0.55, size=n).round(0)
    loan_amnt = (income * rng.uniform(0.05, 0.50, size=n)).round(-2)
    int_rate = np.clip(rng.normal(11.0, 3.2, size=n), 5.4, 23.0).round(2)
    emp_len = np.clip(rng.exponential(scale=5.0, size=n), 0.0, 35.0).round(1)
    ownership = rng.choice(["RENT", "MORTGAGE", "OWN", "OTHER"], size=n, p=[0.48, 0.42, 0.07, 0.03])
    prior_def = rng.choice(["N", "Y"], size=n, p=[0.82, 0.18])
    cred_hist = rng.integers(2, 25, size=n)
    pct_inc = np.clip(loan_amnt / np.maximum(income, 1.0), 0.01, 0.85).round(2)

    logit = (
        -2.2
        + 2.8 * pct_inc
        + 1.8 * np.array([grade_risk[g] for g in grades])
        + 0.06 * (int_rate - 11.0)
        + 0.45 * (ownership == "RENT")
        + 0.55 * (prior_def == "Y")
        - 0.04 * emp_len
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    loan_status = rng.binomial(1, prob)

    return pd.DataFrame({
        "person_age": rng.integers(20, 65, size=n),
        "person_income": income,
        "person_home_ownership": ownership,
        "person_emp_length": emp_len,
        "loan_intent": rng.choice(["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"], size=n),
        "loan_grade": grades,
        "loan_amnt": loan_amnt,
        "loan_int_rate": int_rate,
        "loan_status": loan_status,
        "loan_percent_income": pct_inc,
        "cb_person_default_on_file": prior_def,
        "cb_preson_cred_hist_length": cred_hist,
    })

df = load_credit_data()

# Ensure expected columns exist safely
if "loan_percent_income" not in df.columns and {"loan_amnt", "person_income"}.issubset(df.columns):
    df["loan_percent_income"] = df["loan_amnt"] / df["person_income"].replace(0, np.nan)

if "person_age" in df.columns:
    df = df[df["person_age"].fillna(30) <= 100].copy()
if "person_emp_length" in df.columns:
    df["person_emp_length"] = pd.to_numeric(df["person_emp_length"], errors="coerce")
    df = df[df["person_emp_length"].fillna(0) <= 60].copy()
    df["person_emp_length"] = df["person_emp_length"].fillna(df["person_emp_length"].median())

if "loan_int_rate" in df.columns:
    df["loan_int_rate"] = pd.to_numeric(df["loan_int_rate"], errors="coerce")
    df["loan_int_rate"] = df["loan_int_rate"].fillna(df["loan_int_rate"].median())

df["loan_status"] = pd.to_numeric(df["loan_status"], errors="coerce")
df = df.dropna(subset=["loan_status"]).copy()
df["loan_status"] = df["loan_status"].astype(int)

_, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=df["loan_status"])
test_df = test_df.reset_index(drop=True)
y_true = test_df["loan_status"].values
print(f"Cleaned rows: {len(df)} | Test rows: {len(test_df)} | Default rate: {y_true.mean():.2%}")


# 2. ALGORITHM 1: DETERMINISTIC HEURISTIC BOOLEAN EXPERT SYSTEM (HB-ES)

class HeuristicBooleanExpertSystem:
    def __init__(self):
        self.num_rules = 6

    def evaluate_row(self, row):
        fired = 0
        if row.get("loan_percent_income", 0.0) >= 0.35:
            fired += 1
        if row.get("cb_person_default_on_file", "N") == "Y" and row.get("loan_grade", "A") in ["D", "E", "F", "G"]:
            fired += 1
        if row.get("person_home_ownership", "") == "RENT" and row.get("loan_int_rate", 0.0) >= 14.5:
            fired += 1
        if row.get("person_emp_length", 5.0) < 2.0 and row.get("loan_percent_income", 0.0) >= 0.25:
            fired += 1
        if row.get("loan_grade", "A") in ["E", "F", "G"]:
            fired += 1
        if row.get("cb_preson_cred_hist_length", 5) <= 2 and row.get("loan_amnt", 0.0) >= 15000:
            fired += 1

        pred = 1 if fired > 0 else 0
        score = fired / self.num_rules
        return pred, score

    def predict(self, data):
        pairs = [self.evaluate_row(r) for _, r in data.iterrows()]
        return np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])


# 3. ALGORITHM 2: FUZZY-WEIGHTED RULE-BASED SCORING SYSTEM (FW-RBS)

class FuzzyWeightedRuleSystem:
    def __init__(self, threshold=0.46):
        self.threshold = threshold
        self.weights = {
            "income": 0.32,
            "grade": 0.28,
            "interest": 0.16,
            "housing": 0.12,
            "default": 0.07,
            "emp": 0.05,
        }
        self.grade_map = {"A": 0.05, "B": 0.20, "C": 0.45, "D": 0.72, "E": 0.88, "F": 0.95, "G": 1.00}
        self.housing_map = {"OWN": 0.05, "MORTGAGE": 0.25, "OTHER": 0.45, "RENT": 0.80}

    @staticmethod
    def _ramp(val, low, high):
        if pd.isna(val) or val <= low:
            return 0.0
        if val >= high:
            return 1.0
        return float((val - low) / (high - low))

    def evaluate_row(self, row):
        pct_inc = row.get("loan_percent_income", 0.0)
        grade = row.get("loan_grade", "C")
        int_rate = row.get("loan_int_rate", 10.0)
        housing = row.get("person_home_ownership", "OTHER")
        prior_def = row.get("cb_person_default_on_file", "N")
        emp_len = row.get("person_emp_length", 4.0)

        mu_inc = self._ramp(pct_inc, 0.15, 0.45)
        mu_grd = self.grade_map.get(grade, 0.50)
        mu_int = self._ramp(int_rate, 8.0, 18.0)
        mu_hou = self.housing_map.get(housing, 0.45)

        if prior_def == "Y":
            mu_def = 0.90 if grade in ["D", "E", "F", "G"] else 0.60
        else:
            mu_def = 0.0

        mu_emp = 1.0 - self._ramp(emp_len, 0.0, 8.0)

        score = (
            self.weights["income"] * mu_inc
            + self.weights["grade"] * mu_grd
            + self.weights["interest"] * mu_int
            + self.weights["housing"] * mu_hou
            + self.weights["default"] * mu_def
            + self.weights["emp"] * mu_emp
        )

        if housing == "RENT" and pct_inc > 0.30:
            score = min(1.0, score + 0.10)

        pred = 1 if score >= self.threshold else 0
        return pred, score

    def predict(self, data):
        pairs = [self.evaluate_row(r) for _, r in data.iterrows()]
        return np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])

# 4. METRICS & VISUALISATIONS

hbes = HeuristicBooleanExpertSystem()
fwrbs = FuzzyWeightedRuleSystem(threshold=0.46)

pred_1, score_1 = hbes.predict(test_df)
pred_2, score_2 = fwrbs.predict(test_df)

def summarize_model(name, y_t, y_p, y_s):
    tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_t, y_p),
        "Precision": precision_score(y_t, y_p, zero_division=0),
        "Recall": recall_score(y_t, y_p, zero_division=0),
        "Specificity": spec,
        "F1": f1_score(y_t, y_p, zero_division=0),
        "ROC_AUC": roc_auc_score(y_t, y_s),
    }

results_df = pd.DataFrame([
    summarize_model("HB-ES (Boolean)", y_true, pred_1, score_1),
    summarize_model("FW-RBS (Fuzzy)", y_true, pred_2, score_2),
])
print("\nRESULTS")
print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

fig, axes = plt.subplots(2, 2, figsize=(15, 11))
plt.subplots_adjust(hspace=0.35, wspace=0.25)

melted = results_df.melt(id_vars="Model", var_name="Metric", value_name="Value")
sns.barplot(data=melted, x="Metric", y="Value", hue="Model", ax=axes[0, 0])
axes[0, 0].set_title("A. Metrics Comparison")
axes[0, 0].set_ylim(0, 1.08)
axes[0, 0].tick_params(axis="x", rotation=20)

fpr1, tpr1, _ = roc_curve(y_true, score_1)
fpr2, tpr2, _ = roc_curve(y_true, score_2)
axes[0, 1].plot(fpr1, tpr1, label=f"HB-ES (AUC={roc_auc_score(y_true, score_1):.3f})", lw=2)
axes[0, 1].plot(fpr2, tpr2, label=f"FW-RBS (AUC={roc_auc_score(y_true, score_2):.3f})", lw=2)
axes[0, 1].plot([0, 1], [0, 1], "k--", lw=1)
axes[0, 1].set_title("B. ROC Curves")
axes[0, 1].set_xlabel("False Positive Rate")
axes[0, 1].set_ylabel("True Positive Rate")
axes[0, 1].legend()

sns.heatmap(confusion_matrix(y_true, pred_1, labels=[0, 1]), annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[1, 0])
axes[1, 0].set_title("C. Confusion Matrix: HB-ES")
axes[1, 0].set_xlabel("Predicted")
axes[1, 0].set_ylabel("Actual")

sns.heatmap(confusion_matrix(y_true, pred_2, labels=[0, 1]), annot=True, fmt="d", cmap="Oranges", cbar=False, ax=axes[1, 1])
axes[1, 1].set_title("D. Confusion Matrix: FW-RBS")
axes[1, 1].set_xlabel("Predicted")
axes[1, 1].set_ylabel("Actual")

plt.savefig("credit_risk_rb_results.png", dpi=200, bbox_inches="tight")
plt.show()