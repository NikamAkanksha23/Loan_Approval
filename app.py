import math
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

with open(Path(__file__).parent / "decisiontree.pkl", "rb") as f:
    model = pickle.load(f)

# Assumed label encoding (alphabetical, as sklearn's LabelEncoder does).
# Change these lists if your training notebook encoded them differently.
CHOICES = {
    "person_gender": ("Gender", ["female", "male"]),
    "person_education": ("Education", ["Associate", "Bachelor", "Doctorate", "High School", "Master"]),
    "person_home_ownership": ("Home ownership", ["MORTGAGE", "OTHER", "OWN", "RENT"]),
    "loan_intent": ("Loan purpose", ["DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT",
                                     "MEDICAL", "PERSONAL", "VENTURE"]),
    "previous_loan_defaults_on_file": ("Previous loan default", ["No", "Yes"]),
}
LABELS = {"DEBTCONSOLIDATION": "Debt consolidation", "HOMEIMPROVEMENT": "Home improvement"}

# name: (label, minimum, maximum, step, example)
NUMBERS = {
    "person_age": ("Age (years)", 18, 100, 1, 28),
    "person_income": ("Annual income", 1000, 10000000, 1, 65000),
    "person_emp_exp": ("Work experience (years)", 0, 80, 1, 5),
    "loan_amnt": ("Loan amount", 500, 100000, 1, 8000),
    "loan_int_rate": ("Interest rate (%)", 1, 40, 0.01, 11.5),
    "cb_person_cred_hist_length": ("Credit history (years)", 0, 80, 1, 4),
    "credit_score": ("Credit score", 300, 900, 1, 650),
}

SECTIONS = {
    "About you": ["person_age", "person_gender", "person_education", "person_income",
                  "person_emp_exp", "person_home_ownership"],
    "The loan": ["loan_amnt", "loan_intent", "loan_int_rate"],
    "Credit record": ["credit_score", "cb_person_cred_hist_length",
                      "previous_loan_defaults_on_file"],
}

TERMS = [12, 24, 36, 48, 60]


def read_form(form):
    row = {}
    for name, (label, low, high, _, _) in NUMBERS.items():
        try:
            value = float(form.get(name, ""))
        except ValueError:
            raise ValueError(f"Enter a number for {label}.")
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{label} must be between {low} and {high}.")
        row[name] = value
    for name, (label, options) in CHOICES.items():
        if form.get(name) not in options:
            raise ValueError(f"Choose a value for {label}.")
        row[name] = options.index(form[name])
    row["loan_percent_income"] = round(row["loan_amnt"] / row["person_income"], 2)
    # The tree splits the rate only at .5 points, so it was likely trained on whole numbers.
    row["loan_int_rate"] = int(row["loan_int_rate"])
    return pd.DataFrame([row])[list(model.feature_names_in_)]


def tree_checks(X):
    """Inputs the tree looked at for this applicant, in the order first checked."""
    names = []
    for node in model.decision_path(X).indices:
        i = model.tree_.feature[node]
        if i >= 0 and model.feature_names_in_[i] not in names:
            names.append(model.feature_names_in_[i])
    return names


def monthly_payment(amount, yearly_rate, months):
    r = yearly_rate / 1200
    return amount * r / (1 - (1 + r) ** -months)


@app.route("/", methods=["GET", "POST"])
def index():
    result = error = summary = None
    if request.method == "POST":
        try:
            X = read_form(request.form)
            result = int(model.predict(X)[0])
            amount = float(request.form["loan_amnt"])
            months = request.form.get("months", 36, type=int)
            if months not in TERMS:
                raise ValueError("Choose a repayment term.")
            emi = monthly_payment(amount, float(request.form["loan_int_rate"]), months)
            checks = []
            for name in tree_checks(X):
                if name in NUMBERS:
                    checks.append((NUMBERS[name][0], request.form[name]))
                elif name in CHOICES:
                    raw = request.form[name]
                    checks.append((CHOICES[name][0], LABELS.get(raw, raw.title())))
            summary = {"emi": emi, "total": emi * months,
                       "ratio": 100 * amount / float(request.form["person_income"]),
                       "checks": checks}
        except ValueError as exc:
            result = None
            error = str(exc)
    return render_template("index.html", sections=SECTIONS, numbers=NUMBERS,
                           choices=CHOICES, labels=LABELS, values=request.form,
                           result=result, error=error,
                           summary=summary, terms=TERMS)


if __name__ == "__main__":
    app.run()
