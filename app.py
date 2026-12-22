import math
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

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


PAGE = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Loan approval check</title>
  <link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600&family=Public+Sans:wght@400;600&display=swap" rel="stylesheet">
  <style>
:root { --ink:#12343b; --paper:#e9f1ee; --card:#fff; --line:#b9cec8; --go:#17724a; --stop:#a82f45; }
* { box-sizing: border-box; }
body { margin:0; background:var(--paper); color:var(--ink); font:16px/1.5 "Public Sans", system-ui, sans-serif; }
main { max-width:760px; margin:auto; padding:40px 16px; }
h1, legend, .verdict strong { font-family:Fraunces, Georgia, serif; }
h1 { font-size:clamp(2rem, 6vw, 3.2rem); line-height:1.1; margin:0; }
form { background:var(--card); border-top:8px solid var(--ink); padding:8px 24px 24px; margin-top:24px; }
fieldset { border:0; border-bottom:1px solid var(--line); margin:0; padding:16px 0 24px; min-width:0; }
legend { font-size:1.35rem; float:left; width:100%; margin-bottom:12px; }
.grid { clear:both; display:grid; grid-template-columns:repeat(auto-fit, minmax(200px, 1fr)); gap:16px; }
label { font-weight:600; font-size:.9rem; }
input, select { display:block; width:100%; margin-top:4px; padding:10px; font:inherit; color:inherit; background:#fff; border:1px solid var(--line); border-radius:4px; }
input:focus, select:focus, button:focus-visible { outline:3px solid #e0a526; outline-offset:1px; }
button { width:100%; margin-top:24px; padding:14px; font:600 1.05rem "Public Sans", sans-serif; color:#fff; background:var(--ink); border:0; border-radius:4px; cursor:pointer; }
.verdict { margin-top:24px; padding:20px; text-align:center; border:4px double; background:var(--card); }
.verdict strong { display:block; font-size:2.6rem; }
.yes { color:var(--go); } .no { color:var(--stop); }
.notice { color:var(--stop); font-weight:600; }
.alt { width:auto; margin:0 0 12px; padding:8px 14px; font-size:.9rem; }
.summary { background:var(--card); padding:8px 24px 16px; margin-top:16px; }
form a { color:var(--ink); }
[data-theme="dark"] { --ink:#d5ebe5; --paper:#0d2227; --card:#15323a; --line:#41656a; --go:#6fd3a5; --stop:#ff91a5; }
[data-theme="dark"] input, [data-theme="dark"] select { background:var(--paper); }
[data-theme="dark"] button { color:#0d2227; }
@media print { form, .alt { display:none; } }
</style>
</head>
<body>
<main>
  <header>
    <button type="button" class="alt" id="theme">Light / dark</button>
    <h1>Loan approval check</h1>
    <p>Fill in the application to see what the decision tree model predicts.</p>
  </header>

  {% if error %}<p class="notice" role="alert">{{ error }}</p>{% endif %}
  {% if result is not none %}
  <div id="result" class="verdict {{ 'yes' if result == 1 else 'no' }}" role="status">
    <strong>{{ 'Approved' if result == 1 else 'Rejected' }}</strong>
    <span>This is a model prediction, not a lending decision.</span>
  </div>
  {% endif %}

  {% if summary %}
  <section class="summary">
    <p>Estimated monthly payment: <strong>{{ '{:,.0f}'.format(summary.emi) }}</strong><br>
       Total repayment: {{ '{:,.0f}'.format(summary.total) }}<br>
       Loan as a share of yearly income: {{ '%.1f'|format(summary.ratio) }}%</p>
    <details open>
      <summary>What the model checked, in order</summary>
      <ol>{% for label, value in summary.checks %}<li>{{ label }}: {{ value }}</li>{% endfor %}</ol>
    </details>
    <button type="button" class="alt" onclick="window.print()">Print or save as PDF</button>
  </section>
  {% endif %}

  <form method="post" action="/#result">
    {% for title, fields in sections.items() %}
    <fieldset>
      <legend>{{ title }}</legend>
      <div class="grid">
      {% for name in fields %}
        {% if name in numbers %}
          {% set label, low, high, step, example = numbers[name] %}
          <label>{{ label }}
            <input type="number" name="{{ name }}" min="{{ low }}" max="{{ high }}" step="{{ step }}" value="{{ values.get(name, example) }}" required>
          </label>
        {% else %}
          {% set label, options = choices[name] %}
          <label>{{ label }}
            <select name="{{ name }}">
              {% for o in options %}
              <option value="{{ o }}" {% if values.get(name) == o %}selected{% endif %}>{{ labels.get(o, o.title()) }}</option>
              {% endfor %}
            </select>
          </label>
        {% endif %}
      {% endfor %}
      </div>
    </fieldset>
    {% endfor %}
    <label>Repayment term (for the payment estimate only)
      <select name="months">
        {% for m in terms %}<option value="{{ m }}" {% if values.get('months', '36') == m|string %}selected{% endif %}>{{ m }} months</option>{% endfor %}
      </select>
    </label>
    <button type="submit">Check approval</button>
    <p><a href="/">Reset the form</a></p>
  </form>
</main>
<script>
  const root = document.documentElement;
  try { root.dataset.theme = localStorage.getItem("theme") || ""; } catch (e) {}
  document.getElementById("theme").onclick = () => {
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("theme", root.dataset.theme); } catch (e) {}
  };
</script>
</body>
</html>
'''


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
    return render_template_string(PAGE, sections=SECTIONS, numbers=NUMBERS,
                           choices=CHOICES, labels=LABELS, values=request.form,
                           result=result, error=error,
                           summary=summary, terms=TERMS)


if __name__ == "__main__":
    app.run()
