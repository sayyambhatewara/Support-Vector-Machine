import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "svc.pkl"), "rb") as f:
    model = pickle.load(f)

# Category codes assume scikit-learn LabelEncoder (alphabetical order).
# Change them here if your notebook encoded the data differently.
CHOICES = {
    "Gender": ("Gender", [("Male", 1), ("Female", 0)]),
    "Married": ("Married", [("Yes", 1), ("No", 0)]),
    "Dependents": ("Dependents", [("0", 0), ("1", 1), ("2", 2), ("3 or more", 3)]),
    "Education": ("Education", [("Graduate", 0), ("Not graduate", 1)]),
    "Self_Employed": ("Self-employed", [("No", 0), ("Yes", 1)]),
    "Credit_History": ("Credit history meets guidelines", [("Yes", 1), ("No", 0)]),
    "Property_Area": ("Property area", [("Urban", 2), ("Semiurban", 1), ("Rural", 0)]),
}

# name: (label, minimum, maximum, example)
NUMBERS = {
    "ApplicantIncome": ("Applicant monthly income", 0, 100000, 5000),
    "CoapplicantIncome": ("Co-applicant monthly income", 0, 50000, 1500),
    "LoanAmount": ("Loan amount (in thousands)", 1, 1000, 128),
    "Loan_Amount_Term": ("Loan term (months)", 12, 480, 360),
}

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan eligibility check</title>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:wght@600&family=Manrope:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{--ink:#12332f;--teal:#0f5c55;--mint:#e6f2ee;--gold:#f2b84b;--paper:#fff;--red:#9c2f2f}
*{box-sizing:border-box}
body{margin:0;font:16px/1.5 Manrope,system-ui,sans-serif;color:var(--ink);background:var(--mint)}
main{max-width:1040px;margin:40px auto;padding:0 20px;display:grid;grid-template-columns:320px 1fr;align-items:start}
aside{background:var(--teal);color:#fff;padding:36px 30px;border-radius:20px 0 0 20px;align-self:stretch}
h1{font:600 2.3rem/1.15 Fraunces,Georgia,serif;margin:0 0 16px}
form{background:var(--paper);padding:32px;border-radius:0 20px 20px 0;display:grid;grid-template-columns:1fr 1fr;gap:18px}
label{display:block;font-weight:600;font-size:.9rem}
input,select{display:block;width:100%;margin-top:6px;padding:11px 12px;font:inherit;color:var(--ink);background:#fff;border:1.5px solid #bcd5ce;border-radius:8px}
input:focus,select:focus,button:focus-visible{outline:3px solid var(--gold);outline-offset:1px}
button{grid-column:1/-1;padding:14px;font:600 1rem Manrope,system-ui,sans-serif;color:var(--ink);background:var(--gold);border:0;border-radius:8px;cursor:pointer}
button:hover{filter:brightness(.95)}
.result{margin-top:28px;padding:18px;border-radius:12px;background:#fff;color:var(--teal);border-left:8px solid var(--gold)}
.result.no,.result.err{color:var(--red);border-color:var(--red)}
.result strong{display:block;font:600 1.4rem Fraunces,Georgia,serif}
@media(max-width:760px){main{grid-template-columns:1fr;margin:16px auto}aside{border-radius:20px 20px 0 0}form{grid-template-columns:1fr;border-radius:0 0 20px 20px;padding:22px}}
</style>
</head>
<body>
<main>
  <aside>
    <h1>Check your loan eligibility</h1>
    <p>Fill in the applicant details to see the model's prediction. This is a demo, not a lending decision.</p>
    <div aria-live="polite">
    {% if error %}
      <div class="result err"><strong>Check your details</strong>{{ error }}</div>
    {% elif result == 1 %}
      <div class="result"><strong>Likely approved</strong>The model predicts this loan would be approved.</div>
    {% elif result == 0 %}
      <div class="result no"><strong>Likely declined</strong>The model predicts this loan would be declined.</div>
    {% endif %}
    </div>
  </aside>
  <form method="post">
    {% for name, (label, options) in choices.items() %}
    <label>{{ label }}
      <select name="{{ name }}">
        {% for text, code in options %}
        <option value="{{ code }}" {% if values.get(name) == code|string %}selected{% endif %}>{{ text }}</option>
        {% endfor %}
      </select>
    </label>
    {% endfor %}
    {% for name, (label, low, high, example) in numbers.items() %}
    <label>{{ label }}
      <input type="number" name="{{ name }}" min="{{ low }}" max="{{ high }}" step="any" required value="{{ values.get(name, example) }}">
    </label>
    {% endfor %}
    <button type="submit">Check eligibility</button>
  </form>
</main>
</body>
</html>
"""


def read_form(form):
    """Validate the submitted form and return one row of model features."""
    row = {"Loan_ID": 0}  # the model was trained with this ID column
    for name, (label, options) in CHOICES.items():
        value = form.get(name, "")
        if value not in {str(code) for _, code in options}:
            raise ValueError(f"Choose a value for {label.lower()}.")
        row[name] = int(value)
    for name, (label, low, high, _) in NUMBERS.items():
        try:
            value = float(form.get(name, ""))
        except ValueError:
            raise ValueError(f"Enter a number for {label.lower()}.")
        if not low <= value <= high:
            raise ValueError(f"{label} must be between {low} and {high}.")
        row[name] = value
    return row


@app.route("/", methods=["GET", "POST"])
def index():
    result = error = None
    if request.method == "POST":
        try:
            row = read_form(request.form)
            X = pd.DataFrame([row])[list(model.feature_names_in_)]
            result = int(model.predict(X)[0])
        except ValueError as exc:
            error = str(exc)
    return render_template_string(
        PAGE, choices=CHOICES, numbers=NUMBERS,
        values=request.form, result=result, error=error,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))