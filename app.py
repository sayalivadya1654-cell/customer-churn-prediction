import os
import pickle
import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "random.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Column order the model was trained with
FEATURES = list(model.feature_names_in_)

# Label encodings (alphabetical, as produced by sklearn's LabelEncoder)
GENDER = {"Female": 0, "Male": 1}
SUBSCRIPTION = {"Basic": 0, "Premium": 1, "Standard": 2}
CONTRACT = {"Annual": 0, "Monthly": 1, "Quarterly": 2}

PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Churn Predictor</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root{
    --bg1:#0f172a; --bg2:#1e1b4b; --card:rgba(255,255,255,.07);
    --border:rgba(255,255,255,.14); --text:#e2e8f0; --muted:#94a3b8;
    --accent:#14b8a6; --accent2:#6366f1; --good:#22c55e; --bad:#f43f5e; --warn:#f59e0b;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{
    font-family:'Poppins',system-ui,sans-serif; color:var(--text); min-height:100vh;
    background:radial-gradient(circle at 15% 10%,#312e81 0,transparent 40%),
               radial-gradient(circle at 85% 90%,#0f766e 0,transparent 40%),
               linear-gradient(135deg,var(--bg1),var(--bg2));
    background-attachment:fixed; padding:32px 16px;
  }
  .wrap{max-width:1100px;margin:0 auto}
  header{text-align:center;margin-bottom:32px}
  header h1{
    font-size:clamp(1.8rem,4vw,2.6rem);font-weight:700;
    background:linear-gradient(90deg,var(--accent),var(--accent2));
    -webkit-background-clip:text;background-clip:text;color:transparent;
  }
  header p{color:var(--muted);margin-top:8px}
  .grid{display:grid;grid-template-columns:1.6fr 1fr;gap:24px}
  @media(max-width:860px){.grid{grid-template-columns:1fr}}
  .card{
    background:var(--card);border:1px solid var(--border);border-radius:20px;
    padding:28px;backdrop-filter:blur(14px);box-shadow:0 20px 50px rgba(0,0,0,.35);
  }
  .card h2{font-size:1.1rem;margin-bottom:20px;display:flex;align-items:center;gap:10px}
  .card h2 span{width:8px;height:22px;border-radius:4px;background:linear-gradient(var(--accent),var(--accent2))}
  .fields{display:grid;grid-template-columns:repeat(2,1fr);gap:16px}
  @media(max-width:560px){.fields{grid-template-columns:1fr}}
  label{display:block;font-size:.8rem;color:var(--muted);margin-bottom:6px;font-weight:500}
  input,select{
    width:100%;padding:12px 14px;border-radius:12px;border:1px solid var(--border);
    background:rgba(15,23,42,.65);color:var(--text);font:inherit;font-size:.95rem;outline:none;
    transition:border .2s, box-shadow .2s;
  }
  input:focus,select:focus{border-color:var(--accent);box-shadow:0 0 0 3px rgba(20,184,166,.25)}
  select option{background:#0f172a}
  button{
    margin-top:24px;width:100%;padding:14px;border:0;border-radius:14px;cursor:pointer;
    font:600 1rem 'Poppins',sans-serif;color:#fff;
    background:linear-gradient(90deg,var(--accent),var(--accent2));
    transition:transform .15s, box-shadow .2s;box-shadow:0 10px 25px rgba(99,102,241,.35);
  }
  button:hover{transform:translateY(-2px)}
  button:disabled{opacity:.6;cursor:wait}
  .result{display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;min-height:360px}
  .placeholder{color:var(--muted);font-size:.95rem;line-height:1.6}
  .placeholder .icon{font-size:3rem;margin-bottom:10px}
  .gauge{position:relative;width:190px;height:190px;margin-bottom:18px}
  .gauge svg{transform:rotate(-90deg)}
  .gauge circle{fill:none;stroke-width:14;stroke-linecap:round}
  .gauge .track{stroke:rgba(255,255,255,.1)}
  .gauge .bar{transition:stroke-dashoffset 1s ease, stroke .4s}
  .gauge .pct{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;font-size:2.4rem;font-weight:700}
  .gauge .pct small{font-size:.7rem;color:var(--muted);font-weight:400}
  .badge{display:inline-block;padding:8px 20px;border-radius:999px;font-weight:600;font-size:.95rem;margin-bottom:12px}
  .badge.low{background:rgba(34,197,94,.15);color:var(--good);border:1px solid var(--good)}
  .badge.mid{background:rgba(245,158,11,.15);color:var(--warn);border:1px solid var(--warn)}
  .badge.high{background:rgba(244,63,94,.15);color:var(--bad);border:1px solid var(--bad)}
  .msg{color:var(--muted);font-size:.9rem;line-height:1.6;max-width:280px}
  .error{color:var(--bad)}
  footer{text-align:center;color:var(--muted);font-size:.8rem;margin-top:28px}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Customer Churn Predictor</h1>
    <p>Random Forest model &middot; enter customer details to estimate churn risk</p>
  </header>

  <div class="grid">
    <div class="card">
      <h2><span></span>Customer Details</h2>
      <form id="form">
        <div class="fields">
          <div><label>Age</label><input type="number" name="Age" min="18" max="100" value="35" required></div>
          <div><label>Gender</label>
            <select name="Gender">{% for g in genders %}<option>{{g}}</option>{% endfor %}</select></div>
          <div><label>Tenure (months)</label><input type="number" name="Tenure" min="0" max="120" value="24" required></div>
          <div><label>Usage Frequency</label><input type="number" name="Usage Frequency" min="0" max="50" value="15" required></div>
          <div><label>Support Calls</label><input type="number" name="Support Calls" min="0" max="20" value="3" required></div>
          <div><label>Payment Delay (days)</label><input type="number" name="Payment Delay" min="0" max="60" value="10" required></div>
          <div><label>Subscription Type</label>
            <select name="Subscription Type">{% for s in subs %}<option>{{s}}</option>{% endfor %}</select></div>
          <div><label>Contract Length</label>
            <select name="Contract Length">{% for c in contracts %}<option>{{c}}</option>{% endfor %}</select></div>
          <div><label>Total Spend ($)</label><input type="number" name="Total Spend" min="0" step="0.01" value="500" required></div>
          <div><label>Last Interaction (days ago)</label><input type="number" name="Last Interaction" min="0" max="60" value="10" required></div>
        </div>
        <button type="submit" id="btn">Predict Churn</button>
      </form>
    </div>

    <div class="card result" id="result">
      <div class="placeholder"><div class="icon">&#128200;</div>
        Fill in the form and click <b>Predict Churn</b><br>to see the result here.</div>
    </div>
  </div>
  <footer>Built with Flask &amp; scikit-learn</footer>
</div>

<script>
const form = document.getElementById('form');
const result = document.getElementById('result');
const btn = document.getElementById('btn');

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  btn.disabled = true; btn.textContent = 'Predicting...';
  const data = Object.fromEntries(new FormData(form).entries());
  try {
    const res = await fetch('/predict', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)
    });
    const out = await res.json();
    if (!res.ok) throw new Error(out.error || 'Prediction failed');
    show(out);
  } catch (err) {
    result.innerHTML = '<div class="msg error">' + err.message + '</div>';
  } finally {
    btn.disabled = false; btn.textContent = 'Predict Churn';
  }
});

function show(out) {
  const p = out.probability;
  const level = p < 35 ? 'low' : p < 65 ? 'mid' : 'high';
  const color = {low:'#22c55e', mid:'#f59e0b', high:'#f43f5e'}[level];
  const label = {low:'Low Risk', mid:'Medium Risk', high:'High Risk'}[level];
  const text = out.prediction === 1
    ? 'This customer is likely to churn. Consider a retention offer or proactive outreach.'
    : 'This customer is likely to stay. Keep engagement and service quality steady.';
  const C = 2 * Math.PI * 80;
  result.innerHTML = `
    <div class="gauge">
      <svg width="190" height="190" viewBox="0 0 190 190">
        <circle class="track" cx="95" cy="95" r="80"/>
        <circle class="bar" id="bar" cx="95" cy="95" r="80" stroke="${color}"
                stroke-dasharray="${C}" stroke-dashoffset="${C}"/>
      </svg>
      <div class="pct">${p}%<small>churn probability</small></div>
    </div>
    <div class="badge ${level}">${label}</div>
    <p class="msg">${text}</p>`;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    document.getElementById('bar').style.strokeDashoffset = C * (1 - p / 100);
  }));
}
</script>
</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(
        PAGE,
        genders=GENDER.keys(),
        subs=SUBSCRIPTION.keys(),
        contracts=CONTRACT.keys(),
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        d = request.get_json(force=True)
        row = {
            "Age": float(d["Age"]),
            "Gender": GENDER[d["Gender"]],
            "Tenure": float(d["Tenure"]),
            "Usage Frequency": float(d["Usage Frequency"]),
            "Support Calls": float(d["Support Calls"]),
            "Payment Delay": float(d["Payment Delay"]),
            "Subscription Type": SUBSCRIPTION[d["Subscription Type"]],
            "Contract Length": CONTRACT[d["Contract Length"]],
            "Total Spend": float(d["Total Spend"]),
            "Last Interaction": float(d["Last Interaction"]),
        }
        X = pd.DataFrame([row])[FEATURES]
        prob = float(model.predict_proba(X)[0][1])
        return jsonify(prediction=int(prob >= 0.5), probability=round(prob * 100, 1))
    except (KeyError, ValueError, TypeError) as e:
        return jsonify(error=f"Invalid input: {e}"), 400


if __name__ == "__main__":
    app.run(debug=True) 