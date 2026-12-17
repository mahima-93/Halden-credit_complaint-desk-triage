"""Bonus: hybrid router. Classical first; send to the LLM only when classical top-probability < threshold.
Evaluated on the 40 eval complaints where LLM answers already exist (llm_eval40_answers.csv) -> 0 new calls.
Reports accuracy and LLM calls saved per threshold. Small, but it answers: "is the LLM worth paying for?"
"""
import joblib, pandas as pd, numpy as np
from common import load_eval40

ev = load_eval40()
pipe = joblib.load("router_classical.joblib")
llm = pd.read_csv("llm_eval40_answers.csv")[["complaint_id", "pred"]].rename(columns={"pred": "llm"})
ev = ev.merge(llm, on="complaint_id")
proba = pipe.predict_proba(ev["narrative"])
ev["clf"] = pipe.classes_[proba.argmax(1)]
ev["conf"] = proba.max(1)

rows = []
for t in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01]:
    use_llm = ev["conf"] < t
    final = np.where(use_llm, ev["llm"], ev["clf"])
    rows.append({"threshold": t, "llm_calls": int(use_llm.sum()), "calls_saved_pct": 100 * (1 - use_llm.mean()),
                 "accuracy": (final == ev["desk"]).mean()})
tbl = pd.DataFrame(rows)
tbl.to_csv("bonus_hybrid.csv", index=False)
print(tbl.to_markdown(index=False, floatfmt=".3f"))
print("\nthreshold 0 = classical only; 1.01 = LLM only. Caveat: n=40, so read the shape, not single points. "
      "Re-run the same threshold sweep on held-out with confidence-vs-accuracy (no LLM) to check calibration.")
