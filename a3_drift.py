"""A3 (drift part): run the classical router on drift_window.csv and compare with held-out results.
Reports desk mix, median narrative length, accuracy/macro-F1, plus a few monitoring signals.
Requires router_classical.joblib. No LLM calls.
"""
import json
import joblib, pandas as pd, numpy as np
from sklearn.metrics import accuracy_score, f1_score
from common import load_sample, split_stratified, DESKS

pipe = joblib.load("router_classical.joblib")
drift = pd.read_csv("drift_window.csv"); drift["narrative"] = drift["narrative"].fillna("").astype(str)
_, test = split_stratified(load_sample())

def stats(d, name):
    pred = pipe.predict(d["narrative"])
    proba = pipe.predict_proba(d["narrative"]).max(axis=1)
    return {"set": name, "n": len(d),
            "accuracy": accuracy_score(d["desk"], pred),
            "macro_f1": f1_score(d["desk"], pred, average="macro", labels=DESKS, zero_division=0),
            "median_len": float(d["narrative"].str.len().median()),
            "p99_len": float(d["narrative"].str.len().quantile(0.99)),
            "mean_top_prob": float(proba.mean()),
            "share_low_conf(<0.5)": float((proba < 0.5).mean()),
            "share_XXXX": float(d["narrative"].str.contains("XXXX", regex=False).mean())}

rows = [stats(test, "held-out"), stats(drift, "drift_window")]
tbl = pd.DataFrame(rows).set_index("set").T
mix = pd.concat([test["desk"].value_counts(normalize=True).rename("held-out"),
                 drift["desk"].value_counts(normalize=True).rename("drift")], axis=1).fillna(0)
mix["abs_diff"] = (mix["drift"] - mix["held-out"]).abs()
print(tbl.to_markdown(floatfmt=".3f")); print(); print(mix.to_markdown(floatfmt=".3f"))
tbl.to_csv("a3_drift_scores.csv"); mix.to_csv("a3_desk_mix.csv")
print("\nWrite your finding plainly (including 'nothing changed' if so). Judge by size: with 2,000 rows a 2-3 point "
      "desk-share shift or ~2 point F1 move is worth noting; sub-point changes are noise.")
