"""C4: score classical router on eval-40 and build the comparison table.
Needs: router_classical.joblib (python c2_classical.py --save), llm_eval40_answers.csv, eval40.csv.
Misroutes per 1,000 = (1 - accuracy) * 1000. Both routers scored on eval-40; classical also on held-out.
"""
import joblib, mlflow, pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from common import load_eval40, DESKS, load_sample, split_stratified

mlflow.set_tracking_uri("sqlite:///mlflow.db")
ev = load_eval40()
pipe = joblib.load("router_classical.joblib")
ev["clf_pred"] = pipe.predict(ev["narrative"])
llm = pd.read_csv("llm_eval40_answers.csv")[["complaint_id", "pred"]].rename(columns={"pred": "llm_pred"})
ev = ev.merge(llm, on="complaint_id")


def row(name, y, p):
    acc = accuracy_score(y, p)
    return {"router": name, "accuracy": acc,
            "macro_f1": f1_score(y, p, average="macro", labels=DESKS, zero_division=0),
            "misroutes_per_1000": (1 - acc) * 1000}


_, test = split_stratified(load_sample())
rows = [row("Classical (eval-40)", ev["desk"], ev["clf_pred"]),
        row("LLM (eval-40)", ev["desk"], ev["llm_pred"]),
        row("Classical (held-out 20%)", test["desk"], pipe.predict(test["narrative"]))]
tbl = pd.DataFrame(rows)
tbl.to_csv("comparison_table.csv", index=False)
md = tbl.to_markdown(index=False, floatfmt=".3f")
open("comparison_table.md", "w").write(md)
ev.to_csv("eval40_both_routers.csv", index=False)
print(md)
print("\nWith n=40, one complaint = 2.5 points of accuracy; treat differences under ~10 points as noise.")
