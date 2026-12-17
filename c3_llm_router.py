"""C3: LLM router on eval-40 (one call per complaint = 40 calls). Logs prompt, answers, accuracy to MLflow.

Run make_eval40.py first:   python make_eval40.py --learner_id YOUR_ID   (check the script's real args)
then save its output as eval40.csv (needs columns: complaint_id, desk, narrative).
"""
import json, sys
import mlflow, pandas as pd
from common import (load_eval40, call_llm, parse_desk, desk_list_str, DESKS, MAX_CHARS, LAST_USED)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("halden-llm-router")

PROMPT_V1 = """You are a complaint router for a lender. Read the customer complaint and choose the ONE desk that should handle it.

Desks:
{desks}

Complaint:
\"\"\"
{narrative}
\"\"\"

Answer with the desk name only."""


def route(narr, template=PROMPT_V1, role="default"):
    prompt = template.format(desks=desk_list_str(), narrative=narr[:MAX_CHARS])
    raw = call_llm(prompt, role=role, max_tokens=150)
    return prompt, raw, parse_desk(raw)


if __name__ == "__main__":
    ev = load_eval40()
    rows = []
    for _, r in ev.iterrows():
        prompt, raw, pred = route(r["narrative"])
        rows.append({"complaint_id": r["complaint_id"], "true": r["desk"], "raw": raw,
                     "pred": pred or "INVALID", "prompt": prompt, "model": LAST_USED["model"]})
        print(r["complaint_id"], r["desk"], "->", raw)
    out = pd.DataFrame(rows)
    out.to_csv("llm_eval40_answers.csv", index=False)
    acc = (out["true"] == out["pred"]).mean()
    with mlflow.start_run(run_name="llm_router_v1"):
        mlflow.log_params({"prompt_version": "v1", "n": len(out), "temperature": 0, "models_used": str(sorted(out["model"].dropna().unique()))})
        mlflow.log_text(PROMPT_V1, "prompt_v1.txt")
        mlflow.log_artifact("llm_eval40_answers.csv")
        mlflow.log_metric("accuracy", acc)
    print(f"LLM eval-40 accuracy: {acc:.3f}  invalid outputs: {(out['pred']=='INVALID').sum()}")