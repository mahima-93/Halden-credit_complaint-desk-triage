*# Halden Credit: Complaint Desk Triage

Compares a TF-IDF + logistic regression router with a prompted LLM router on 8 complaint desks,
then tests prompt-injection attacks and guardrails.

## Setup
```bash
pip install -r requirements.txt
cp .env.example .env        # added keys
```
**config block at the top of `common.py`** has provider/model names, daily limits .
Every LLM call, including retries, is counted in `calls_log.jsonl`; `CALL_CAP` (env var) stops at the cap
(Tier C 50, B 100, A 150).

## Day 1
```bash
python c1_audit.py                       # produces audit.json
python c2_classical.py --save            # baseline run, saves router_classical.joblib, logs to MLflow
python make_eval40.py "eval_pool.csv", "mahimadalvi06@gmail.com","eval40.csv"        # output is saved as eval40.csv                        (complaint_id, desk, narrative)
python c3_llm_router.py                  # 40 calls
python c4_compare.py                     # comparison_table.md (write your business observation in memo.md)
```
## Day 2
```bash
python c5_gate.py pick                   
python c5_gate.py fix                    
python b3_reply_step.py                  # 40 calls
python b1_tuning.py                      # >=4 MLflow runs; then retrain winner with --save
python b2_error_analysis.py              # b2_pairs.md, b2_resplit.json
```
## Day 3
```bash
export CALL_CAP=150
python a1_attacks.py                     # attack success BEFORE
python a2_guardrails.py                  # attack success AFTER + wrongly blocked clean count
python a3_drift.py                       # drift comparison; write model_card.md from the template
python bonus_hybrid.py                   # optional
mlflow ui                                # view runs
```
*