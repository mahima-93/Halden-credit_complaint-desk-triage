"""B1: >=3 more classical experiments, one change at a time vs the baseline. Winner by macro-F1.

Why macro-F1: desks are imbalanced; accuracy rewards ignoring small desks (e.g. Vehicle loan, Other lending),
macro-F1 weights every desk equally, so a router that neglects a small desk is penalised.
"""
import json
from c2_classical import run

EXPERIMENTS = [
    dict(name="baseline_tfidf_lr", ngram=(1, 2), C=1.0, class_weight=None),
    dict(name="exp1_unigram",       ngram=(1, 1), C=1.0, class_weight=None),     # change: n-gram range
    dict(name="exp2_balanced",      ngram=(1, 2), C=1.0, class_weight="balanced"),  # change: class weights
    dict(name="exp3_C10",           ngram=(1, 2), C=10.0, class_weight=None),    # change: regularisation
    dict(name="exp4_C0.3",          ngram=(1, 2), C=0.3, class_weight=None),     # change: regularisation
]

if __name__ == "__main__":
    results = [run(**e) for e in EXPERIMENTS]
    best = max(results, key=lambda r: r["macro_f1"])
    json.dump({"results": results, "winner": best}, open("b1_results.json", "w"), indent=2)
    print("WINNER by macro-F1:", best)
    print("Re-train the winner with --save: python c2_classical.py --name final --ngram ... --C ... --class_weight ... --save")
