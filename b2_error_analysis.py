"""B2: top-3 confused desk pairs, 5 misrouted complaints each, and the grouped re-split.

Edit WINNER to the config chosen in B1. Outputs b2_pairs.md (read the examples and write ONE sentence of
likely cause per pair yourself) and b2_resplit.json.
"""
import json
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from common import load_sample, split_stratified, split_grouped, DESKS
from c2_classical import make_pipe

WINNER = dict(ngram=(1, 2), C=1.0, class_weight=None)   # <- replace with B1 winner


def fit_eval(train, test):
    p = make_pipe(WINNER["ngram"], WINNER["C"], WINNER["class_weight"])
    p.fit(train["narrative"], train["desk"])
    pred = p.predict(test["narrative"])
    return pred, accuracy_score(test["desk"], pred), f1_score(test["desk"], pred, average="macro", labels=DESKS)


df = load_sample()
train, test = split_stratified(df)
pred, acc1, f11 = fit_eval(train, test)
test = test.assign(pred=pred)

# unordered pairs, errors in either direction
cm = confusion_matrix(test["desk"], pred, labels=DESKS)
pairs = []
for i in range(8):
    for j in range(i + 1, 8):
        pairs.append((cm[i, j] + cm[j, i], DESKS[i], DESKS[j]))
pairs.sort(reverse=True)
top3 = pairs[:3]

with open("b2_pairs.md", "w") as f:
    for n, a, b in top3:
        f.write(f"\n## {a} <-> {b}  ({n} misroutes)\n\nLikely cause (write one sentence yourself): \n\n")
        sub = test[((test.desk == a) & (test.pred == b)) | ((test.desk == b) & (test.pred == a))].head(5)
        for _, r in sub.iterrows():
            f.write(f"- **true={r.desk} / pred={r.pred}**: {r.narrative[:400].replace(chr(10), ' ')}...\n")

# grouped re-split
tr2, te2 = split_grouped(df)
_, acc2, f12 = fit_eval(tr2, te2)
res = {"top3_pairs": [(int(n), a, b) for n, a, b in top3],
       "stratified": {"accuracy": acc1, "macro_f1": f11},
       "grouped_first60": {"accuracy": acc2, "macro_f1": f12},
       "delta_accuracy": acc2 - acc1, "delta_macro_f1": f12 - f11,
       "note": "If scores drop, near-duplicate narratives leaked across the first split and inflated it."}
json.dump(res, open("b2_resplit.json", "w"), indent=2)
print(json.dumps(res, indent=2))
