"""Day 1 / C1: audit halden_sample.csv and create the stratified 80/20 split."""
import json
import pandas as pd
from common import load_sample, split_stratified

df = load_sample()
n = len(df)
audit = {
    "n_rows": n,
    "desk_share": (df["desk"].value_counts(normalize=True).round(4)).to_dict(),
    "majority_baseline_accuracy": round(df["desk"].value_counts(normalize=True).max(), 4),
    "majority_desk": df["desk"].value_counts().idxmax(),
    "narrative_len_median": float(df["narrative"].str.len().median()),
    "narrative_len_p99": float(df["narrative"].str.len().quantile(0.99)),
    "share_with_XXXX": round(df["narrative"].str.contains("XXXX", regex=False).mean(), 4),
}
# narratives that share the same first 60 characters with at least one other narrative
prefix = df["narrative"].str[:60]
audit["n_narratives_sharing_first60"] = int(prefix.duplicated(keep=False).sum())
audit["n_distinct_shared_prefixes"] = int(prefix[prefix.duplicated(keep=False)].nunique())
audit["n_exact_duplicate_narratives"] = int(df["narrative"].duplicated(keep=False).sum())

train, test = split_stratified(df)
audit["train_rows"], audit["test_rows"] = len(train), len(test)
# leakage check on the first split (feeds B2)
audit["test_rows_whose_first60_appears_in_train"] = int(test["narrative"].str[:60].isin(set(train["narrative"].str[:60])).sum())

json.dump(audit, open("audit.json", "w"), indent=2)
print(json.dumps(audit, indent=2))
