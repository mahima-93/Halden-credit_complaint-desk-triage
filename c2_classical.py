"""C2 (+B1 helper): TF-IDF + logistic regression, logged to MLflow."""
import argparse, json
import mlflow, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import joblib
from common import load_sample, split_stratified, split_grouped, DESKS, SEED

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("halden-classical-router")


def make_pipe(ngram=(1, 2), C=1.0, class_weight=None, max_features=100000):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=ngram, sublinear_tf=True, min_df=2,
                                  max_features=max_features, stop_words=None)),
        ("clf", LogisticRegression(C=C, class_weight=class_weight, max_iter=2000)),
    ])


def run(name, ngram=(1, 2), C=1.0, class_weight=None, split="stratified", save=False):
    df = load_sample()
    train, test = (split_stratified(df) if split == "stratified" else split_grouped(df))
    pipe = make_pipe(ngram, C, class_weight)
    with mlflow.start_run(run_name=name):
        params = {"ngram_range": str(ngram), "C": C, "class_weight": str(class_weight),
                  "split": split, "seed": SEED, "n_train": len(train), "n_test": len(test)}
        mlflow.log_params(params)
        pipe.fit(train["narrative"], train["desk"])
        pred = pipe.predict(test["narrative"])
        acc = accuracy_score(test["desk"], pred)
        mf1 = f1_score(test["desk"], pred, average="macro", labels=DESKS)
        mlflow.log_metrics({"accuracy": acc, "macro_f1": mf1})
        cm = confusion_matrix(test["desk"], pred, labels=DESKS)
        pd.DataFrame(cm, index=DESKS, columns=DESKS).to_csv(f"cm_{name}.csv")
        mlflow.log_artifact(f"cm_{name}.csv")
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.imshow(cm, cmap="Blues"); ax.set_xticks(range(8)); ax.set_yticks(range(8))
        ax.set_xticklabels(DESKS, rotation=60, ha="right"); ax.set_yticklabels(DESKS)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        for i in range(8):
            for j in range(8):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6)
        plt.tight_layout(); plt.savefig(f"cm_{name}.png", dpi=120); plt.close()
        mlflow.log_artifact(f"cm_{name}.png")
        if save:
            joblib.dump(pipe, "router_classical.joblib")
    print(f"{name}: acc={acc:.4f} macro_f1={mf1:.4f}")
    return {"name": name, "accuracy": acc, "macro_f1": mf1}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="baseline_tfidf_lr")
    ap.add_argument("--ngram", default="1,2")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--class_weight", default="none")
    ap.add_argument("--split", default="stratified", choices=["stratified", "grouped"])
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    ng = tuple(int(x) for x in a.ngram.split(","))
    cw = None if a.class_weight == "none" else a.class_weight
    r = run(a.name, ng, a.C, cw, a.split, a.save)
    json.dump(r, open(f"result_{a.name}.json", "w"))
