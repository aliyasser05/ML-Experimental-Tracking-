"""
An Experiment You Can Defend  -  MLflow tracked, reproducible experiment
Dataset : Titanic (OpenML 'titanic' v1, 1309 rows)  |  Task: predict Survived

HOW TO RUN
  1) Terminal 1 (tracking server):
       mlflow server --backend-store-uri sqlite:///mlflow.db \
                     --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000
  2) Terminal 2:
       python mlflow_experiment.py                      # train + compare + register champion
       python mlflow_experiment.py --reproduce <RUN_ID> # rebuild a tracked run (classmate test)
  3) Open http://127.0.0.1:5000  -> select the 3+ runs -> Compare  (screenshot)

Data: loaded with fetch_openml("titanic", version=1) (1309 rows). The dataset is pinned by name+version and
fingerprinted with a SHA-256 of its content, so a changed copy is detected on reproduce.
"""
import argparse, hashlib, platform, subprocess, sys, time, re
import numpy as np
import pandas as pd
import mlflow, mlflow.sklearn
import sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, precision_score, recall_score

TRACKING_URI    = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "titanic-survival-model-selection"
REGISTERED_NAME = "titanic-survival-classifier"
OPENML_NAME, OPENML_VERSION = "titanic", 1
DATA_VERSION    = "openml-titanic-v1-1309rows"   # human-readable id (content hash is logged too)
SEED            = 42           # one seed controls: split, CV folds, models
TEST_SIZE       = 0.20
CV_FOLDS, CV_REPEATS = 5, 3    # 15 evaluations per candidate -> mean AND std (stability)
PRIMARY_METRIC  = "cv_roc_auc_mean"
NUM_COLS = ["Age", "Fare", "SibSp", "Parch", "FamilySize"]
CAT_COLS = ["Pclass", "Sex", "Embarked", "Title"]


def fingerprint(df):
    """SHA-256 of the actual data content (columns + values), independent of where it was downloaded."""
    h = hashlib.sha256()
    h.update(",".join(df.columns).encode())
    h.update(pd.util.hash_pandas_object(df, index=True).values.tobytes())
    return h.hexdigest()


def load_raw():
    """Fetch Titanic from OpenML and keep ONLY the columns the model needs.
    Leaky/irrelevant columns (boat, body, cabin, ticket, home.dest) are never loaded into the run."""
    raw = fetch_openml(OPENML_NAME, version=OPENML_VERSION, as_frame=True, parser="auto").frame
    df = pd.DataFrame({
        "Survived": raw["survived"].astype(int),
        "Pclass":   raw["pclass"].astype(int),
        "Name":     raw["name"].astype(str),
        "Sex":      raw["sex"].astype(object),
        "Age":      raw["age"].astype(float),
        "SibSp":    raw["sibsp"].astype(float),
        "Parch":    raw["parch"].astype(float),
        "Fare":     raw["fare"].astype(float),
        "Embarked": raw["embarked"].astype(object),
    })
    return df


class TitanicFeatures(BaseEstimator, TransformerMixin):
    """Name -> Title, SibSp+Parch+1 -> FamilySize. The raw Name is dropped inside the pipeline,
    so personal data is never logged as a column (only a tiny input_example without names)."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        title = X["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
        rare = ~title.isin(["Mr", "Mrs", "Miss", "Master"])
        X["Title"] = title.where(~rare, "Rare")
        X["FamilySize"] = X["SibSp"] + X["Parch"] + 1
        return X[NUM_COLS + CAT_COLS]


def load_data(df=None):
    df = load_raw() if df is None else df
    X, y = df[["Pclass", "Name", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]], df["Survived"]
    # Fixed, stratified hold-out set: identical for every candidate (fair comparison)
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)


def make_preprocessor():
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore"))])
    return Pipeline([
        ("features", TitanicFeatures()),
        ("encode", ColumnTransformer([("num", num, NUM_COLS), ("cat", cat, CAT_COLS)])),
    ])


CANDIDATES = {
    "logreg-baseline": dict(
        family="linear", complexity="low",
        build=lambda p: LogisticRegression(**p),
        params=dict(C=1.0, max_iter=1000, random_state=SEED)),
    "forest-d12-balanced": dict(
        family="bagging-trees", complexity="medium",
        build=lambda p: RandomForestClassifier(**p),
        params=dict(n_estimators=300, max_depth=12, class_weight="balanced",
                    min_samples_leaf=2, random_state=SEED, n_jobs=-1)),
    "gboost-lr005": dict(
        family="boosting-trees", complexity="medium-high",
        build=lambda p: GradientBoostingClassifier(**p),
        params=dict(n_estimators=400, learning_rate=0.05, max_depth=3,
                    subsample=0.8, random_state=SEED)),
}


def git_info():
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL).strip())
        return sha, dirty
    except Exception:
        return "no-git-repo", None


def build_pipeline(name):
    c = CANDIDATES[name]
    return Pipeline([("prep", make_preprocessor()), ("model", c["build"](c["params"]))])


def run_candidate(name, X_tr, X_te, y_tr, y_te, data_hash):
    c = CANDIDATES[name]
    pipe = build_pipeline(name)
    cv = RepeatedStratifiedKFold(n_splits=CV_FOLDS, n_repeats=CV_REPEATS, random_state=SEED)
    scoring = {"roc_auc": "roc_auc", "f1": "f1", "accuracy": "accuracy",
               "precision": "precision", "recall": "recall"}

    with mlflow.start_run(run_name=name) as run:

        mlflow.log_params({f"model__{k}": v for k, v in c["params"].items()})
        mlflow.log_params({
            "seed": SEED, "test_size": TEST_SIZE, "cv_folds": CV_FOLDS, "cv_repeats": CV_REPEATS,
            "model_class": type(pipe.named_steps["model"]).__name__,
            "features_num": ",".join(NUM_COLS), "features_cat": ",".join(CAT_COLS),
            "preprocessing": "median-impute+scale | mode-impute+onehot | Title+FamilySize",
            "data_version": DATA_VERSION, "data_sha256": data_hash,
            "openml_dataset": f"{OPENML_NAME}-v{OPENML_VERSION}",
            "n_train": len(X_tr), "n_test": len(X_te),
        })
        sha, dirty = git_info()
        mlflow.set_tags({
            "git_commit": sha, "git_dirty": str(dirty),
            "model_family": c["family"], "complexity": c["complexity"],
            "dataset": "titanic", "data_version": DATA_VERSION,
            "evaluation_protocol": f"holdout{int(TEST_SIZE*100)}+repeatedCV{CV_FOLDS}x{CV_REPEATS}",
            "stage": "candidate", "task": "binary-classification", "author_role": "student-assignment",
            "python": platform.python_version(), "sklearn": sklearn.__version__,
            "pandas": pd.__version__, "mlflow": mlflow.__version__,
        })

        t0 = time.time()
        cvres = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=1)
        for m in scoring:
            mlflow.log_metric(f"cv_{m}_mean", float(np.mean(cvres[f"test_{m}"])))
            mlflow.log_metric(f"cv_{m}_std", float(np.std(cvres[f"test_{m}"])))
        mlflow.log_metric("cv_time_sec", time.time() - t0)

        t0 = time.time()
        pipe.fit(X_tr, y_tr)
        mlflow.log_metric("fit_time_sec", time.time() - t0)
        proba = pipe.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        mlflow.log_metrics({
            "test_roc_auc": roc_auc_score(y_te, proba), "test_f1": f1_score(y_te, pred),
            "test_accuracy": accuracy_score(y_te, pred),
            "test_precision": precision_score(y_te, pred), "test_recall": recall_score(y_te, pred),
        })

        ex = X_te.head(3).copy()
        ex["Name"] = ["Doe, Mr. X", "Doe, Mrs. X", "Doe, Miss. X"]
        sig = infer_signature(X_te, pipe.predict_proba(X_te))
        mlflow.sklearn.log_model(pipe, name="model", signature=sig, input_example=ex,
                                 serialization_format="cloudpickle")
        mlflow.log_text(sys.version + "\n" + "\n".join(
            f"{m.__name__}=={m.__version__}" for m in (np, pd, sklearn, mlflow)), "environment.txt")
        print(f"[{name}] run_id={run.info.run_id}  cv_auc={np.mean(cvres['test_roc_auc']):.4f} "
              f"± {np.std(cvres['test_roc_auc']):.4f}  test_auc={roc_auc_score(y_te, proba):.4f}")
        return run.info.run_id


def compare_runs(experiment_name):
    """The query used for the submission (also copy it into the report)."""
    query = ("tags.stage = 'candidate' "
             f"AND tags.data_version = '{DATA_VERSION}' "
             "AND tags.evaluation_protocol LIKE 'holdout%' "
             "AND params.seed = '42' AND attributes.status = 'FINISHED'")
    df = mlflow.search_runs(experiment_names=[experiment_name], filter_string=query,
                            order_by=[f"metrics.{PRIMARY_METRIC} DESC"])
    cols = ["tags.mlflow.runName", "run_id", "metrics.cv_roc_auc_mean", "metrics.cv_roc_auc_std",
            "metrics.cv_f1_mean", "metrics.cv_f1_std", "metrics.cv_recall_mean",
            "metrics.test_roc_auc", "metrics.test_f1", "metrics.fit_time_sec", "tags.complexity"]
    return query, df, df[cols].rename(columns=lambda c: c.split(".")[-1])


def pick_champion(df):
    """Decision rule (written BEFORE looking at results):
       1. Keep candidates whose CV ROC-AUC is within ONE std of the best (statistically tied).
       2. Among those, drop any with CV-F1 std larger than 1.5x the lowest (unstable).
       3. Prefer lowest complexity, then fastest fit, then highest CV ROC-AUC.
    """
    best = df.iloc[0]
    tied = df[df["metrics.cv_roc_auc_mean"] >= best["metrics.cv_roc_auc_mean"] - best["metrics.cv_roc_auc_std"]].copy()
    tied = tied[tied["metrics.cv_f1_std"] <= 1.5 * tied["metrics.cv_f1_std"].min()]
    rank = {"low": 0, "medium": 1, "medium-high": 2}
    tied["cx"] = tied["tags.complexity"].map(rank)
    tied = tied.sort_values(["cx", "metrics.fit_time_sec", "metrics.cv_roc_auc_mean"],
                            ascending=[True, True, False])
    return tied.iloc[0], best, len(tied)


def register_champion(row, best, n_tied):
    client = MlflowClient()
    run_id = row["run_id"]
    mv = mlflow.register_model(f"runs:/{run_id}/model", REGISTERED_NAME,
                               tags={"source_run_name": row["tags.mlflow.runName"],
                                     "data_version": DATA_VERSION})
    reason = (f"Chosen by rule: {n_tied} candidate(s) were within 1 std of best CV ROC-AUC "
              f"({best['metrics.cv_roc_auc_mean']:.4f}±{best['metrics.cv_roc_auc_std']:.4f}); "
              f"picked simplest/most stable: {row['tags.mlflow.runName']} "
              f"(CV AUC {row['metrics.cv_roc_auc_mean']:.4f}±{row['metrics.cv_roc_auc_std']:.4f}, "
              f"CV F1 {row['metrics.cv_f1_mean']:.4f}±{row['metrics.cv_f1_std']:.4f}, "
              f"fit {row['metrics.fit_time_sec']:.2f}s). Test set not used for selection.")
    client.update_model_version(REGISTERED_NAME, mv.version, description=reason)
    client.set_registered_model_alias(REGISTERED_NAME, "champion", mv.version)
    client.set_model_version_tag(REGISTERED_NAME, mv.version, "selection_reason", reason[:250])
    client.set_tag(run_id, "stage", "champion")
    client.set_tag(run_id, "champion_reason", reason[:250])
    print(f"Registered {REGISTERED_NAME} v{mv.version} alias=champion\n{reason}")


def reproduce(run_id):
    """Rebuild a tracked run using ONLY what is stored in MLflow + the OpenML dataset."""
    client = MlflowClient()
    r = client.get_run(run_id)
    p, t = r.data.params, r.data.tags
    df = load_raw()
    h = fingerprint(df)
    assert h == p["data_sha256"], f"Wrong dataset! local={h[:12]} tracked={p['data_sha256'][:12]}"
    name = r.data.tags["mlflow.runName"]
    seed = int(p["seed"]); assert seed == SEED, "seed in code differs from tracked seed"
    X_tr, X_te, y_tr, y_te = load_data(df)
    pipe = build_pipeline(name)
    cv = RepeatedStratifiedKFold(n_splits=int(p["cv_folds"]), n_repeats=int(p["cv_repeats"]), random_state=seed)
    res = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring={"roc_auc": "roc_auc"})
    pipe.fit(X_tr, y_tr)
    test_auc = roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])
    print(f"run {name}\n  tracked cv_auc={r.data.metrics['cv_roc_auc_mean']:.6f}  "
          f"reproduced={np.mean(res['test_roc_auc']):.6f}\n  tracked test_auc={r.data.metrics['test_roc_auc']:.6f}  "
          f"reproduced={test_auc:.6f}")
    print("  git commit tracked:", t.get("git_commit"), "| sklearn tracked:", t.get("sklearn"),
          "| local:", sklearn.__version__)
    ok = np.isclose(np.mean(res["test_roc_auc"]), r.data.metrics["cv_roc_auc_mean"], atol=1e-6)
    print("REPRODUCED ✔" if ok else "DIFFERENCE ✘ (check library versions / n_jobs / data hash)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reproduce", metavar="RUN_ID")
    args = ap.parse_args()
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    if args.reproduce:
        reproduce(args.reproduce); sys.exit()

    df = load_raw()
    data_hash = fingerprint(df)
    X_tr, X_te, y_tr, y_te = load_data(df)
    for n in CANDIDATES:
        run_candidate(n, X_tr, X_te, y_tr, y_te, data_hash)

    query, df, table = compare_runs(EXPERIMENT_NAME)
    print("\nsearch_runs filter:\n ", query)
    print(table.round(4).to_string(index=False))
    table.round(4).to_csv("candidate_summary.csv", index=False)

    champ, best, n_tied = pick_champion(df)
    register_champion(champ, best, n_tied)