"""
Week 10 - Hardware Evaluation (CPU vs GPU) for the Champion Model (logreg-baseline)

Put this file in the SAME folder as your previous script ("ML experiement.py") and run:
    python week10_hardware_eval.py
    (optional) python week10_hardware_eval.py --base "ML experiement.py"

What it does
  0. Reports your hardware (CPU model, torch version, CUDA GPU if any).
  1. TRAINING  : champion on CPU (scikit-learn) vs the SAME logistic regression written in PyTorch
                 on CPU and on GPU (only if CUDA is available). Median of REPEATS runs.
  2. PERFORMANCE: test ROC-AUC / F1 of each version (checks the GPU version is the same model).
  3. ONE CHANGE : inference BATCH SIZE (1, 32, 512, 2000). Nothing else changes.
  4. COST      : cost per training run and per prediction from the hourly prices below.
Results are printed, saved to week10_results.md / .json, and logged to MLflow (tag stage=hardware-eval,
so it never pollutes the Week 9 candidate comparison).
"""
import argparse, importlib.util, json, os, platform, statistics, subprocess, sys, time, warnings
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ settings
REPEATS      = 7          # every timing is repeated; we report the MEDIAN
WORKLOAD     = 2000       # rows used for the inference batch-size test
BATCH_SIZES  = [1, 32, 512, 2000]
TORCH_EPOCHS = 300
# Approximate on-demand cloud list prices (USD/hour). EDIT to match the provider you cite.
CPU_PRICE_HR = 0.0416     # e.g. AWS t3.medium (2 vCPU)
GPU_PRICE_HR = 0.526      # e.g. AWS g4dn.xlarge (1x NVIDIA T4)
SEED         = 42


# ------------------------------------------------------------------ helpers
def load_base(path):
    for p in (path, "ML experiement.py", "mlflow_experiment.py"):
        if p and os.path.exists(p):
            spec = importlib.util.spec_from_file_location("base_exp", p)
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
            print(f"Loaded previous project code from: {p}")
            return m
    sys.exit("Could not find your previous script. Use --base \"<file>.py\"")


def timed(fn, repeats=REPEATS, warmup=1, sync=None):
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(repeats):
        if sync: sync()
        t = time.perf_counter(); fn()
        if sync: sync()
        out.append(time.perf_counter() - t)
    return statistics.median(out), out


def dense(a):
    return a.toarray() if hasattr(a, "toarray") else np.asarray(a)


def hardware_report(torch):
    info = {"os": platform.platform(), "cpu": platform.processor() or platform.machine(),
            "cpu_threads": os.cpu_count(), "python": platform.python_version()}
    info["torch"] = torch.__version__ if torch else "not installed"
    info["cuda_available"] = bool(torch and torch.cuda.is_available())
    info["gpu"] = torch.cuda.get_device_name(0) if info["cuda_available"] else "none (no CUDA GPU detected)"
    if torch is None:
        try:
            out = subprocess.check_output(["nvidia-smi", "-L"], stderr=subprocess.DEVNULL, timeout=5).decode().strip()
            info["nvidia_smi"] = out
        except Exception:
            info["nvidia_smi"] = "nvidia-smi not found"
    return info


# ------------------------------------------------------------------ torch logistic regression
def make_torch_lr(torch, d, device, n, C):
    model = torch.nn.Linear(d, 1).to(device)
    # sklearn minimises 0.5||w||^2 + C*sum(loss)  ==  mean(loss) + ||w||^2/(2*C*n)  -> weight decay 1/(C*n)
    opt = torch.optim.Adam(model.parameters(), lr=0.05, weight_decay=1.0 / (C * n))
    return model, opt


def train_torch(torch, Ftr, ytr, device, C, dtype):
    torch.manual_seed(SEED)
    X = torch.as_tensor(Ftr, dtype=dtype, device=device)
    y = torch.as_tensor(ytr, dtype=dtype, device=device).unsqueeze(1)
    model, opt = make_torch_lr(torch, X.shape[1], device, X.shape[0], C)
    model = model.to(dtype)
    lossf = torch.nn.BCEWithLogitsLoss()
    for _ in range(TORCH_EPOCHS):
        opt.zero_grad(); lossf(model(X), y).backward(); opt.step()
    return model


def torch_predict(torch, model, F, device, bs, dtype):
    outs = []
    with torch.no_grad():
        for i in range(0, len(F), bs):
            xb = torch.as_tensor(F[i:i + bs], dtype=dtype).to(device)   # host->device copy is part of the cost
            outs.append(torch.sigmoid(model(xb)).cpu().numpy())         # device->host copy too
    return np.vstack(outs).ravel()


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", default="ML experiement.py")
    args = ap.parse_args()
    base = load_base(args.base)

    try:
        import torch
    except Exception:
        torch = None
        print("PyTorch not installed -> GPU part skipped. Install with: pip install torch")

    hw = hardware_report(torch)
    print("\n=== HARDWARE ===");  [print(f"{k:15}: {v}") for k, v in hw.items()]
    has_gpu = hw["cuda_available"]

    # ---- champion = same config as the registered model (looked up from the registry alias if possible)
    champ_name = "logreg-baseline"
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
        mlflow.set_tracking_uri(base.TRACKING_URI)
        mv = MlflowClient().get_model_version_by_alias(base.REGISTERED_NAME, "champion")
        champ_name = mv.tags.get("source_run_name", champ_name)
        print(f"Champion from registry: {base.REGISTERED_NAME} v{mv.version} = {champ_name}")
    except Exception as e:
        print(f"(registry not reachable, using {champ_name}) {type(e).__name__}")
    C = base.CANDIDATES[champ_name]["params"].get("C", 1.0)

    df = base.load_raw()
    X_tr, X_te, y_tr, y_te = base.load_data(df)
    pipe = base.build_pipeline(champ_name)
    res = {"hardware": hw, "champion": champ_name, "repeats": REPEATS}

    # ================= 1. TRAINING TIME =================
    print("\n=== 1. TRAINING (median of %d runs) ===" % REPEATS)
    t_pipe, _ = timed(lambda: clone(pipe).fit(X_tr, y_tr))
    pipe.fit(X_tr, y_tr)
    prep = pipe.named_steps["prep"]
    Ftr, Fte = dense(prep.transform(X_tr)), dense(prep.transform(X_te))
    ytr_np, yte_np = y_tr.to_numpy(), y_te.to_numpy()
    lr_params = base.CANDIDATES[champ_name]["params"]
    t_skl, _ = timed(lambda: LogisticRegression(**lr_params).fit(Ftr, ytr_np))
    train = {"sklearn_full_pipeline_cpu": t_pipe, "sklearn_model_only_cpu": t_skl}

    perf = {}
    p_skl = pipe.predict_proba(X_te)[:, 1]
    perf["sklearn_cpu"] = (roc_auc_score(yte_np, p_skl), f1_score(yte_np, p_skl >= .5))

    torch_models = {}
    if torch is not None:
        devices = [("torch_cpu", torch.device("cpu"))] + ([("torch_gpu", torch.device("cuda"))] if has_gpu else [])
        for name, dev in devices:
            sync = torch.cuda.synchronize if dev.type == "cuda" else None
            t, _ = timed(lambda: train_torch(torch, Ftr, ytr_np, dev, C, torch.float32), sync=sync)
            train[name] = t
            m = train_torch(torch, Ftr, ytr_np, dev, C, torch.float32); torch_models[name] = (m, dev)
            p = torch_predict(torch, m, Fte, dev, len(Fte), torch.float32)
            perf[name] = (roc_auc_score(yte_np, p), f1_score(yte_np, p >= .5))
    for k, v in train.items(): print(f"  {k:28}: {v*1000:9.2f} ms")
    res["training_sec_median"] = train

    print("\n=== 2. MODEL PERFORMANCE (hold-out test set) ===")
    for k, (a, f) in perf.items(): print(f"  {k:14} ROC-AUC={a:.4f}  F1={f:.4f}")
    res["performance"] = {k: {"roc_auc": a, "f1": f} for k, (a, (f)) in {k: v for k, v in perf.items()}.items()}

    # ================= 3. ONE CHANGE: inference batch size =================
    print("\n=== 3. CHANGE ONE THING: inference batch size (workload=%d rows) ===" % WORKLOAD)
    reps = int(np.ceil(WORKLOAD / len(Fte)))
    Fbig = np.tile(Fte, (reps, 1))[:WORKLOAD].astype(np.float32)
    skl_model = LogisticRegression(**lr_params).fit(Ftr, ytr_np)
    infer = {}                                   # {backend: {bs: total_seconds_for_workload}}
    def run_skl(bs):
        for i in range(0, WORKLOAD, bs): skl_model.predict_proba(Fbig[i:i + bs])
    infer["sklearn_cpu"] = {bs: timed(lambda: run_skl(bs), repeats=3)[0] for bs in BATCH_SIZES}
    for name, (m, dev) in torch_models.items():
        sync = torch.cuda.synchronize if dev.type == "cuda" else None
        infer[name] = {bs: timed(lambda: torch_predict(torch, m, Fbig, dev, bs, torch.float32),
                                 repeats=3, sync=sync)[0] for bs in BATCH_SIZES}
    hdr = "batch".ljust(7) + "".join(k.rjust(16) for k in infer)
    print(hdr + "    (microseconds per row)")
    for bs in BATCH_SIZES:
        print(str(bs).ljust(7) + "".join(f"{infer[k][bs]/WORKLOAD*1e6:16.2f}" for k in infer))
    res["inference_total_sec"] = {k: {str(b): v for b, v in d.items()} for k, d in infer.items()}

    # ================= 4. COST =================
    print("\n=== 4. COST ESTIMATE (CPU $%.4f/h, GPU $%.3f/h; edit prices at top of file) ===" % (CPU_PRICE_HR, GPU_PRICE_HR))
    cost = {}
    cpu_train = train["sklearn_model_only_cpu"]
    cost["train_cpu_sklearn_usd"] = cpu_train / 3600 * CPU_PRICE_HR
    if "torch_gpu" in train:
        cost["train_gpu_torch_usd"] = train["torch_gpu"] / 3600 * GPU_PRICE_HR
    best_cpu = min(infer["sklearn_cpu"].values()) / WORKLOAD
    cost["predict_cpu_usd_per_row"] = best_cpu / 3600 * CPU_PRICE_HR
    if "torch_gpu" in infer:
        best_gpu = min(infer["torch_gpu"].values()) / WORKLOAD
        cost["predict_gpu_usd_per_row"] = best_gpu / 3600 * GPU_PRICE_HR
        speedup = best_cpu / best_gpu
        cost["gpu_inference_speedup_vs_cpu"] = speedup
        cost["price_ratio_gpu_over_cpu"] = GPU_PRICE_HR / CPU_PRICE_HR
    for k, v in cost.items(): print(f"  {k:32}: {v:.3e}")
    if "gpu_inference_speedup_vs_cpu" in cost:
        ok = cost["gpu_inference_speedup_vs_cpu"] > cost["price_ratio_gpu_over_cpu"]
        print(f"  -> GPU is {'' if ok else 'NOT '}cost-effective: it must be faster than the price ratio "
              f"({cost['price_ratio_gpu_over_cpu']:.1f}x) to win on cost per prediction.")
    res["cost"] = cost

    # ================= save + log =================
    with open("week10_results.json", "w") as f: json.dump(res, f, indent=2, default=float)
    try:
        import mlflow
        mlflow.set_experiment(base.EXPERIMENT_NAME)
        with mlflow.start_run(run_name="week10-hardware-eval-champion"):
            mlflow.set_tags({"stage": "hardware-eval", "champion": champ_name, "cuda_available": str(has_gpu),
                             "gpu": hw["gpu"], "data_version": base.DATA_VERSION})
            mlflow.log_params({"repeats": REPEATS, "workload_rows": WORKLOAD, "changed_variable": "inference_batch_size",
                               "cpu_price_hr": CPU_PRICE_HR, "gpu_price_hr": GPU_PRICE_HR})
            for k, v in train.items(): mlflow.log_metric(f"train_sec_{k}", v)
            for k, (a, f1) in perf.items(): mlflow.log_metric(f"test_auc_{k}", a)
            for k, d in infer.items():
                for bs, v in d.items(): mlflow.log_metric(f"infer_us_per_row_{k}_bs{bs}", v / WORKLOAD * 1e6)
            mlflow.log_artifact("week10_results.json")
        print("\nLogged to MLflow as run 'week10-hardware-eval-champion'.")
    except Exception as e:
        print("\n(MLflow logging skipped:", type(e).__name__, ")")
    print("Saved week10_results.json  -> copy the tables above into your report.")


if __name__ == "__main__":
    main()