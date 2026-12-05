
import argparse
import json
import os
import time
import tracemalloc
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score


INPUT_DATA_PATH = r"C:\Studi Mandiri\Training Paralel AI\Data\HIGGS.csv"          
OUTPUT_DIR = r"C:\Studi Mandiri\Training Paralel AI\Hasil\hasil_paralel"               
OUTPUT_METRICS_FILENAME = "results_parallel.json"
MAX_ROWS = 1000000                           
N_ESTIMATORS = 100
MAX_DEPTH = 15
N_JOBS = -1                               


def get_peak_ram_mb(fallback_peak_bytes: int = 0) -> float:
    """Mengembalikan puncak penggunaan RAM dalam MB (kompatibel Linux, macOS, dan Windows)."""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)
    except ImportError:
        pass

    try:
        import resource
        usage_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if os.uname().sysname == "Darwin":
            return usage_kb / (1024 * 1024)
        return usage_kb / 1024
    except ImportError:
        return fallback_peak_bytes / (1024 * 1024)


def load_higgs_data(data_path: Path, max_rows: int | None = None):
    """Memuat dataset UCI HIGGS (kolom 0 = label, kolom 1..28 = 28 fitur numerik)."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"File '{data_path}' tidak ditemukan. "
            "Periksa INPUT_DATA_PATH atau unduh HIGGS.csv.gz dari https://archive.ics.uci.edu/ml/datasets/HIGGS"
        )

    print(f"[Paralel] Memuat data dari: {data_path} (max_rows={max_rows or 'semua'})...")
    t0 = time.perf_counter()
    df = pd.read_csv(
        data_path,
        header=None,
        nrows=max_rows,
        dtype=np.float32,
    )
    load_time = time.perf_counter() - t0

    y = df.iloc[:, 0].to_numpy(dtype=np.int8)
    X = df.iloc[:, 1:].to_numpy(dtype=np.float32)

    
    test_size = 200_000 if len(df) >= 1_000_000 else int(len(df) * 0.2)
    X_train, X_test = X[:-test_size], X[-test_size:]
    y_train, y_test = y[:-test_size], y[-test_size:]

    print(
        f"[Paralel] Data siap dalam {load_time:.2f} dtk | "
        f"Train: {len(X_train):,} baris | Test: {len(X_test):,} baris"
    )
    return X_train, X_test, y_train, y_test, load_time


def main():
    parser = argparse.ArgumentParser(description="Random Forest Paralel (n_jobs=-1) - UCI HIGGS")
    parser.add_argument("--data-path", type=str, default=INPUT_DATA_PATH, help="Lokasi file input HIGGS")
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR, help="Folder tujuan output")
    parser.add_argument("--max-rows", type=int, default=MAX_ROWS, help="Batasi jumlah baris untuk uji cepat")
    parser.add_argument("--n-estimators", type=int, default=N_ESTIMATORS, help="Jumlah pohon")
    parser.add_argument("--max-depth", type=int, default=MAX_DEPTH, help="Kedalaman maksimum pohon")
    parser.add_argument("--n-jobs", type=int, default=N_JOBS, help="Jumlah worker CPU paralel (-1 = semua core)")
    args = parser.parse_args()

    input_path = Path(args.data_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_json_path = output_dir / OUTPUT_METRICS_FILENAME

    cpu_count = os.cpu_count() or 1
    tracemalloc.start()
    X_train, X_test, y_train, y_test, load_time = load_higgs_data(input_path, args.max_rows)

    # Mode PARALEL: n_jobs=-1 memakai seluruh core CPU yang tersedia (atau sesuai N_JOBS)
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_split=10,
        random_state=42,
        n_jobs=args.n_jobs,
        verbose=0,
    )

    print(f"\n[Paralel] Memulai pelatihan Random Forest (n_jobs={args.n_jobs}, CPU tersedia={cpu_count})...")
    t_train_start = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t_train_start

    print("[Paralel] Mengevaluasi model pada test set...")
    t_eval_start = time.perf_counter()
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    eval_time = time.perf_counter() - t_eval_start

    _, tracemalloc_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    peak_ram_mb = get_peak_ram_mb(tracemalloc_peak)

    results = {
        "mode": "parallel",
        "n_jobs": args.n_jobs,
        "cpu_cores_available": cpu_count,
        "input_path": str(input_path.resolve()),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "load_time_sec": round(load_time, 4),
        "train_time_sec": round(train_time, 4),
        "eval_time_sec": round(eval_time, 4),
        "accuracy": round(float(acc), 6),
        "roc_auc": round(float(auc), 6),
        "peak_ram_mb": round(peak_ram_mb, 2),
    }

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== HASIL BENCHMARK RANDOM FOREST (PARALEL) ===")
    for k, v in results.items():
        print(f"  {k}: {v}")
    print(f"Metrik disimpan ke: {output_json_path.resolve()}")


if __name__ == "__main__":
    main()