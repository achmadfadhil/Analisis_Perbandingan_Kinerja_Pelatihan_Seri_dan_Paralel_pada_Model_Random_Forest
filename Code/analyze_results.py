

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


SERIAL_JSON_PATH = r"C:\Studi Mandiri\Training Paralel AI\Hasil\hasil_serial\results_serial.json"
PARALLEL_JSON_PATH = r"C:\Studi Mandiri\Training Paralel AI\Hasil\hasil_paralel\results_parallel.json"
OUTPUT_DIR = r"C:\Studi Mandiri\Training Paralel AI\Hasil\hasil_analisis"
OUTPUT_CHART_FILENAME = "comparison_chart.png"
OUTPUT_CSV_FILENAME = "comparison_summary.csv"



def resolve_worker_count(parallel_res: dict) -> int:
    """Menentukan jumlah worker CPU aktif dari konfigurasi n_jobs."""
    cores = int(parallel_res.get("cpu_cores_available", 1))
    n_jobs = int(parallel_res.get("n_jobs", -1))
    if n_jobs == -1:
        return max(1, cores)
    if n_jobs < -1:
        return max(1, cores + 1 + n_jobs)
    return max(1, n_jobs)


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"File '{path}' tidak ditemukan. Pastikan lokasi SERIAL_JSON_PATH / PARALLEL_JSON_PATH sudah benar."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Analisis Hasil Random Forest Seri vs Paralel")
    parser.add_argument("--serial-json", type=str, default=SERIAL_JSON_PATH, help="Path ke results_serial.json")
    parser.add_argument("--parallel-json", type=str, default=PARALLEL_JSON_PATH, help="Path ke results_parallel.json")
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR, help="Folder tujuan output grafik & CSV")
    args = parser.parse_args()

    serial_res = load_json(Path(args.serial_json))
    parallel_res = load_json(Path(args.parallel_json))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    chart_path = output_dir / OUTPUT_CHART_FILENAME
    csv_path = output_dir / OUTPUT_CSV_FILENAME

    # Ekstrak metrik utama
    t_load_s = float(serial_res["load_time_sec"])
    t_load_p = float(parallel_res["load_time_sec"])
    t_train_s = float(serial_res["train_time_sec"])
    t_train_p = float(parallel_res["train_time_sec"])
    t_eval_s = float(serial_res["eval_time_sec"])
    t_eval_p = float(parallel_res["eval_time_sec"])

    t_total_s = t_load_s + t_train_s + t_eval_s
    t_total_p = t_load_p + t_train_p + t_eval_p

    acc_s = float(serial_res.get("accuracy_percent", serial_res.get("accuracy", 0.0) * 100))
    acc_p = float(parallel_res.get("accuracy_percent", parallel_res.get("accuracy", 0.0) * 100))
    auc_s = float(serial_res["roc_auc"])
    auc_p = float(parallel_res["roc_auc"])
    ram_s = float(serial_res["peak_ram_mb"])
    ram_p = float(parallel_res["peak_ram_mb"])

    workers = resolve_worker_count(parallel_res)
    speedup_train = t_train_s / t_train_p if t_train_p > 0 else 0.0
    speedup_eval = t_eval_s / t_eval_p if t_eval_p > 0 else 0.0
    speedup_total = t_total_s / t_total_p if t_total_p > 0 else 0.0
    efficiency_pct = (speedup_train / workers) * 100.0 if workers > 0 else 0.0

    # Buat tabel perbandingan
    summary_df = pd.DataFrame([
        {"Metrik": "Worker CPU Aktif", "Seri": "1", "Paralel": f"{workers}", "Analisis": f"{workers}x core"},
        {"Metrik": "Waktu Muat Data (detik)", "Seri": f"{t_load_s:.2f}", "Paralel": f"{t_load_p:.2f}", "Analisis": "I/O seri"},
        {"Metrik": "Waktu Pelatihan (detik)", "Seri": f"{t_train_s:.2f}", "Paralel": f"{t_train_p:.2f}", "Analisis": f"Speedup {speedup_train:.2f}x"},
        {"Metrik": "Waktu Evaluasi (detik)", "Seri": f"{t_eval_s:.2f}", "Paralel": f"{t_eval_p:.2f}", "Analisis": f"Speedup {speedup_eval:.2f}x"},
        {"Metrik": "Total Waktu (detik)", "Seri": f"{t_total_s:.2f}", "Paralel": f"{t_total_p:.2f}", "Analisis": f"Speedup {speedup_total:.2f}x"},
        {"Metrik": "Efisiensi Paralel (%)", "Seri": "-", "Paralel": f"{efficiency_pct:.2f}%", "Analisis": "Speedup / Core"},
        {"Metrik": "Akurasi (%)", "Seri": f"{acc_s:.2f}%", "Paralel": f"{acc_p:.2f}%", "Analisis": f"Selisih {abs(acc_p - acc_s):.2f}%"},
        {"Metrik": "ROC-AUC", "Seri": f"{auc_s:.4f}", "Paralel": f"{auc_p:.4f}", "Analisis": f"Selisih {abs(auc_p - auc_s):.4f}"},
        {"Metrik": "Puncak RAM (MB)", "Seri": f"{ram_s:.2f}", "Paralel": f"{ram_p:.2f}", "Analisis": f"{ram_p - ram_s:+.2f} MB"},
    ])
    summary_df.to_csv(csv_path, index=False)

    print("\n=== TABEL ANALISIS PERBANDINGAN SERI VS PARALEL ===")
    print(summary_df.to_string(index=False))

    # Buat grafik perbandingan 2 panel
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.linewidth": 0.8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

    # Panel 1: Waktu Pelatihan & Evaluasi
    categories = ["Pelatihan\n(Training)", "Evaluasi\n(Testing)", "Total\n(termasuk Load)"]
    serial_times = [t_train_s, t_eval_s, t_total_s]
    parallel_times = [t_train_p, t_eval_p, t_total_p]

    x = range(len(categories))
    width = 0.35
    bars_s = ax1.bar([i - width / 2 for i in x], serial_times, width, label="Seri (n_jobs=1)", color="#64748b")
    bars_p = ax1.bar([i + width / 2 for i in x], parallel_times, width, label=f"Paralel ({workers} workers)", color="#2563eb")

    ax1.set_title("Perbandingan Waktu Eksekusi (Lebih Rendah Lebih Baik)", fontweight="bold", pad=26)
    ax1.set_ylabel("Waktu (detik)")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(categories)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=False)

    for bar in list(bars_s) + list(bars_p):
        h = bar.get_height()
        ax1.annotate(
            f"{h:.1f}s",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    # Panel 2: Ringkasan Speedup, Efisiensi, dan Konsistensi Akurasi
    metrics_labels = [f"Speedup\nPelatihan", "Efisiensi\nParalel", "Akurasi\nSeri", "Akurasi\nParalel"]
    # Plot Speedup di sumbu kiri & persentase di sumbu kanan agar skalanya terbaca jelas
    ax2_pct = ax2.twinx()

    bar_sp = ax2.bar([0], [speedup_train], width=0.5, color="#0ea5e9", label="Speedup (x)")
    bars_pct = ax2_pct.bar([1, 2, 3], [efficiency_pct, acc_s, acc_p], width=0.5, color=["#f59e0b", "#64748b", "#2563eb"])

    ax2.set_title("Speedup, Efisiensi & Konsistensi Akurasi", fontweight="bold", pad=12)
    ax2.set_ylabel("Speedup (kali)", color="#0284c7")
    ax2_pct.set_ylabel("Persentase (%)", color="#334155")
    ax2.set_xticks([0, 1, 2, 3])
    ax2.set_xticklabels(metrics_labels)
    ax2.set_ylim(0, max(speedup_train * 1.25, 2.0))
    ax2_pct.set_ylim(0, 115)
    ax2_pct.grid(axis="y", linestyle="--", alpha=0.4)

    for bar in bar_sp:
        h = bar.get_height()
        ax2.annotate(f"{h:.2f}x", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha="center", va="bottom", fontweight="bold", fontsize=9)

    for bar in bars_pct:
        h = bar.get_height()
        ax2_pct.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                         textcoords="offset points", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Analisis Kinerja Random Forest pada Dataset UCI HIGGS: Seri vs Paralel", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nTabel CSV disimpan ke : {csv_path.resolve()}")
    print(f"Grafik PNG disimpan ke: {chart_path.resolve()}")


if __name__ == "__main__":
    main()