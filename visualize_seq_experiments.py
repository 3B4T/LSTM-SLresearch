import argparse
import sys
from dataclasses import asdict
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from test_ai import ExperimentResult, run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run multiple LSTM sequence-length experiments and visualize accuracy and energy."
    )
    parser.add_argument("--csv", type=Path, required=True, help="Weather CSV file.")
    parser.add_argument("--target", type=str, default="temperature", help="Prediction target column.")
    parser.add_argument(
        "--feature-cols",
        type=str,
        nargs="+",
        default=None,
        help="Optional feature columns for CSV input.",
    )
    parser.add_argument(
        "--seq-lens",
        type=int,
        nargs="+",
        default=[6, 24, 72, 168],
        help="Sequence lengths to compare.",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs for each run.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for each run.")
    parser.add_argument("--hidden-size", type=int, default=64, help="LSTM hidden size.")
    parser.add_argument("--num-layers", type=int, default=1, help="Number of LSTM layers.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("seq_experiment_outputs"),
        help="Directory to store CSV results and plots.",
    )
    return parser


def save_results(results: List[ExperimentResult], output_dir: Path) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([asdict(result) for result in results]).sort_values("seq_len")
    csv_path = output_dir / "sequence_length_results.csv"
    frame.to_csv(csv_path, index=False)
    print(f"Saved result table to {csv_path}")
    return frame


def plot_line(frame: pd.DataFrame, output_dir: Path, y_col: str, y_label: str, title: str, filename: str) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(frame["seq_len"], frame[y_col], marker="o", linewidth=2)
    plt.xticks(frame["seq_len"])
    plt.xlabel("Sequence Length")
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    path = output_dir / filename
    plt.savefig(path, dpi=160)
    plt.close()
    print(f"Saved plot to {path}")


def plot_energy_accuracy(frame: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(8, 5))
    scatter = plt.scatter(
        frame["energy_kwh"],
        frame["test_mae"],
        c=frame["seq_len"],
        s=90,
        cmap="viridis",
    )
    for _, row in frame.iterrows():
        plt.annotate(
            f"seq={int(row['seq_len'])}",
            (row["energy_kwh"], row["test_mae"]),
            textcoords="offset points",
            xytext=(6, 6),
        )
    cbar = plt.colorbar(scatter)
    cbar.set_label("Sequence Length")
    plt.xlabel("Training Energy (kWh)")
    plt.ylabel("Test MAE")
    plt.title("Energy vs Accuracy Tradeoff")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    path = output_dir / "energy_vs_accuracy.png"
    plt.savefig(path, dpi=160)
    plt.close()
    print(f"Saved plot to {path}")


def plot_summary_dashboard(frame: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    seq = frame["seq_len"]

    axes[0, 0].plot(seq, frame["test_mae"], marker="o", linewidth=2, color="#d1495b")
    axes[0, 0].set_title("Accuracy: Test MAE")
    axes[0, 0].set_xlabel("Sequence Length")
    axes[0, 0].set_ylabel("MAE")

    axes[0, 1].plot(seq, frame["test_rmse"], marker="o", linewidth=2, color="#00798c")
    axes[0, 1].set_title("Accuracy: Test RMSE")
    axes[0, 1].set_xlabel("Sequence Length")
    axes[0, 1].set_ylabel("RMSE")

    axes[1, 0].bar(seq.astype(str), frame["energy_kwh"], color="#edae49")
    axes[1, 0].set_title("Training Energy")
    axes[1, 0].set_xlabel("Sequence Length")
    axes[1, 0].set_ylabel("kWh")

    axes[1, 1].bar(seq.astype(str), frame["train_seconds"], color="#66a182")
    axes[1, 1].set_title("Training Time")
    axes[1, 1].set_xlabel("Sequence Length")
    axes[1, 1].set_ylabel("Seconds")

    for ax in axes.flat:
        ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle("LSTM Sequence Length Comparison", fontsize=14)
    fig.tight_layout()
    path = output_dir / "sequence_length_dashboard.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"Saved plot to {path}")


def main() -> None:
    args = build_parser().parse_args()
    results: List[ExperimentResult] = []

    for seq_len in args.seq_lens:
        print(f"\n=== Running experiment for sequence length {seq_len} ===")
        result = run_experiment(
            csv_path=args.csv,
            feature_cols=args.feature_cols,
            seq_len=seq_len,
            target=args.target,
            epochs=args.epochs,
            batch_size=args.batch_size,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            lr=args.lr,
            samples=0,
            seed=args.seed,
        )
        results.append(result)

    frame = save_results(results, args.output_dir)
    plot_line(
        frame,
        args.output_dir,
        y_col="test_mae",
        y_label="Test MAE",
        title="Sequence Length vs Test MAE",
        filename="sequence_vs_test_mae.png",
    )
    plot_line(
        frame,
        args.output_dir,
        y_col="test_rmse",
        y_label="Test RMSE",
        title="Sequence Length vs Test RMSE",
        filename="sequence_vs_test_rmse.png",
    )
    plot_line(
        frame,
        args.output_dir,
        y_col="energy_kwh",
        y_label="Training Energy (kWh)",
        title="Sequence Length vs Training Energy",
        filename="sequence_vs_energy.png",
    )
    plot_energy_accuracy(frame, args.output_dir)
    plot_summary_dashboard(frame, args.output_dir)


if __name__ == "__main__":
    main()
