import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch        
from torch import nn
from torch.utils.data import DataLoader, Dataset

try:
    from codecarbon import EmissionsTracker 
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "CodeCarbon is required. Install it with: pip install codecarbon"
    ) from exc


WEATHER_FEATURES = [
    "temperature",
    "humidity",
    "pressure",
    "wind_speed",
    "precipitation",
]
 

@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std

    @classmethod
    def fit(cls, values: np.ndarray) -> "Standardizer":
        mean = values.mean(axis=0)
        std = values.std(axis=0)
        std[std == 0.0] = 1.0
        return cls(mean=mean, std=std)


@dataclass
class ExperimentResult:
    seq_len: int
    epochs: int
    batch_size: int
    hidden_size: int
    num_layers: int
    learning_rate: float
    seed: int
    target: str
    dataset_name: str
    train_mse: float
    val_mse: float
    val_mae: float
    test_mse: float
    test_rmse: float
    test_mae: float
    train_seconds: float
    energy_kwh: float
    emissions_kg: float
    device: str


class WeatherSequenceDataset(Dataset):
    def __init__(self, features: np.ndarray, targets: np.ndarray, seq_len: int) -> None:
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.features) - self.seq_len

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = index
        end = index + self.seq_len
        return self.features[start:end], self.targets[end]


class WeatherLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, output_size: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        return self.head(output[:, -1, :])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LSTM weather forecasting with CodeCarbon.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional CSV file with weather columns.")
    parser.add_argument(
        "--feature-cols",
        type=str,
        nargs="+",
        default=None,
        help="Optional feature columns for CSV input. Defaults to built-in weather columns if omitted.",
    )
    parser.add_argument("--seq-len", type=int, default=24, help="Input sequence length.")
    parser.add_argument("--target", type=str, default="temperature", help="Prediction target column.")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size.")
    parser.add_argument("--hidden-size", type=int, default=64, help="LSTM hidden size.")
    parser.add_argument("--num-layers", type=int, default=1, help="Number of LSTM layers.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--samples", type=int, default=5000, help="Synthetic samples if CSV is omitted.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_csv_data(
    csv_path: Path,
    target_name: str,
    feature_cols: List[str] | None = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("pandas is required for CSV input. Install it with: pip install pandas") from exc

    frame = pd.read_csv(csv_path)
    feature_names = feature_cols if feature_cols is not None else [name for name in WEATHER_FEATURES if name in frame.columns]
    if target_name not in frame.columns:
        raise SystemExit(f"Target column '{target_name}' was not found in {csv_path}.")
    missing_features = [name for name in feature_names if name not in frame.columns]
    if missing_features:
        raise SystemExit(
            f"Requested feature columns were not found in {csv_path}: {', '.join(missing_features)}"
        )
    if not feature_names:
        raise SystemExit(
            f"No weather feature columns found in {csv_path}. Expected any of: {', '.join(WEATHER_FEATURES)}"
        )

    features = frame[feature_names].to_numpy(dtype=np.float32)
    targets = frame[[target_name]].to_numpy(dtype=np.float32)
    return features, targets, feature_names


def generate_synthetic_weather(samples: int) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    time = np.arange(samples, dtype=np.float32)
    daily = np.sin(2 * np.pi * time / 24.0)
    weekly = np.sin(2 * np.pi * time / (24.0 * 7.0))
    noise = np.random.normal(0.0, 0.2, size=samples).astype(np.float32)

    temperature = 18.0 + 8.0 * daily + 3.0 * weekly + noise
    humidity = 60.0 - 10.0 * daily + np.random.normal(0.0, 1.0, size=samples).astype(np.float32)
    pressure = 1013.0 + 4.0 * weekly + np.random.normal(0.0, 0.8, size=samples).astype(np.float32)
    wind_speed = 6.0 + 2.0 * np.cos(2 * np.pi * time / 12.0) + np.random.normal(0.0, 0.4, size=samples).astype(np.float32)
    precipitation = np.clip(
        0.5 + 0.8 * (humidity > 66.0).astype(np.float32) + np.random.normal(0.0, 0.3, size=samples),
        a_min=0.0,
        a_max=None,
    ).astype(np.float32)

    features = np.stack(
        [temperature, humidity, pressure, wind_speed, precipitation],
        axis=1,
    ).astype(np.float32)
    targets = np.roll(temperature, -1).reshape(-1, 1).astype(np.float32)
    return features[:-1], targets[:-1], WEATHER_FEATURES.copy()


def split_series(features: np.ndarray, targets: np.ndarray) -> Tuple[np.ndarray, ...]:
    train_end = int(len(features) * 0.7)
    val_end = int(len(features) * 0.85)
    return (
        features[:train_end],
        targets[:train_end],
        features[train_end:val_end],
        targets[train_end:val_end],
        features[val_end:],
        targets[val_end:],
    )


def make_dataloaders(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    val_features: np.ndarray,
    val_targets: np.ndarray,
    test_features: np.ndarray,
    test_targets: np.ndarray,
    seq_len: int,
    batch_size: int,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_dataset = WeatherSequenceDataset(train_features, train_targets, seq_len)
    val_dataset = WeatherSequenceDataset(val_features, val_targets, seq_len)
    test_dataset = WeatherSequenceDataset(test_features, test_targets, seq_len)

    if min(len(train_dataset), len(val_dataset), len(test_dataset)) <= 0:
        raise SystemExit("Sequence length is too large for the dataset split sizes.")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    predictions = []
    labels = []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            total_loss += loss.item() * batch_x.size(0)
            predictions.append(preds.cpu())
            labels.append(batch_y.cpu())

    pred_tensor = torch.cat(predictions)
    label_tensor = torch.cat(labels)
    mae = torch.mean(torch.abs(pred_tensor - label_tensor)).item()
    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, mae


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
) -> Dict[str, float]:
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_state = None
    best_val = float("inf")
    best_metrics: Dict[str, float] = {"train_mse": float("inf"), "val_mse": float("inf"), "val_mae": float("inf")}

    tracker = EmissionsTracker(
        project_name="weather_lstm_experiment",
        measure_power_secs=1,
        log_level="error",
        save_to_file=False,
    )
    start_time = time.perf_counter()
    tracker.start()

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad(set_to_none=True)
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * batch_x.size(0)

        train_loss = total_train_loss / len(train_loader.dataset)
        val_loss, val_mae = evaluate(model, val_loader, criterion, device)
        print(
            f"Epoch {epoch:02d} | train_mse={train_loss:.4f} | "
            f"val_mse={val_loss:.4f} | val_mae={val_mae:.4f}"
        )

        if val_loss < best_val:
            best_val = val_loss
            best_metrics = {
                "train_mse": train_loss,
                "val_mse": val_loss,
                "val_mae": val_mae,
            }
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    emissions_kg = tracker.stop()
    energy_kwh = tracker.final_emissions_data.energy_consumed if tracker.final_emissions_data else None
    train_seconds = time.perf_counter() - start_time

    if best_state is not None:
        model.load_state_dict(best_state)

    print(f"Training emissions: {emissions_kg:.6f} kg CO2eq")
    if energy_kwh is not None:
        print(f"Training energy consumed: {energy_kwh:.6f} kWh")

    best_metrics["train_seconds"] = train_seconds
    best_metrics["energy_kwh"] = 0.0 if energy_kwh is None else float(energy_kwh)
    best_metrics["emissions_kg"] = float(emissions_kg)
    return best_metrics


def run_experiment(
    csv_path: Path | None,
    feature_cols: List[str] | None,
    seq_len: int,
    target: str,
    epochs: int,
    batch_size: int,
    hidden_size: int,
    num_layers: int,
    lr: float,
    samples: int,
    seed: int,
) -> ExperimentResult:
    set_seed(seed)

    if csv_path is not None:
        features, targets, feature_names = load_csv_data(csv_path, target, feature_cols)
        dataset_name = csv_path.name
        print(f"Loaded {len(features)} rows from {csv_path}")
    else:
        features, targets, feature_names = generate_synthetic_weather(samples)
        dataset_name = "synthetic_weather"
        print(f"Generated {len(features)} synthetic weather samples")

    (
        train_features,
        train_targets,
        val_features,
        val_targets,
        test_features,
        test_targets,
    ) = split_series(features, targets)

    feature_scaler = Standardizer.fit(train_features)
    target_scaler = Standardizer.fit(train_targets)

    train_features = feature_scaler.transform(train_features)
    val_features = feature_scaler.transform(val_features)
    test_features = feature_scaler.transform(test_features)

    train_targets = target_scaler.transform(train_targets)
    val_targets = target_scaler.transform(val_targets)
    test_targets = target_scaler.transform(test_targets)

    train_loader, val_loader, test_loader = make_dataloaders(
        train_features,
        train_targets,
        val_features,
        val_targets,
        test_features,
        test_targets,
        seq_len,
        batch_size,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WeatherLSTM(
        input_size=len(feature_names),
        hidden_size=hidden_size,
        num_layers=num_layers,
        output_size=1,
    ).to(device)

    print(
        f"Training on {device.type} | seq_len={seq_len} | "
        f"features={feature_names} | target={target}"
    )
    train_metrics = train_model(model, train_loader, val_loader, epochs, lr, device)

    test_mse, test_mae = evaluate(model, test_loader, nn.MSELoss(), device)
    test_rmse = float(np.sqrt(test_mse))
    print(f"Test MSE: {test_mse:.4f}")
    print(f"Test RMSE: {test_rmse:.4f}")
    print(f"Test MAE: {test_mae:.4f}")

    return ExperimentResult(
        seq_len=seq_len,
        epochs=epochs,
        batch_size=batch_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        learning_rate=lr,
        seed=seed,
        target=target,
        dataset_name=dataset_name,
        train_mse=train_metrics["train_mse"],
        val_mse=train_metrics["val_mse"],
        val_mae=train_metrics["val_mae"],
        test_mse=float(test_mse),
        test_rmse=test_rmse,
        test_mae=float(test_mae),
        train_seconds=train_metrics["train_seconds"],
        energy_kwh=train_metrics["energy_kwh"],
        emissions_kg=train_metrics["emissions_kg"],
        device=device.type,
    )


def main() -> None:
    args = build_parser().parse_args()
    run_experiment(
        csv_path=args.csv,
        feature_cols=args.feature_cols,
        seq_len=args.seq_len,
        target=args.target,
        epochs=args.epochs,
        batch_size=args.batch_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        lr=args.lr,
        samples=args.samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
