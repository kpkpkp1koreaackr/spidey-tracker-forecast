"""Train and evaluate next-sighting models on the Kaggle Spidey Tracker dataset."""

import argparse
import copy
import json
import math
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch import nn

DATASET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/umuttuygurr/"
    "spidey-tracker-spiderman-dataset?datasetVersionNumber=2"
)
HISTORY_LENGTH = 5
EARTH_RADIUS_KM = 6371.0
ORIGIN = np.array([40.7, -74.0])
KM_PER_DEGREE = EARTH_RADIUS_KM * math.pi / 180
EAST_NORTH_SCALE = KM_PER_DEGREE * np.array([math.cos(math.radians(ORIGIN[0])), 1])


def load_sequences(path):
    if not path.exists():
        if path.suffix.lower() != ".zip":
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Kaggle dataset to {path}", flush=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp_path = Path(temp.name)
            try:
                with urllib.request.urlopen(DATASET_URL, timeout=60) as response:
                    shutil.copyfileobj(response, temp)
                temp.close()
                with zipfile.ZipFile(temp_path) as archive:
                    member = sequence_member(archive)
                    with archive.open(member) as stream:
                        frame = pd.read_csv(stream)
                temp_path.replace(path)
                return frame
            finally:
                temp_path.unlink(missing_ok=True)

    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive, archive.open(sequence_member(archive)) as stream:
            return pd.read_csv(stream)
    return pd.read_csv(path)


def sequence_member(archive):
    members = [name for name in archive.namelist() if Path(name).name == "forecast_sequences.csv"]
    if len(members) != 1:
        raise ValueError("Expected one forecast_sequences.csv in the dataset ZIP.")
    return members[0]


def prepare_sequences(frame):
    frame = frame.copy()
    frame["target_timestamp"] = pd.to_datetime(frame["target_timestamp"], format="ISO8601", utc=True)
    sequence_numbers = frame["sequence_id"].str.extract(r"^SEQ_(\d+)$", expand=False)
    frame["sequence_number"] = sequence_numbers.astype(int)
    frame = frame.sort_values("sequence_number").reset_index(drop=True)

    coordinates = np.stack([
        frame[[f"hist_t-{step}_lat", f"hist_t-{step}_lon"]].to_numpy(dtype=float)
        for step in range(HISTORY_LENGTH, 0, -1)
    ], axis=1)
    times = frame[
        [f"hist_t-{step}_hours_before_target" for step in range(HISTORY_LENGTH, 0, -1)]
    ].to_numpy(dtype=float)
    targets = frame[["target_latitude", "target_longitude"]].to_numpy(dtype=float)

    if not all(np.isfinite(values).all() for values in (coordinates, times, targets)):
        raise ValueError("Expected finite coordinates and time offsets.")
    if not (
        np.all(np.diff(frame["sequence_number"]) == 1)
        and frame["target_timestamp"].is_monotonic_increasing
        and np.array_equal(coordinates[1:, :-1], coordinates[:-1, 1:])
        and np.array_equal(coordinates[1:, -1], targets[:-1])
    ):
        raise ValueError("Expected consecutive, chronologically ordered sliding windows.")

    return frame, coordinates, times, targets


def chronological_split(frame):
    labels = frame["split"].to_numpy()
    test_start = int(np.count_nonzero(labels == "train"))
    if not (0 < test_start < len(frame) and (labels[:test_start] == "train").all()
            and (labels[test_start:] == "test").all()):
        raise ValueError("Expected a contiguous Kaggle train period followed by a test period.")

    timestamps = frame["target_timestamp"]
    if timestamps.iloc[test_start - 1] >= timestamps.iloc[test_start]:
        raise ValueError("Kaggle train and test periods must have disjoint target times.")
    validation_start = math.floor(test_start * 0.80)
    validation_start = timestamps.searchsorted(timestamps.iloc[validation_start], side="left")

    # Window i contains events i through i+5. Drop the first five windows on
    # the later side so its first history event follows the earlier last target.
    train = np.arange(validation_start)
    validation = np.arange(validation_start + HISTORY_LENGTH, test_start)
    test = np.arange(test_start + HISTORY_LENGTH, len(frame))
    if any(len(indices) == 0 for indices in (train, validation, test)):
        raise ValueError("Too few windows to make three non-overlapping periods.")
    return {"train": train, "validation": validation, "test": test}


def to_east_north(latlon):
    return (latlon - ORIGIN)[..., ::-1] * EAST_NORTH_SCALE


def to_latlon(east_north):
    return (east_north / EAST_NORTH_SCALE)[..., ::-1] + ORIGIN


def observation_features(coordinates, hours_before_target):
    # The unknown target time cancels when both offsets use the same reference.
    hours_before_last = hours_before_target - hours_before_target[:, -1:]
    return np.concatenate([to_east_north(coordinates), hours_before_last[..., None]], axis=-1)


def errors_km(actual, predicted):
    actual_rad, predicted_rad = np.radians(actual), np.radians(predicted)
    delta_lat, delta_lon = (predicted_rad - actual_rad).T
    a = (np.sin(delta_lat / 2) ** 2
         + np.cos(actual_rad[:, 0]) * np.cos(predicted_rad[:, 0]) * np.sin(delta_lon / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


class SightingGRU(nn.Module):
    def __init__(self, hidden_size=64):
        super().__init__()
        self.gru = nn.GRU(input_size=3, hidden_size=hidden_size, batch_first=True)
        self.output = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, observations):
        _, final_hidden = self.gru(observations)
        return self.output(final_hidden[-1])


@torch.inference_mode()
def predict_gru(model, features, batch_size):
    model.eval()
    return np.concatenate([model(batch).numpy() for batch in features.split(batch_size)])


def fit_gru(train_x, train_y, validation_x, validation_last, validation_targets, args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    model = SightingGRU()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    train_x = torch.from_numpy(train_x)
    train_y = torch.as_tensor(train_y, dtype=torch.float32)
    validation_x = torch.from_numpy(validation_x)

    best_error = float("inf")
    best_weights = None
    best_epoch = 0
    history = []
    patience = 7
    for epoch in range(1, args.epochs + 1):
        model.train()
        for indices in torch.randperm(len(train_x)).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            residual = model(train_x[indices]) - train_y[indices]
            # Smooth the norm close to zero while keeping the loss in km.
            loss = torch.sqrt(residual.square().sum(dim=1) + 0.1 ** 2).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        offsets = predict_gru(model, validation_x, args.batch_size)
        predicted = to_latlon(validation_last + offsets)
        error = float(errors_km(validation_targets, predicted).mean())
        history.append(error)
        print(f"Epoch {epoch:02d}  validation mean: {error:.4f} km", flush=True)
        if error < best_error:
            best_error = error
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= patience:
            break

    if best_weights is None:
        raise RuntimeError("GRU training produced no finite validation score.")
    model.load_state_dict(best_weights)
    return model, best_epoch, history


def write_map(path, training_points, histories, actual, predictions, test_ids, distances):
    # Equal-aspect local coordinates preserve the relative geography without a basemap.
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.5))
    fig.patch.set_facecolor("#f6f8fb")
    fig.subplots_adjust(left=0.085, right=0.975, top=0.82, bottom=0.16, hspace=0.45, wspace=0.26)
    fig.text(0.085, 0.949, "Spidey Tracker | Next sighting forecasts", fontsize=24,
             color="#172b45", fontweight="bold")
    fig.text(0.085, 0.899, "Six test cases spanning the GRU error distribution",
             fontsize=12, color="#455b72")

    ordered = np.argsort(distances, kind="stable")
    quantiles = [0.05, 0.25, 0.50, 0.75, 0.90, 0.99]
    cases = ordered[np.rint(np.array(quantiles) * (len(ordered) - 1)).astype(int)]
    background = to_east_north(training_points)
    observed_cases = to_east_north(histories[cases])
    actual_cases = to_east_north(actual[cases])
    predicted_cases = to_east_north(predictions[cases])
    points = np.vstack([background, observed_cases.reshape(-1, 2), actual_cases, predicted_cases])
    lower, upper = points.min(axis=0) - 1, points.max(axis=0) + 1
    history_color, actual_color, predicted_color = "#294f85", "#007358", "#ba3d2b"

    for ax, case, quantile, observed, target, forecast in zip(
        axes.flat, cases, quantiles, observed_cases, actual_cases, predicted_cases
    ):
        ax.set_facecolor("white")
        ax.scatter(*background[::4].T, s=3, color="#b8c4d0", alpha=0.23, linewidths=0)
        ax.plot(*observed.T, color=history_color, linewidth=1.5, marker="o", markersize=3)
        ax.scatter(*observed[-1], s=42, color=history_color, edgecolor="white", zorder=4)
        ax.plot(*np.stack([observed[-1], forecast]).T, color=predicted_color,
                linestyle="--", linewidth=1.15)
        ax.scatter(*target, s=75, marker="*", color=actual_color, edgecolor="white",
                   linewidth=0.5, zorder=5)
        ax.scatter(*forecast, s=44, marker="X", color=predicted_color, edgecolor="white",
                   linewidth=0.5, zorder=5)
        ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), aspect="equal")
        ax.set_title(f"{test_ids[case]}  |  {quantile:.0%} rank  |  {distances[case]:.2f} km",
                     loc="left", fontsize=9, color="#172b45", pad=8)
        ax.grid(color="#e7ecf3", linewidth=0.65)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8, colors="#455b72")
        for spine in ax.spines.values():
            spine.set_color("#cad5e0")

    fig.supxlabel("East from map origin (km)", y=0.110, color="#455b72", fontsize=10)
    fig.supylabel("North from map origin (km)", x=0.033, color="#455b72", fontsize=10)
    legend = [
        Line2D([], [], color="#b8c4d0", marker=".", linestyle="", label="Training sightings"),
        Line2D([], [], color=history_color, marker="o", label="Past 5 sightings"),
        Line2D([], [], color=actual_color, marker="*", linestyle="", label="Actual next sighting"),
        Line2D([], [], color=predicted_color, marker="X", linestyle="--", label="GRU prediction"),
    ]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.055),
               ncol=4, frameon=False, fontsize=10)
    fig.text(0.085, 0.025, "Synthetic city  •  Local map origin 40.7° N, 74.0° W",
             fontsize=9, color="#455b72")
    fig.savefig(path, dpi=165, facecolor=fig.get_facecolor())
    plt.close(fig)


def run(args):
    frame, coordinates, times, targets = prepare_sequences(load_sequences(args.data))
    split = chronological_split(frame)
    train, validation, test = (split[name] for name in ("train", "validation", "test"))
    print("Windows after boundary purges:", {name: len(rows) for name, rows in split.items()})

    raw_features = observation_features(coordinates, times)
    last = coordinates[:, -1]
    last_xy = to_east_north(last)
    target_offsets = to_east_north(targets) - last_xy

    # Model selection uses only the validation rows. Both scalers fit on train only.
    ridge_input = raw_features.reshape(len(frame), -1)
    ridge_scaler = StandardScaler().fit(ridge_input[train])
    ridge_features = ridge_scaler.transform(ridge_input)
    ridge_trials = {}
    for alpha in (0.1, 1, 10, 100, 1000):
        model = Ridge(alpha=alpha).fit(ridge_features[train], target_offsets[train])
        predicted = to_latlon(last_xy[validation] + model.predict(ridge_features[validation]))
        ridge_trials[alpha] = float(errors_km(targets[validation], predicted).mean())
    best_alpha = min(ridge_trials, key=ridge_trials.get)
    ridge = Ridge(alpha=best_alpha).fit(ridge_features[train], target_offsets[train])

    scaler = StandardScaler().fit(raw_features[train].reshape(-1, 3))
    gru_input = scaler.transform(raw_features.reshape(-1, 3)).reshape(raw_features.shape)
    gru_input = gru_input.astype(np.float32)
    net, best_epoch, history = fit_gru(
        gru_input[train], target_offsets[train], gru_input[validation],
        last_xy[validation], targets[validation], args,
    )

    result_dir = args.output
    result_dir.mkdir(parents=True, exist_ok=True)
    results = []
    test_predictions = frame.loc[test, [
        "sequence_id", "target_timestamp", "target_latitude", "target_longitude"
    ]].copy()
    for split_name, indices in (("validation", validation), ("test", test)):
        predictions = {
            "last_position": last[indices],
            "ridge": to_latlon(last_xy[indices] + ridge.predict(ridge_features[indices])),
            "gru": to_latlon(last_xy[indices] + predict_gru(
                net, torch.from_numpy(gru_input[indices]), args.batch_size
            )),
        }
        for name, predicted in predictions.items():
            distance = errors_km(targets[indices], predicted)
            results.append({
                "split": split_name,
                "model": name,
                "n": len(indices),
                "mean_km": distance.mean(),
                "median_km": np.median(distance),
                "p90_km": np.percentile(distance, 90),
            })
            if split_name == "test":
                test_predictions[f"{name}_lat"] = predicted[:, 0]
                test_predictions[f"{name}_lon"] = predicted[:, 1]
                test_predictions[f"{name}_error_km"] = distance

    metrics = pd.DataFrame(results)
    metrics.to_csv(result_dir / "metrics.csv", index=False, float_format="%.6f")
    test_predictions.to_csv(result_dir / "test_predictions.csv", index=False, float_format="%.8f")
    write_map(
        result_dir / "prediction_map.png", last[train], coordinates[test], targets[test],
        test_predictions[["gru_lat", "gru_lon"]].to_numpy(),
        test_predictions["sequence_id"].to_numpy(), test_predictions["gru_error_km"].to_numpy(),
    )

    torch.save({
        "state_dict": net.state_dict(),
        "feature_mean": torch.tensor(scaler.mean_),
        "feature_scale": torch.tensor(scaler.scale_),
    }, result_dir / "gru.pt")
    run_info = {
        "seed": args.seed,
        "threads": args.threads,
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "ridge_alpha": best_alpha,
        "ridge_validation_mean_km": ridge_trials,
        "gru_best_epoch": best_epoch,
        "gru_validation_mean_km_by_epoch": history,
        "splits": {
            name: {
                "n": len(rows),
                "first_sequence_id": frame.iloc[rows[0]]["sequence_id"],
                "last_sequence_id": frame.iloc[rows[-1]]["sequence_id"],
                "first_target": frame.iloc[rows[0]]["target_timestamp"].isoformat(),
                "last_target": frame.iloc[rows[-1]]["target_timestamp"].isoformat(),
            }
            for name, rows in split.items()
        },
    }
    (result_dir / "run.json").write_text(json.dumps(run_info, indent=2) + "\n")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/spidey-tracker-v2.zip"),
                        help="Dataset ZIP or forecast_sequences.csv")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("--epochs, --batch-size, and --threads must be positive")
    run(args)


if __name__ == "__main__":
    main()
