"""Run reproducible CPU comparisons for next-sighting and verification models."""

import argparse
import copy
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score, brier_score_loss, f1_score, precision_recall_curve, roc_auc_score,
)
from sklearn.neighbors import BallTree
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

from forecast import (
    EARTH_RADIUS_KM, HISTORY_LENGTH, SightingGRU, chronological_split, errors_km, load_sequences,
    observation_features, prepare_sequences, to_east_north, to_latlon,
)

SEEDS = (42, 17)
CATEGORIES = ["borough", "district", "report_type", "movement_direction",
              "weather_condition", "report_source"]
BINARY = ["photo_evidence", "video_evidence", "audio_evidence"]
CONTINUOUS = ["latitude", "longitude", "unique_source_count", "visibility_m",
              "crowd_density_score", "location_spread_m", "hour_sin", "hour_cos"]
MOTION = ["estimated_speed_kmh", "estimated_altitude_m"]


def read_table(path, filename):
    with ZipFile(path) as archive:
        members = [name for name in archive.namelist() if Path(name).name == filename]
        if len(members) != 1:
            raise ValueError(f"Expected one {filename} in the dataset ZIP.")
        with archive.open(members[0]) as stream:
            return pd.read_csv(stream)


def ordered_route_times(frame, histories, targets, sightings):
    verified = sightings.loc[sightings.is_verified.eq(1)]
    timestamps = pd.to_datetime(verified.timestamp, format="ISO8601", utc=True)
    actual = pd.DataFrame({
        "time": timestamps.array.asi8,
        "lat": verified.latitude.to_numpy(),
        "lon": verified.longitude.to_numpy(),
    })
    ordered_time = np.sort(actual.time)
    if not np.array_equal(ordered_time[HISTORY_LENGTH:], frame.target_timestamp.array.asi8):
        raise ValueError("Verified sighting times do not match the forecast windows.")
    ordered_points = np.vstack([histories[0], targets])
    expected = pd.DataFrame({"time": ordered_time, "lat": ordered_points[:, 0],
                             "lon": ordered_points[:, 1]})
    # The order of distinct positions within equal timestamps can differ.
    keys = ["time", "lat", "lon"]
    if not actual.sort_values(keys).reset_index(drop=True).equals(
        expected.sort_values(keys).reset_index(drop=True)
    ):
        raise ValueError("Verified sighting coordinates do not match the forecast windows.")
    return ordered_time


def exact_history_hours(frame, histories, targets, sightings):
    ordered_time = ordered_route_times(frame, histories, targets, sightings)
    times = np.lib.stride_tricks.sliding_window_view(ordered_time, HISTORY_LENGTH + 1)[:, :-1]
    return (times[:, -1:] - times) / (3600 * 10**9)


def route_inputs(histories, original_times, exact_hours):
    rounded = observation_features(histories, original_times)
    positions = to_east_north(histories)
    anchor = np.broadcast_to(positions[:, -1:, :], positions.shape)
    return {
        "rounded_absolute": rounded,
        "exact_absolute": np.concatenate([positions, exact_hours[..., None]], axis=2),
        "exact_relative": np.concatenate(
            [positions - anchor, np.log1p(exact_hours * 60)[..., None], anchor], axis=2
        ),
    }


class RouteGRU(SightingGRU):
    def __init__(self, width):
        super().__init__()
        if width != 3:
            self.gru = nn.GRU(width, self.gru.hidden_size, batch_first=True)


class TemporalCNN(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv1 = nn.Conv1d(width, 32, 3)
        self.conv2 = nn.Conv1d(32, 32, 3)
        self.head = nn.Linear(32, 2)

    def forward(self, data):
        steps = data.transpose(1, 2)
        for conv in (self.conv1, self.conv2):
            steps = torch.relu(conv(nn.functional.pad(steps, (2, 0))))
        return self.head(steps[:, :, -1])


class ResidualMLP(nn.Module):
    def __init__(self, width, auxiliary_classes=0, dropout=0.15):
        super().__init__()
        self.input = nn.Linear(width, 96)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 96), nn.ReLU(),
                          nn.Dropout(dropout), nn.Linear(96, 96))
            for _ in range(2)
        ])
        self.output = nn.Linear(96, 1)
        self.auxiliary = nn.Linear(96, auxiliary_classes) if auxiliary_classes else None

    def forward(self, data):
        hidden = self.input(data)
        for block in self.blocks:
            hidden = hidden + block(hidden)
        hidden = torch.relu(hidden)
        primary = self.output(hidden)
        if self.auxiliary is None:
            return primary
        return torch.cat([primary, self.auxiliary(hidden)], dim=1)


def mlp(width):
    return nn.Sequential(nn.Linear(width, 96), nn.ReLU(), nn.Dropout(0.15),
                         nn.Linear(96, 48), nn.ReLU(), nn.Linear(48, 1))


@torch.inference_mode()
def neural_predict(model, inputs, batch_size):
    model.eval()
    return np.concatenate([model(batch).numpy() for batch in inputs.split(batch_size)])


def fit_neural(new_model, features, targets, split, seed, args, loss, validation_score):
    torch.manual_seed(seed)
    model = new_model()
    train, validation = split["train"], split["validation"]
    x_train = torch.as_tensor(features[train], dtype=torch.float32)
    x_validation = torch.as_tensor(features[validation], dtype=torch.float32)
    y_train = torch.as_tensor(targets[train], dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    best_score, best_epoch, best_state = -np.inf, 0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in torch.randperm(len(train)).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss(model(x_train[batch]), y_train[batch]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        score = validation_score(neural_predict(model, x_validation, args.batch_size))
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= args.patience:
            break
    if best_state is None:
        raise ValueError("No finite validation score during training.")
    model.load_state_dict(best_state)
    return model, best_epoch, epoch


def route_rows(model, variant, seed, best, epochs, elapsed, split, targets, predicted):
    rows = []
    for partition in ("validation", "test"):
        errors = errors_km(targets[split[partition]], predicted[partition])
        rows.append(dict(model=model, preprocessing=variant, seed=seed, split=partition,
                         n=len(errors), mean_km=errors.mean(), median_km=np.median(errors),
                         p90_km=np.percentile(errors, 90), best_epoch=best,
                         epochs=epochs, fit_seconds=elapsed))
    return rows


def run_route(args):
    frame, histories, times, targets = prepare_sequences(load_sequences(args.data))
    sightings = read_table(args.data, "sightings.csv")
    exact_hours = exact_history_hours(frame, histories, targets, sightings)
    split = chronological_split(frame)
    train = split["train"]
    evaluation = {name: split[name] for name in ("validation", "test")}
    last = to_east_north(histories[:, -1])
    offsets = to_east_north(targets) - last
    rows = route_rows("last_position", "none", None, None, None, None, split, targets,
                      {name: histories[ids, -1] for name, ids in evaluation.items()})

    def route_loss(pred, truth):
        residual = pred - truth
        return torch.sqrt(residual.square().sum(dim=1) + 0.1**2).mean()

    validation = split["validation"]
    for variant, raw in route_inputs(histories, times, exact_hours).items():
        scaler = StandardScaler().fit(raw[train].reshape(-1, raw.shape[-1]))
        features = scaler.transform(raw.reshape(-1, raw.shape[-1])).reshape(raw.shape)
        flat = features.reshape(len(frame), -1)
        ridge_candidates = [Ridge(alpha=alpha).fit(flat[train], offsets[train])
                            for alpha in (0.1, 1, 10, 100, 1000)]
        ridge = min(ridge_candidates, key=lambda model: errors_km(
            targets[validation], to_latlon(last[validation] + model.predict(flat[validation]))
        ).mean())
        rows.extend(route_rows("ridge", variant, None, None, None, None, split, targets,
                               {name: to_latlon(last[ids] + ridge.predict(flat[ids]))
                                for name, ids in evaluation.items()}))

        width = raw.shape[-1]
        model_factories = {
            "route_mlp": lambda: nn.Sequential(
                nn.Flatten(), nn.Linear(HISTORY_LENGTH * width, 96), nn.ReLU(),
                nn.Linear(96, 48), nn.ReLU(), nn.Linear(48, 2)
            ),
            "gru": lambda: RouteGRU(width),
            "temporal_cnn": lambda: TemporalCNN(width),
        }
        for model_name, factory in model_factories.items():
            for seed in SEEDS:
                started = time.perf_counter()
                model, best, epochs = fit_neural(
                    factory, features, offsets, split, seed, args, route_loss,
                    lambda pred: -errors_km(targets[validation],
                                            to_latlon(last[validation] + pred)).mean(),
                )
                elapsed = time.perf_counter() - started
                predicted = {
                    name: to_latlon(last[ids] + neural_predict(
                        model, torch.as_tensor(features[ids], dtype=torch.float32), args.batch_size
                    ))
                    for name, ids in evaluation.items()
                }
                rows.extend(route_rows(model_name, variant, seed, best, epochs, elapsed,
                                       split, targets, predicted))
                print(f"route {model_name} {variant} seed={seed} epoch={best} "
                      f"validation={rows[-2]['mean_km']:.4f}", flush=True)
    return rows, frame.target_timestamp, split


def verification_split(frame):
    timestamp = pd.to_datetime(frame.timestamp, format="ISO8601", utc=True)
    frame = frame.assign(timestamp=timestamp).sort_values(
        ["timestamp", "sighting_id"]
    ).reset_index(drop=True)
    ts = frame.timestamp
    val, test = [int(ts.searchsorted(ts.iloc[int(len(ts) * fraction)]))
                 for fraction in (0.70, 0.85)]
    return frame, {"train": np.arange(val), "validation": np.arange(val, test),
                   "test": np.arange(test, len(frame))}


def gated_measurement(values, train, transform):
    observed = np.isfinite(values)
    transformed = transform(values[observed])
    fit = transform(values[train][observed[train]])
    out = np.zeros(len(values))
    out[observed] = (transformed - fit.mean()) / max(fit.std(), 1e-12)
    return np.column_stack([out, observed])


def measurement_bands(column, train):
    observed = column.notna()
    edges = column.iloc[train].quantile([0.2, 0.4, 0.6, 0.8]).unique()
    buckets = np.searchsorted(edges, column[observed].to_numpy(), side="right")
    result = np.full(len(column), "not_applicable", dtype=object)
    result[observed] = [f"observed_{bucket}" for bucket in buckets]
    if column.name != "mean_photo_quality":
        result[column.eq(0)] = "observed_zero"
    return result


def verification_inputs(frame, train):
    angle = 2 * np.pi * (frame.timestamp.dt.hour + frame.timestamp.dt.minute / 60) / 24
    continuous = frame.assign(hour_sin=np.sin(angle), hour_cos=np.cos(angle))[CONTINUOUS]
    numeric = StandardScaler().fit(continuous.iloc[train]).transform(continuous)
    cats = frame[CATEGORIES]
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    base = np.column_stack([numeric, frame[BINARY].astype(float),
                            categorical.fit(cats.iloc[train]).transform(cats)])

    def motion(transform):
        return [gated_measurement(frame[name].to_numpy(), train, transform) for name in MOTION]

    log = np.column_stack([base, *motion(np.log1p)])
    bands = np.column_stack([measurement_bands(frame[name], train) for name in MOTION])
    band_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    photo_quality = frame.mean_photo_quality.where(frame.photo_evidence).to_numpy()
    quality = gated_measurement(photo_quality, train, lambda x: x)
    return {
        "metadata_only": base,
        "motion_raw": np.column_stack([base, *motion(lambda x: x)]),
        "motion_log": log,
        "motion_bands": np.column_stack([base, band_encoder.fit(bands[train]).transform(bands)]),
        "motion_log_photo": np.column_stack([log, quality]),
        "native_missing": np.column_stack([base, frame[MOTION].to_numpy()]),
    }


def past_crime_counts(sightings, crimes):
    sight_ns = sightings.timestamp.array.asi8
    crime_time = pd.to_datetime(crimes.timestamp, format="ISO8601", utc=True)
    crime_ns = crime_time.array.asi8
    radius = 3 / EARTH_RADIUS_KM
    lookback = 90 * 60 * 10**9
    window_available = sight_ns >= crime_ns.min() + lookback
    counts = np.zeros(len(sightings), dtype=int)
    coordinates = np.radians(sightings[["latitude", "longitude"]].to_numpy())
    tree = BallTree(np.radians(crimes[["latitude", "longitude"]].to_numpy()), metric="haversine")
    for start in range(0, len(coordinates), 1024):
        neighbours = tree.query_radius(coordinates[start:start + 1024], r=radius)
        for index, candidates in enumerate(neighbours, start):
            if window_available[index]:
                past = sight_ns[index] - crime_ns[candidates]
                counts[index] = np.count_nonzero((past >= 0) & (past <= lookback))
    return np.column_stack([np.log1p(counts), window_available])


def verification_rows(model, variant, seed, best, epochs, elapsed, split, frame, labels, prob):
    val = split["validation"]
    precision, recall, thresholds = precision_recall_curve(labels[val], prob["validation"])
    denom = np.maximum(precision[:-1] + recall[:-1], np.finfo(float).eps)
    threshold = thresholds[np.argmax(2 * precision[:-1] * recall[:-1] / denom)]
    rows = []
    for partition in ("validation", "test"):
        ids, scores = split[partition], prob[partition]
        subset = frame.iloc[ids]
        cohorts = {
            "all": np.ones(len(ids), dtype=bool),
            "photo": subset.photo_evidence.to_numpy(),
            "no_photo": ~subset.photo_evidence.to_numpy(),
            "street": subset.report_type.eq("street").to_numpy(),
            "stationary": subset.report_type.eq("stationary").to_numpy(),
        }
        for cohort, mask in cohorts.items():
            y, p = labels[ids][mask], scores[mask]
            rows.append(dict(model=model, preprocessing=variant, seed=seed, split=partition,
                             cohort=cohort, n=len(y), prevalence=y.mean(),
                             roc_auc=roc_auc_score(y, p), ap=average_precision_score(y, p),
                             f1=f1_score(y, p >= threshold), brier=brier_score_loss(y, p),
                             threshold=threshold, best_epoch=best, epochs=epochs,
                             fit_seconds=elapsed))
    return rows


def run_verification(args):
    frame, split = verification_split(read_table(args.data, "sightings.csv"))
    if not frame.is_verified.eq(frame.verification_status.eq("verified")).all():
        raise ValueError("Binary and multiclass labels disagree.")
    train, val = split["train"], split["validation"]
    evaluation = {name: split[name] for name in ("validation", "test")}
    labels = frame.is_verified.to_numpy()
    rows = verification_rows(
        "tracker_confidence", "none", None, None, None, None, split, frame, labels,
        {name: frame.tracker_confidence.iloc[ids].to_numpy() for name, ids in evaluation.items()},
    )
    inputs = verification_inputs(frame, train)
    crimes = past_crime_counts(frame, read_table(args.data, "crime_incidents.csv"))
    inputs["motion_log_past_crime"] = np.column_stack([inputs["motion_log"], crimes])
    for variant, features in inputs.items():
        if variant == "native_missing":
            baseline = HistGradientBoostingClassifier(
                max_iter=160, max_leaf_nodes=20, early_stopping=False, random_state=42
            )
        else:
            baseline = LogisticRegression(max_iter=1000)
        started = time.perf_counter()
        baseline.fit(features[train], labels[train])
        elapsed = time.perf_counter() - started
        prob = {name: baseline.predict_proba(features[ids])[:, 1]
                for name, ids in evaluation.items()}
        rows.extend(verification_rows(
            "hist_gradient_boosting" if variant == "native_missing" else "logistic",
            variant, None, None, None, elapsed, split, frame, labels, prob,
        ))
        if variant == "native_missing":
            continue

        unwrapped = {name: torch.as_tensor(features[ids], dtype=torch.float32)
                     for name, ids in evaluation.items()}
        bce = nn.BCEWithLogitsLoss()
        for name, factory in (("mlp", mlp), ("residual_mlp", ResidualMLP)):
            for seed in SEEDS:
                started = time.perf_counter()
                model, best, epochs = fit_neural(
                    lambda: factory(features.shape[1]), features, labels, split, seed, args,
                    lambda pred, y: bce(pred[:, 0], y),
                    lambda pred: average_precision_score(labels[val], pred[:, 0]),
                )
                elapsed = time.perf_counter() - started
                prob = {part: torch.from_numpy(neural_predict(model, x, args.batch_size)[:, 0])
                        .sigmoid().numpy() for part, x in unwrapped.items()}
                rows.extend(verification_rows(name, variant, seed, best, epochs, elapsed, split,
                                              frame, labels, prob))
                print(f"verify {name} {variant} seed={seed} epoch={best} "
                      f"validation AP={average_precision_score(labels[val], prob['validation']):.4f}",
                      flush=True)
    return rows, frame.timestamp, split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["route", "verification"])
    parser.add_argument("--data", type=Path, default=Path("data/spidey-tracker-v2.zip"))
    parser.add_argument("--output", type=Path, default=Path("results/cpu_experiments"))
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.threads) < 1:
        parser.error("epochs, patience, batch size and threads must be positive")
    if not args.data.is_file():
        parser.error("Dataset ZIP required. Run forecast.py once to obtain the archive.")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    runner = run_route if args.task == "route" else run_verification
    rows, timestamps, split = runner(args)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output / f"{args.task}.csv", index=False, float_format="%.8f")
    metadata = {
        "device": "cpu", "torch": str(torch.__version__), "seeds": SEEDS,
        "batch_size": args.batch_size, "max_epochs": args.epochs, "patience": args.patience,
        "threads": args.threads, "wall_seconds": round(time.perf_counter() - started, 2),
        "splits": {name: {"n": len(ids), "first": timestamps.iloc[ids[0]].isoformat(),
                          "last": timestamps.iloc[ids[-1]].isoformat()}
                   for name, ids in split.items()},
    }
    (args.output / f"{args.task}.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
