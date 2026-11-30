"""Compare track history lengths and auxiliary subtype supervision on CPU."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from forecast import (
    HISTORY_LENGTH, chronological_split, errors_km, load_sequences, prepare_sequences,
    to_east_north, to_latlon,
)
from run_experiments import (
    ResidualMLP, RouteGRU, fit_neural, neural_predict, ordered_route_times,
    read_table, verification_inputs, verification_split,
)

LOOKBACKS = (3, 5, 10, 20)
SEEDS = (42, 17, 73)
FALSE_POSITIVE_LIMIT = 0.05


def common_route_split(frame):
    extra = max(LOOKBACKS) - HISTORY_LENGTH
    return {name: indices[extra:] for name, indices in chronological_split(frame).items()}


def history_inputs(points, timestamps, length, use_motion):
    # Align targets with the original five-observation windows.
    end = np.arange(HISTORY_LENGTH, len(points))
    history_indices = end[:, None] + np.arange(-length, 0)
    # Early rows lack a complete long history and are excluded by common_route_split.
    safe_indices = np.maximum(history_indices, 0)
    xy = points[safe_indices]
    times = timestamps[safe_indices]
    anchor = np.broadcast_to(xy[:, -1:, :], xy.shape)
    relative = xy - anchor
    minutes = (times[:, -1:] - times) / (60 * 10**9)
    features = [relative, np.log1p(minutes)[..., None], anchor]
    if use_motion:
        delta_xy = np.diff(xy, axis=1, prepend=xy[:, :1])
        delta_min = np.diff(times, axis=1, prepend=times[:, :1]) / (60 * 10**9)
        radius = np.linalg.norm(relative, axis=2).max(axis=1)
        day_phase = (times[:, -1] % (86400 * 10**9)) * (2 * np.pi / (86400 * 10**9))
        context = np.column_stack([np.log1p(radius), np.sin(day_phase), np.cos(day_phase)])
        features.extend([delta_xy, np.log1p(delta_min)[..., None],
                         np.broadcast_to(context[:, None], (*xy.shape[:2], context.shape[1]))])
    return np.concatenate(features, axis=2)


def route_metrics(rows, split, targets, anchor, predicted, model, length, motion,
                  seed=None, epoch=None, elapsed=None):
    for partition in ("validation", "test"):
        ids = split[partition]
        truth = targets[ids]
        error = errors_km(truth, predicted[partition])
        movement = errors_km(truth, anchor[ids])
        for cohort, include in {
            "all": np.ones(len(ids), dtype=bool),
            "under_2km": movement < 2,
            "2_to_10km": (movement >= 2) & (movement < 10),
            "10km_or_more": movement >= 10,
        }.items():
            selected = error[include]
            rows.append(dict(model=model, lookback=length, motion=motion, seed=seed,
                             split=partition, cohort=cohort, n=len(selected),
                             mean_km=selected.mean(), median_km=np.median(selected),
                             p90_km=np.percentile(selected, 90),
                             over_10km=(selected > 10).mean(), best_epoch=epoch,
                             fit_seconds=elapsed))


def run_route(args):
    frame, histories, _, targets = prepare_sequences(load_sequences(args.data))
    sightings = read_table(args.data, "sightings.csv")
    timestamps = ordered_route_times(frame, histories, targets, sightings)
    points = to_east_north(np.vstack([histories[0], targets]))
    split = common_route_split(frame)
    train, val = split["train"], split["validation"]
    evaluation = {part: split[part] for part in ("validation", "test")}
    anchor = histories[:, -1]
    anchor_xy = to_east_north(anchor)
    offsets = to_east_north(targets) - anchor_xy
    rows = []
    route_metrics(rows, split, targets, anchor,
                  {part: anchor[ids] for part, ids in evaluation.items()},
                  "last_position", None, None)

    def route_loss(pred, truth):
        return torch.sqrt((pred - truth).square().sum(dim=1) + 0.1**2).mean()

    def score(pred):
        return -errors_km(targets[val], to_latlon(anchor_xy[val] + pred)).mean()

    for length in LOOKBACKS:
        for motion in (False, True):
            raw = history_inputs(points, timestamps, length, motion)
            width = raw.shape[-1]
            scaler = StandardScaler().fit(raw[train].reshape(-1, width))
            x = scaler.transform(raw.reshape(-1, width)).reshape(raw.shape).astype(np.float32)
            evaluation_x = {name: torch.from_numpy(x[ids]) for name, ids in evaluation.items()}

            factories = {
                "gru": lambda: RouteGRU(width),
                "mlp": lambda: nn.Sequential(nn.Flatten(), nn.Linear(length * width, 96),
                                             nn.ReLU(), nn.Linear(96, 48), nn.ReLU(),
                                             nn.Linear(48, 2)),
            }
            for name, factory in factories.items():
                for seed in SEEDS:
                    started = time.perf_counter()
                    model, best, _ = fit_neural(factory, x, offsets, split, seed, args,
                                                route_loss, score)
                    elapsed = time.perf_counter() - started
                    predicted = {part: to_latlon(anchor_xy[ids] + neural_predict(
                        model, evaluation_x[part], args.batch_size))
                                 for part, ids in evaluation.items()}
                    route_metrics(rows, split, targets, anchor, predicted,
                                  name, length, motion, seed, best, elapsed)
                    validation_error = errors_km(targets[val], predicted['validation']).mean()
                    print(f"route {name} {length=} {motion=} {seed=} "
                          f"validation={validation_error:.4f}", flush=True)
    return rows, frame.target_timestamp, split


def false_alarm_threshold(verified_scores, rate=FALSE_POSITIVE_LIMIT):
    ordered = np.sort(verified_scores)
    allowed = int(len(ordered) * rate)
    return ordered[len(ordered) - allowed - 1]


def verification_metrics(rows, frame, split, predictions, threshold, weight, seed,
                         best_epoch, elapsed):
    for partition, probabilities in predictions.items():
        subset = frame.iloc[split[partition]]
        labels = subset.is_verified.to_numpy()
        statuses = subset.verification_status.to_numpy()
        verified = labels == 1
        alerted = 1 - probabilities > threshold
        row = dict(auxiliary_weight=weight, seed=seed, split=partition, n=len(labels),
                   ap_verified=average_precision_score(labels, probabilities),
                   ap_unverified=average_precision_score(1 - labels, 1 - probabilities),
                   roc_auc=roc_auc_score(labels, probabilities),
                   f1_verified=f1_score(labels, probabilities >= 0.5),
                   verified_false_alarm=alerted[verified].mean(),
                   unverified_recall=alerted[~verified].mean(),
                   alert_threshold=threshold, best_epoch=best_epoch,
                   fit_seconds=elapsed)
        for status in np.unique(statuses[~verified]):
            row[f"recall_{status}"] = alerted[statuses == status].mean()
        rows.append(row)


def run_verification(args):
    frame, split = verification_split(read_table(args.data, "sightings.csv"))
    train, val = split["train"], split["validation"]
    # Keep only the winning no-crime input from the earlier comparison.
    x = verification_inputs(frame, train)["motion_raw"].astype(np.float32)
    subtype_names, subtype = np.unique(frame.verification_status, return_inverse=True)
    binary = frame.is_verified.to_numpy()
    if not np.array_equal(binary, (subtype_names[subtype] == "verified").astype(int)):
        raise ValueError("Binary verification and subtype labels do not agree.")
    targets = np.column_stack([binary, subtype])
    evaluation = {part: torch.from_numpy(x[split[part]]) for part in ("validation", "test")}
    rows = []
    for weight in (0, 0.25, 0.5, 1.0):
        for seed in SEEDS:
            started = time.perf_counter()

            def loss(pred, target):
                main = nn.functional.binary_cross_entropy_with_logits(pred[:, 0], target[:, 0])
                if weight:
                    subtype_loss = nn.functional.cross_entropy(pred[:, 1:], target[:, 1].long())
                    return main + weight * subtype_loss
                return main

            model, epoch, _ = fit_neural(
                lambda: ResidualMLP(x.shape[1], len(subtype_names) if weight else 0),
                x, targets, split, seed, args, loss,
                lambda pred: average_precision_score(1 - binary[val], -pred[:, 0]),
            )
            elapsed = time.perf_counter() - started
            probabilities = {part: torch.from_numpy(neural_predict(
                model, values, args.batch_size)[:, 0]).sigmoid().numpy()
                             for part, values in evaluation.items()}
            threshold = false_alarm_threshold(1 - probabilities["validation"][binary[val] == 1])
            verification_metrics(rows, frame, split, probabilities, threshold, weight, seed,
                                 epoch, elapsed)
            print(f"verification auxiliary={weight:g} {seed=} AP0={rows[-2]['ap_unverified']:.4f}",
                  flush=True)
    return rows, frame.timestamp, split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["route", "verification"])
    parser.add_argument("--data", type=Path, default=Path("data/spidey-tracker-v2.zip"))
    parser.add_argument("--output", type=Path, default=Path("results/cpu_followup"))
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
    rows, times, split = runner(args)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output / f"{args.task}.csv", index=False, float_format="%.8f")
    info = dict(device="cpu", torch=str(torch.__version__), seeds=SEEDS, max_epochs=args.epochs,
                patience=args.patience, batch_size=args.batch_size, threads=args.threads,
                wall_seconds=round(time.perf_counter() - started, 2),
                splits={part: dict(n=len(ids), first=times.iloc[ids[0]].isoformat(),
                                   last=times.iloc[ids[-1]].isoformat())
                        for part, ids in split.items()})
    (args.output / f"{args.task}.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
