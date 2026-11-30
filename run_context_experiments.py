"""Test distance routing, district routing, and past-sighting verification context."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.neighbors import BallTree
from sklearn.preprocessing import StandardScaler
from torch import nn

from forecast import (
    EARTH_RADIUS_KM, errors_km, load_sequences, prepare_sequences, to_east_north, to_latlon,
)
from run_experiments import (
    BINARY, CATEGORIES, CONTINUOUS, MOTION, ResidualMLP, fit_neural, neural_predict,
    ordered_route_times, read_table, verification_inputs, verification_split,
)
from run_followup import (
    SEEDS, common_route_split, false_alarm_threshold, history_inputs, route_metrics,
    verification_metrics,
)

CONTEXT_COLUMNS = ["district_15m", "district_60m", "nearby_15m", "nearby_60m", "nearby_channels_60m"]


def route_districts(frame, targets, sightings):
    keys = ["time", "latitude", "longitude"]
    verified = sightings.loc[sightings.is_verified.eq(1)].copy()
    verified["time"] = pd.to_datetime(verified.timestamp, format="ISO8601", utc=True).array.asi8
    lookup = pd.DataFrame({
        "time": frame.target_timestamp.array.asi8,
        "latitude": targets[:, 0], "longitude": targets[:, 1],
    })
    joined = lookup.merge(verified[[*keys, "district"]], how="left", on=keys,
                          validate="one_to_one")
    if joined.district.isna().any():
        raise ValueError("A forecast target has no matching district.")
    return joined.district.to_numpy()


def routed_outputs(pred, anchor, centers):
    classes = pred.shape[1] // 3
    logits = pred[:, :classes]
    residuals = pred[:, classes:].reshape(-1, classes, 2)
    # Each candidate is anchored on the latest sighting or a train-only district center.
    candidates = residuals + (anchor[:, None, :] if centers is None else centers)
    probabilities = logits.softmax(dim=1)
    soft = (probabilities[..., None] * candidates).sum(dim=1)
    hard = candidates[torch.arange(len(pred)), logits.argmax(dim=1)]
    return logits, candidates, soft, hard


def route_loss(pred, truth, centers):
    coords, label, anchor = truth[:, :2], truth[:, 2].long(), truth[:, 3:]
    logits, candidates, soft, _ = routed_outputs(pred, anchor, centers)
    expert = candidates[torch.arange(len(pred)), label]

    def distance(positions):
        return torch.sqrt((positions - coords).square().sum(dim=1) + 0.1**2).mean()

    return (distance(expert) + distance(soft)) / 2 + nn.functional.cross_entropy(logits, label)


def route_data(args):
    frame, histories, _, targets = prepare_sequences(load_sequences(args.data))
    sightings = read_table(args.data, "sightings.csv")
    timeline = ordered_route_times(frame, histories, targets, sightings)
    district = route_districts(frame, targets, sightings)
    points = to_east_north(np.vstack([histories[0], targets]))
    split = common_route_split(frame)
    raw = history_inputs(points, timeline, 3, True)
    width = raw.shape[-1]
    scaler = StandardScaler().fit(raw[split["train"]].reshape(-1, width))
    features = scaler.transform(raw.reshape(-1, width)).reshape(raw.shape).astype(np.float32)
    return frame, targets, histories[:, -1], district, split, features


def run_route(args):
    frame, targets, last, district, split, features = route_data(args)
    train, val = split["train"], split["validation"]
    evaluation = {part: split[part] for part in ("validation", "test")}
    anchor = torch.as_tensor(to_east_north(last), dtype=torch.float32)
    actual = to_east_north(targets)
    labels = np.digitize(errors_km(targets, last), bins=[2, 10])
    train_groups, train_district = np.unique(district[train], return_inverse=True)
    codebook = {group: idx for idx, group in enumerate(train_groups)}
    district_ids = np.array([codebook[group] for group in district])
    centers = torch.tensor(np.stack([
        np.median(actual[train][train_district == group], axis=0)
        for group in range(len(train_groups))
    ]), dtype=torch.float32)
    rows = []
    routing_rows = [dict(model="last_district", seed=None, split=part, n=len(ids),
                         top1=(district_ids[ids - 1] == district_ids[ids]).mean(), top3=None)
                    for part, ids in evaluation.items()]
    features_eval = {part: torch.from_numpy(features[ids]) for part, ids in evaluation.items()}
    variants = [("distance", labels, None, 3),
                ("district", district_ids, centers, len(train_groups))]
    for variant, targets_class, prototypes, classes in variants:
        truth = np.column_stack([actual, targets_class, anchor.numpy()])

        def validation_score(values):
            _, _, soft, hard = routed_outputs(torch.from_numpy(values), anchor[val], prototypes)
            return -min(errors_km(targets[val], to_latlon(p.numpy())).mean() for p in (soft, hard))

        for seed in SEEDS:
            started = time.perf_counter()
            model, epoch, _ = fit_neural(
                lambda: nn.Sequential(nn.Flatten(), nn.Linear(3 * features.shape[-1], 96),
                                      nn.ReLU(), nn.Linear(96, 48), nn.ReLU(),
                                      nn.Linear(48, 3 * classes)),
                features, truth, split, seed, args,
                lambda pred, target: route_loss(pred, target, prototypes), validation_score,
            )
            elapsed = time.perf_counter() - started
            decoded = {part: routed_outputs(
                torch.from_numpy(neural_predict(model, features_eval[part], args.batch_size)),
                anchor[ids], prototypes,
            ) for part, ids in evaluation.items()}
            for mode, index in (("soft", 2), ("top1", 3)):
                predictions = {part: to_latlon(result[index].numpy())
                               for part, result in decoded.items()}
                route_metrics(rows, split, targets, last, predictions,
                              f"{variant}_{mode}", 3, True, seed, epoch, elapsed)
            for part, result in decoded.items():
                selected = result[0].topk(3, dim=1).indices.numpy()
                true = targets_class[evaluation[part]]
                routing_rows.append(dict(model=variant, seed=seed, split=part, n=len(true),
                                         top1=(selected[:, 0] == true).mean(),
                                         top3=(selected == true[:, None]).any(axis=1).mean()))
            print(f"route {variant} {seed=} epoch={epoch}", flush=True)
    return rows, routing_rows, frame.target_timestamp, split


def past_sighting_context(frame):
    """Count strictly earlier records using a district or 750m radius."""
    times = frame.timestamp.array.asi8
    if not frame.timestamp.is_monotonic_increasing:
        raise ValueError("Sightings must be chronologically sorted.")
    minute = 60 * 10**9
    windows = (15 * minute, 60 * minute)
    values = np.zeros((len(frame), len(CONTEXT_COLUMNS)), dtype=int)
    for ids in frame.groupby("district", sort=False).indices.values():
        district_times = times[ids]
        stop = np.searchsorted(district_times, district_times, side="left")
        for i, window in enumerate(windows):
            started = np.searchsorted(district_times, district_times - window, side="left")
            values[ids, i] = stop - started
    xy = np.radians(frame[["latitude", "longitude"]].to_numpy())
    channels = pd.factorize(frame.report_source)[0]
    radii = BallTree(xy, metric="haversine")
    for start in range(0, len(frame), 1024):
        for idx, neighbors in enumerate(
            radii.query_radius(xy[start:start + 1024], r=0.75 / EARTH_RADIUS_KM), start
        ):
            age = times[idx] - times[neighbors]
            near_hour = (age > 0) & (age <= windows[1])
            values[idx, 2] = np.count_nonzero((age > 0) & (age <= windows[0]))
            values[idx, 3] = near_hour.sum()
            values[idx, 4] = len(np.unique(channels[neighbors[near_hour]]))
    return values


def catboost_features(frame):
    angle = 2 * np.pi * (frame.timestamp.dt.hour + frame.timestamp.dt.minute / 60) / 24
    values = frame.assign(hour_sin=np.sin(angle), hour_cos=np.cos(angle))
    return values[CATEGORIES + BINARY + CONTINUOUS + MOTION].copy()


def add_verification_scores(rows, name, context, frame, split, targets, probabilities, seed, best, elapsed):
    val = split["validation"]
    threshold = false_alarm_threshold(1 - probabilities["validation"][targets[val] == 1])
    measured = []
    verification_metrics(measured, frame, split, probabilities, threshold, 0.5 if name == "residual_mlp"
                         else 0, seed, best, elapsed)
    rows.extend(dict(model=name, past_context=context, **row) for row in measured)


def run_verification(args):
    from catboost import CatBoostClassifier

    frame, split = verification_split(read_table(args.data, "sightings.csv"))
    train, val = split["train"], split["validation"]
    binary = frame.is_verified.to_numpy()
    names, labels = np.unique(frame.verification_status, return_inverse=True)
    if not np.array_equal(binary, (names[labels] == "verified").astype(int)):
        raise ValueError("Binary verification and subtype labels do not agree.")
    target = np.column_stack([binary, labels])
    base = verification_inputs(frame, train)["motion_raw"]
    context = np.log1p(past_sighting_context(frame))
    scaled_context = StandardScaler().fit(context[train]).transform(context)
    augmented = np.column_stack([base, scaled_context]).astype(np.float32)
    evals = {part: split[part] for part in ("validation", "test")}
    rows = []
    native = catboost_features(frame)
    for seed in SEEDS:
        started = time.perf_counter()

        def aux_loss(pred, truth):
            return (nn.functional.binary_cross_entropy_with_logits(pred[:, 0], truth[:, 0])
                    + 0.5 * nn.functional.cross_entropy(pred[:, 1:], truth[:, 1].long()))

        net, epoch, _ = fit_neural(
            lambda: ResidualMLP(augmented.shape[1], len(names)),
            augmented, target, split, seed, args, aux_loss,
            lambda pred: average_precision_score(1 - binary[val], -pred[:, 0]),
        )
        elapsed = time.perf_counter() - started
        probabilities = {part: torch.from_numpy(neural_predict(
            net, torch.from_numpy(augmented[ids]), args.batch_size)[:, 0]).sigmoid().numpy()
                         for part, ids in evals.items()}
        add_verification_scores(rows, "residual_mlp", True, frame, split, binary,
                                probabilities, seed, epoch, elapsed)
        print(f"verification residual_mlp context=True {seed=} "
              f"validation AP0={rows[-2]['ap_unverified']:.4f}", flush=True)

    for use_context in (False, True):
        features = native.assign(**dict(zip(CONTEXT_COLUMNS, context.T))) if use_context else native
        for seed in SEEDS:
            started = time.perf_counter()
            # Use unverified as CatBoost's positive class to pick iterations on its AUC-PR.
            model = CatBoostClassifier(iterations=args.tree_iterations, depth=6, learning_rate=0.07,
                                       eval_metric="PRAUC:type=Classic", random_seed=seed,
                                       thread_count=args.threads, allow_writing_files=False,
                                       verbose=False, early_stopping_rounds=40)
            model.fit(features.iloc[train], 1 - binary[train], cat_features=CATEGORIES,
                      eval_set=(features.iloc[val], 1 - binary[val]))
            elapsed = time.perf_counter() - started
            probabilities = {part: model.predict_proba(features.iloc[ids])[:, 0]
                             for part, ids in evals.items()}
            add_verification_scores(rows, "catboost", use_context, frame, split, binary,
                                    probabilities, seed, model.tree_count_, elapsed)
            print(f"verification catboost context={use_context} {seed=} "
                  f"validation AP0={rows[-2]['ap_unverified']:.4f}", flush=True)
    return rows, [], frame.timestamp, split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["route", "verification"])
    parser.add_argument("--data", type=Path, default=Path("data/spidey-tracker-v2.zip"))
    parser.add_argument("--output", type=Path, default=Path("results/cpu_context"))
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--tree-iterations", type=int, default=500)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.threads, args.tree_iterations) < 1:
        parser.error("Training parameters must be positive.")
    if not args.data.is_file():
        parser.error("Dataset ZIP required. Run forecast.py once to obtain the archive.")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    rows, routing_rows, times, split = (run_route if args.task == "route" else run_verification)(args)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output / f"{args.task}.csv", index=False, float_format="%.8f")
    if routing_rows:
        pd.DataFrame(routing_rows).to_csv(args.output / "routing.csv", index=False,
                                          float_format="%.8f")
    info = dict(device="cpu", torch=str(torch.__version__), seeds=SEEDS,
                max_epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
                threads=args.threads, tree_iterations=args.tree_iterations,
                wall_seconds=round(time.perf_counter() - started, 2),
                splits={part: dict(n=len(ids), first=times.iloc[ids[0]].isoformat(),
                                   last=times.iloc[ids[-1]].isoformat())
                        for part, ids in split.items()})
    (args.output / f"{args.task}.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
