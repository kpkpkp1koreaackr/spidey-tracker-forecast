"""Train and evaluate the two-stage Spidey Tracker pipeline on CPU."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.neighbors import BallTree
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

from forecast import EARTH_RADIUS_KM, errors_km, to_east_north, to_latlon
from runfile_1 import past_sighting_context
from run_experiments import ResidualMLP, fit_neural, neural_predict, read_table, verification_inputs, verification_split
from run_followup import SEEDS, false_alarm_threshold

MINUTE = 60 * 10**9
CONTEXT_LENGTH = 16
TRACK_LENGTH = 10
TRACK_WINDOW = 360 * MINUTE
HISTORY_CATEGORIES = ["report_type", "report_source"]


def cutoff(times, size, fraction):
    return int(np.searchsorted(times, times[int(size * fraction)]))


def verification_folds(times, train_size):
    bounds = [cutoff(times, train_size, fraction) for fraction in (0.50, 2 / 3, 5 / 6)]
    bounds.append(train_size)
    return [dict(train=np.arange(a), validation=np.arange(a, b))
            for a, b in zip(bounds, bounds[1:])]


def local_history(frame):
    times = frame.timestamp.array.asi8
    coords = np.radians(frame[["latitude", "longitude"]].to_numpy())
    tree = BallTree(coords, metric="haversine")
    borough_candidates = {}
    for ids in frame.groupby("district", sort=False).indices.values():
        district_time = times[ids]
        start = np.searchsorted(district_time, district_time - 60 * MINUTE)
        stop = np.searchsorted(district_time, district_time)
        for identifier, left, right in zip(ids, start, stop, strict=True):
            borough_candidates[identifier] = ids[left:right]
    history = np.full((len(frame), CONTEXT_LENGTH), -1, dtype=int)
    for start in range(0, len(frame), 1024):
        for row, nearby in enumerate(
            tree.query_radius(coords[start:start + 1024], r=0.75 / EARTH_RADIUS_KM), start
        ):
            ages = times[row] - times[nearby]
            nearby = nearby[(ages > 0) & (ages <= 60 * MINUTE)]
            candidates = np.union1d(nearby, borough_candidates[row])[-CONTEXT_LENGTH:]
            if candidates.size:
                history[row, -len(candidates):] = candidates
    return history


def encoded_history(frame, indices, train):
    keep = indices >= 0
    valid = indices.clip(min=0)
    points = to_east_north(frame[["latitude", "longitude"]].to_numpy())
    times = frame.timestamp.array.asi8
    ratios = (times[:, None] - times[valid]).clip(0, 60 * MINUTE) / MINUTE
    offsets = (points[valid] - points[:, None]) / 5
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    cat = frame[HISTORY_CATEGORIES]
    encoded = encoder.fit(cat.iloc[train]).transform(cat)
    event = np.column_stack([encoded, frame[["photo_evidence", "video_evidence", "audio_evidence"]]])
    x = np.concatenate([offsets, np.log1p(ratios)[..., None] / np.log(61),
                        event[valid], keep[..., None]], axis=2).astype(np.float32)
    return np.where(keep[..., None], x, 0)


class HistoryVerifier(nn.Module):
    def __init__(self, width, token_width, auxiliary, dropout):
        super().__init__()
        self.width = width
        self.token_width = token_width
        self.encoder = nn.Sequential(nn.Linear(token_width, 20), nn.ReLU(), nn.Dropout(dropout))
        self.gru = nn.GRU(20, 24, batch_first=True)
        self.head = ResidualMLP(width + 24, auxiliary_classes=auxiliary, dropout=dropout)

    def forward(self, values):
        current, history = values[:, :self.width], values[:, self.width:]
        history = history.reshape(-1, CONTEXT_LENGTH, self.token_width)
        vectors = self.encoder(history) * history[..., -1:]
        temporal, _ = self.gru(vectors)
        last = temporal[:, -1] * history[:, -1, -1:]
        return self.head(torch.cat([current, last], dim=1))


def verifier_inputs(frame, history, counts, train):
    current = verification_inputs(frame, train)["motion_raw"].astype(np.float32)
    counts = StandardScaler().fit(counts[train]).transform(counts).astype(np.float32)
    return current, counts, encoded_history(frame, history, train)


def validation_tail(times, ids):
    boundary = np.searchsorted(times, times[ids[int(len(ids) * 0.90)]])
    return {"train": ids[ids < boundary], "validation": ids[ids >= boundary]}


def train_verifier(args, prepared, fitting, evaluation, target, seed, config):
    structure, dropout, loss_kind = config
    current, counts, history = prepared
    use_seq = structure != "counts"
    if structure != "sequence":
        current = np.column_stack([current, counts])
    inputs = (np.column_stack([current, history.reshape(len(current), -1)])
              if use_seq else current)
    classes = int(target[:, 1].max()) + 1
    aux = classes if loss_kind != "binary" else 0
    weights = None
    if loss_kind == "weighted":
        counts_by_type = np.bincount(target[fitting["train"], 1], minlength=classes)
        weight_values = 1 / np.sqrt(np.maximum(counts_by_type, 1))
        weights = torch.tensor(weight_values / weight_values.mean(), dtype=torch.float32)

    def loss(pred, truth):
        result = nn.functional.binary_cross_entropy_with_logits(pred[:, 0], truth[:, 0])
        if aux:
            result = result + 0.5 * nn.functional.cross_entropy(
                pred[:, 1:], truth[:, 1].long(), weight=weights)
        return result

    def model():
        if use_seq:
            return HistoryVerifier(current.shape[1], history.shape[-1], aux, dropout)
        return ResidualMLP(current.shape[1], auxiliary_classes=aux, dropout=dropout)

    val = fitting["validation"]
    net, epoch, _ = fit_neural(model, inputs, target, fitting, seed, args, loss,
                               lambda pred: average_precision_score(1 - target[val, 0], -pred[:, 0]))
    scores = {}
    for name, ids in evaluation.items():
        scores[name] = neural_predict(net, torch.from_numpy(inputs[ids]), args.batch_size)[:, 0]
    return scores, epoch


def classification_scores(y, scores, threshold):
    p = expit(scores)
    alert = 1 - p > threshold
    return dict(n=len(y), ap_unverified=average_precision_score(1 - y, 1 - p),
                roc_auc=roc_auc_score(y, p), brier=brier_score_loss(y, p),
                verified_false_alarm=alert[y == 1].mean(), unverified_recall=alert[y == 0].mean(),
                log_loss=log_loss(y, p))


def run_verifier(args, frame, split, folds, out):
    timeline = frame.timestamp.array.asi8
    target = np.column_stack([frame.is_verified, pd.factorize(frame.verification_status, sort=True)[0]])
    if not frame.is_verified.eq(frame.verification_status.eq("verified")).all():
        raise ValueError("Inconsistent verification labels.")
    started = time.perf_counter()
    history = local_history(frame)
    counts = np.log1p(past_sighting_context(frame))
    fitting = [validation_tail(timeline, fold["train"]) for fold in folds]
    prepared = [verifier_inputs(frame, history, counts, fold["train"]) for fold in fitting]
    rows, cached = [], {}

    def compare(configs):
        for config in configs:
            if config in cached:
                continue
            cached[config] = np.full((len(SEEDS), len(frame)), np.nan, dtype=np.float32)
            for i, (outer, inner, data) in enumerate(zip(folds, fitting, prepared, strict=True), 1):
                evaluation = {"threshold": inner["validation"], "validation": outer["validation"]}
                for j, seed in enumerate(SEEDS):
                    scores, epoch = train_verifier(args, data, inner, evaluation, target, seed, config)
                    threshold = false_alarm_threshold(1 - expit(scores["threshold"][target[inner["validation"], 0] == 1]))
                    ids = outer["validation"]
                    cached[config][j, ids] = expit(scores["validation"])
                    rows.append(dict(structure=config[0], dropout=config[1], loss=config[2],
                                     fold=i, seed=seed, epoch=epoch,
                                     **classification_scores(target[ids, 0], scores["validation"], threshold)))
                print(f"verify {config} fold={i}", flush=True)
        return max(configs, key=lambda config: np.mean([r["ap_unverified"] for r in rows
                   if (r["structure"], r["dropout"], r["loss"]) == config]))

    best_structure = compare([(mode, .15, "aux") for mode in ("counts", "sequence", "hybrid")])[0]
    dropout = compare([(best_structure, p, "aux") for p in (0., .15, .30)])[1]
    winner = compare([(best_structure, dropout, loss) for loss in ("binary", "aux", "weighted")])
    oof = cached[winner]
    full_train = split["train"]
    warmup = cutoff(timeline, len(full_train), .35)
    first = folds[0]["validation"][0]
    early = validation_tail(timeline, np.arange(warmup))
    early_data = verifier_inputs(frame, history, counts, early["train"])
    final = {"train": full_train, "validation": split["validation"]}
    final_data = verifier_inputs(frame, history, counts, full_train)
    final_rows, calibration_rows = [], []
    for j, seed in enumerate(SEEDS):
        warm, _ = train_verifier(args, early_data, early, {"warmup": np.arange(warmup, first)},
                                 target, seed, winner)
        oof[j, warmup:first] = expit(warm["warmup"])
        for config in dict.fromkeys([("counts", .15, "aux"), winner]):
            scores, epoch = train_verifier(args, final_data, final,
                                           {k: split[k] for k in ("validation", "test")},
                                           target, seed, config)
            threshold = false_alarm_threshold(1 - expit(scores["validation"][target[split["validation"], 0] == 1]))
            for part, values in scores.items():
                ids = split[part]
                if config == winner:
                    oof[j, ids] = expit(values)
                final_rows.append(dict(structure=config[0], dropout=config[1], loss=config[2],
                                       seed=seed, split=part, epoch=epoch,
                                       **classification_scores(target[ids, 0], values, threshold)))
            if config == winner:
                valid_y = target[split["validation"], 0]
                test_y = target[split["test"], 0]
                temp = minimize_scalar(lambda log_temp: log_loss(
                    valid_y, expit(scores["validation"] / np.exp(log_temp))),
                    bounds=(-2., 2.), method="bounded").x
                for temperature in (1., float(np.exp(temp))):
                    p = expit(scores["test"] / temperature)
                    calibration_rows.append(dict(seed=seed, temperature=temperature,
                        ap_unverified=average_precision_score(1 - test_y, 1 - p),
                        brier=brier_score_loss(test_y, p), log_loss=log_loss(test_y, p)))
    pd.DataFrame(rows).to_csv(out / "verification_cv.csv", index=False)
    pd.DataFrame(final_rows).to_csv(out / "verification_final.csv", index=False)
    pd.DataFrame(calibration_rows).to_csv(out / "calibration.csv", index=False)
    meta = dict(winner=winner, warmup=warmup, seconds=time.perf_counter() - started,
                fold_bounds=[[int(f["validation"][0]), int(f["validation"][-1])] for f in folds])
    (out / "verification.json").write_text(json.dumps(meta, indent=2) + "\n")
    np.savez_compressed(out / "probabilities.npz", probabilities=oof, ids=frame.sighting_id.to_numpy(dtype=str))
    print(f"verification winner {winner}", flush=True)
    return oof


def track_indices(times, allowed, length):
    chosen = np.flatnonzero(allowed)
    end = np.searchsorted(times[chosen], times)
    begin = np.searchsorted(times[chosen], times - TRACK_WINDOW)
    # Earlier timestamps exclude tied reports. This anchor may include itself.
    extra = np.arange(len(times))[:, None]
    positions = end[:, None] - np.arange(length, 0, -1)
    if not chosen.size:
        return np.full((len(times), length), -1, dtype=int)
    past = chosen[positions.clip(0, len(chosen) - 1)]
    past[positions < begin[:, None]] = -1
    shifted = np.column_stack([past[:, 1:], extra])
    return np.where(allowed[:, None], shifted, past)


def track_features(indices, points, times, probabilities):
    valid = indices.clip(min=0)
    observed = indices >= 0
    delta = (points[valid] - points[:, None]) / 10
    age = (times[:, None] - times[valid]).clip(0, TRACK_WINDOW) / MINUTE
    anchor = np.broadcast_to(points[:, None, :] / 20, delta.shape)
    x = np.concatenate([delta, np.log1p(age)[..., None] / np.log(361),
                        np.nan_to_num(probabilities[valid])[..., None], anchor, observed[..., None]], axis=2)
    return np.where(observed[..., None], x, 0).astype(np.float32)


class TrackGRU(nn.Module):
    def __init__(self, use_probability, augmentation):
        super().__init__()
        self.use_probability = use_probability
        self.augmentation = augmentation
        self.project = nn.Sequential(nn.Linear(7, 24), nn.ReLU(), nn.Dropout(0.15))
        self.gru = nn.GRU(24, 32, batch_first=True)
        self.output = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, data):
        if self.training and self.augmentation:
            drop = torch.rand_like(data[..., 0]) < self.augmentation
            drop[:, -1] = False
            data = data.masked_fill(drop[..., None], 0)
        if not self.use_probability:
            data = torch.cat([data[..., :3], torch.zeros_like(data[..., 3:4]), data[..., 4:]], dim=2)
        tokens = self.project(data) * data[..., -1:]
        values, _ = self.gru(tokens)
        return self.output(values[:, -1])


def route_splits(times, verified, folds, split, available):
    verified_ids = np.flatnonzero(verified)
    end = np.searchsorted(times[verified_ids], times, side="right")
    targets = np.full(len(times), len(times), dtype=int)
    exists = end < len(verified_ids)
    targets[exists] = verified_ids[end[exists]]
    warm = times[np.flatnonzero(available)[0]] + TRACK_WINDOW

    def restrict(ids):
        return ids[available[ids] & (times[ids] >= warm) & (targets[ids] <= ids[-1])]

    cases = [(f"cv{i}", {k: restrict(ids) for k, ids in fold.items()}) for i, fold in enumerate(folds, 1)]
    cases.append(("final", {k: restrict(ids) for k, ids in split.items()}))
    return targets, cases


def run_track(args, frame, split, folds, out, probability, predictions_only=False):
    started = time.perf_counter()
    times = frame.timestamp.array.asi8
    verified = frame.is_verified.to_numpy() == 1
    targets, cases = route_splits(times, verified, folds, split, np.isfinite(probability).all(axis=0))
    points = to_east_north(frame[["latitude", "longitude"]].to_numpy())
    safe = targets.clip(max=len(frame) - 1)
    truth = to_latlon(points[safe])
    offsets = points[safe] - points
    oracle = track_indices(times, verified, 3)
    raw = track_indices(times, np.isfinite(probability).all(axis=0), TRACK_LENGTH)
    variants = ("hard_mlp", "gru_no_probability", "gru_probability", "gru_probability_augmented")
    rows = []
    if predictions_only:
        winner = json.loads((out / "route.json").read_text())["winner"]
        cases = cases[-1:]
        common = (oracle >= 0).sum(axis=1) >= 3
        for probabilities in probability:
            common &= (track_indices(times, probabilities >= .5, 3) >= 0).sum(axis=1) >= 3
        selected_predictions = []

    def squared(pred, target):
        return torch.sqrt((pred - target).square().sum(dim=1) + 0.01).mean()

    def measure(name, fold, mode, seed, ids, pred, fallback):
        distance = errors_km(truth[ids], to_latlon(pred))
        rows.append(dict(model=name, fold=fold, split=mode, seed=seed, n=len(ids),
                         mean_km=distance.mean(), p90_km=np.percentile(distance, 90),
                         over_10km=(distance > 10).mean(), fallback=fallback.mean()))

    for fold, parts in cases:
        validation = parts["validation"]
        for j, seed in enumerate(SEEDS):
            prob = probability[j]
            hard = track_indices(times, prob >= .5, 3)
            models = (("last_accepted", "oracle_mlp", "hard_mlp", winner) if predictions_only
                      else ("last_accepted", "oracle_mlp", *variants))
            for name in dict.fromkeys(models):
                if fold != "final" and name in ("last_accepted", "oracle_mlp"):
                    continue
                indices = oracle if name == "oracle_mlp" else hard if name in ("hard_mlp", "last_accepted") else raw
                is_mlp = name.endswith("mlp")
                inputs = track_features(indices, points, times, np.ones(len(prob)) if is_mlp else prob)
                has_three = (indices >= 0).sum(axis=1) >= 3

                def fallback(ids):
                    last = indices[ids, -1]
                    return points[np.where(last >= 0, last, ids)]

                def decode(ids, p):
                    coords = points[ids] + p
                    return np.where(has_three[ids, None], coords, fallback(ids)) if is_mlp else coords

                if name != "last_accepted":
                    def score(p):
                        return -errors_km(truth[validation], to_latlon(decode(validation, p))).mean()

                    def network():
                        if is_mlp:
                            return nn.Sequential(nn.Flatten(), nn.Linear(21, 96), nn.ReLU(),
                                                 nn.Linear(96, 48), nn.ReLU(), nn.Linear(48, 2))
                        return TrackGRU(name != "gru_no_probability",
                                        .15 if name.endswith("augmented") else 0.)

                    fit = dict(parts)
                    if is_mlp:
                        fit["train"] = parts["train"][has_three[parts["train"]]]
                    model, _, _ = fit_neural(network, inputs, offsets, fit, seed, args, squared, score)
                for part in ("validation", "test"):
                    if part not in parts or (predictions_only and part != "test"):
                        continue
                    ids = parts[part]
                    if name == "last_accepted":
                        pred, used_fallback = fallback(ids), indices[ids, -1] < 0
                    else:
                        data = torch.from_numpy(inputs[ids])
                        pred = decode(ids, neural_predict(model, data, args.batch_size))
                        used_fallback = ~has_three[ids] if is_mlp else np.zeros(len(ids), dtype=bool)
                    measure(name, fold, part, seed, ids, pred, used_fallback)
                    if predictions_only:
                        mask = common[ids]
                        measure(name, fold, "test_common_history", seed, ids[mask],
                                pred[mask], used_fallback[mask])
                        if name == winner:
                            selected_predictions.append(pred)
                        continue
                    if fold == "final" and part == "test" and name.startswith("gru"):
                        rng = np.random.default_rng(seed)
                        remove = rng.random(data.shape[:2]) < .15
                        remove[:, -1] = False
                        masked = data.masked_fill(torch.from_numpy(remove)[..., None], 0)
                        pred = decode(ids, neural_predict(model, masked, args.batch_size))
                        measure(name, fold, "test_missing_history", seed, ids, pred, used_fallback)
            print(f"route {fold} {seed=}", flush=True)
        if fold == "cv3":
            summary = pd.DataFrame(rows).groupby("model").mean_km.mean()
            winner = summary.idxmin()
    if predictions_only:
        ids = cases[0][1]["test"]
        combined_latlon = to_latlon(np.mean(selected_predictions, axis=0))
        combined = pd.DataFrame({
            "sighting_id": frame.sighting_id.iloc[ids].to_numpy(),
            "timestamp": frame.timestamp.iloc[ids].to_numpy(),
            "verified_probability": probability[:, ids].mean(axis=0),
            "actual_latitude": truth[ids, 0],
            "actual_longitude": truth[ids, 1],
            "predicted_latitude": combined_latlon[:, 0],
            "predicted_longitude": combined_latlon[:, 1],
            "error_km": errors_km(truth[ids], combined_latlon),
            "common_history": common[ids],
        })
        combined.to_csv(out / "predictions.csv", index=False, float_format="%.8f")
        pd.DataFrame(rows).to_csv(out / "route_coverage.csv", index=False)
        return
    pd.DataFrame(rows).to_csv(out / "route.csv", index=False)
    (out / "route.json").write_text(json.dumps(dict(winner=winner, seconds=time.perf_counter()-started),
                                              indent=2) + "\n")
    print(f"route winner {winner}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["verifier", "track", "all", "predict"])
    parser.add_argument("--data", type=Path, default=Path("data/spidey-tracker-v2.zip"))
    parser.add_argument("--output", type=Path, default=Path("results/cpu_pipeline"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.threads) < 1:
        parser.error("Training parameters must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    frame, split = verification_split(read_table(args.data, "sightings.csv"))
    folds = verification_folds(frame.timestamp.array.asi8, len(split["train"]))
    if args.task in ("all", "verifier"):
        run_verifier(args, frame, split, folds, args.output)
    if args.task in ("all", "track", "predict"):
        with np.load(args.output / "probabilities.npz") as artifact:
            if not np.array_equal(artifact["ids"], frame.sighting_id.to_numpy()):
                raise ValueError("Verification probabilities do not match the dataset.")
            run_track(args, frame, split, folds, args.output, artifact["probabilities"],
                      predictions_only=args.task == "predict")


if __name__ == "__main__":
    main()
