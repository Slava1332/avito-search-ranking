"""Train or replay the final Reserve stack with frozen upstream predictions."""

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from threadpoolctl import threadpool_limits

from metrics import NDCGAt10
from sessions import (
    changes,
    context,
    context_matrix,
    design,
    extend,
    groups,
    link_features,
    pointwise_frame,
    read_days,
    tabular,
)
from submission import (
    KEY_DTYPES,
    pack_and_verify,
    verify_packed_submission,
    write_submission,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
TRAIN_DAYS = (3, 4)
TEST_DAYS = (8, 9, 10, 11, 12)


@dataclass
class Day:
    candidates: pd.DataFrame
    journey: np.ndarray
    matched: np.ndarray
    sid: np.ndarray
    y: np.ndarray
    age: np.ndarray
    sample: pd.DataFrame
    comparisons: tuple


def build_day(d, frame, text, y, cache):
    """Validate cached predictions, then build all three training views from the CSV."""
    parts = 3 if d in TRAIN_DAYS else 1
    active = (
        (y.groupby(frame.s, sort=False).transform("max") > 0).to_numpy()
        if d in TRAIN_DAYS
        else np.ones(len(frame), bool)
    )
    selected = frame.loc[active].reset_index(drop=True)
    digest = hashlib.sha256(selected[["s", "i"]].values.astype("<u8").tobytes()).hexdigest()
    if digest != str(cache[f"keys_{d}"]):
        raise ValueError(f"Day {d}: search/item layout differs from the upstream predictions")
    v = tabular(selected, text.loc[active].reset_index(drop=True), cache, d)
    b = cache[f"journey_{d}"]
    u = cache[f"session_{d}"]
    # Day 3 supplies a dense sample to the binary model. Other fits and the
    # listwise model use thirds to approximate test-time exposure density.
    raw = changes(frame, parts)
    links = link_features(frame, parts)
    if d == 3:
        sample = pointwise_frame(frame, y, active, d, 1, changes(frame, 1), link_features(frame, 1))
    else:
        sample = pointwise_frame(frame, y, active, d, parts, raw, links)
    links = links.loc[active[links.index]].copy()
    links.index = np.cumsum(active)[links.index] - 1
    # Preserve float64 through the within-search margin calculation. Rounding
    # the session score first can move a near-tie across a tree threshold.
    x, ok = design(v, b - u, u, raw.loc[active].reset_index(drop=True))
    cmp = context_matrix(x, v.sid.values, context(frame, text, active, parts, x))
    return Day(
        extend(x, v.sid.values, links),
        b,
        ok,
        v.sid.values,
        y.values[active],
        v.age_zscore.fillna(0).to_numpy(),
        sample,
        cmp,
    )


def idcg(y, st):
    n3 = np.add.reduceat(y == 3, st)
    n1 = np.add.reduceat(y > 0, st)
    w = np.r_[0, np.cumsum(1 / np.log2(np.arange(2, 12)))]
    return w[np.minimum(n1, 10)] + 2 * w[np.minimum(n3, 10)]


def fit_listwise(x, b, ok, sid, y):
    """Optimize gain over whole searches, updating only the linked candidates."""
    st, _, g = groups(sid)
    t = y / idcg(y, st)[g]
    mass = np.add.reduceat(t, st)[g]

    def prob(s):
        p = np.exp(s - np.maximum.reduceat(s, st)[g])
        return p / np.add.reduceat(p, st)[g]

    temp = minimize_scalar(
        lambda w: -t @ np.log(prob(w * b)), bounds=(0.1, 1.8), method="bounded"
    ).x
    offset = b * temp
    scratch = offset.copy()

    def objective(pred, ds):
        scratch[ok] = offset[ok] + pred
        p = prob(scratch)
        return (p * mass - t)[ok], (p * (1 - p) * mass)[ok]

    # No score change on candidates without evidence from other impressions.
    dataset = lgb.Dataset(x.loc[ok], label=t[ok])
    params = dict(
        objective=objective,
        num_leaves=7,
        max_depth=3,
        learning_rate=0.09,
        min_data_in_leaf=60,
        min_sum_hessian_in_leaf=2.0,
        lambda_l2=6.0,
        feature_fraction=0.8,
        max_bin=60,
        num_threads=4,
        verbosity=-1,
        seed=417,
        force_col_wise=True,
    )
    m = lgb.train(params, dataset, num_boost_round=90)
    return m, temp


def listwise_delta(model, x, ok):
    m, t = model
    d = np.zeros(len(x))
    d[ok] = m.predict(x.loc[ok], num_threads=4) / t
    return d


def cols(x):
    return [k for k in x if k not in ("active", "linked", "row", "y", "part")]


def fit_pointwise(x):
    settings = dict(
        objective="binary",
        num_leaves=14,
        max_depth=5,
        learning_rate=0.075,
        min_data_in_leaf=75,
        lambda_l2=3.0,
        feature_fraction=0.84,
        max_bin=90,
        num_threads=5,
        verbosity=-1,
        seed=625,
        force_col_wise=True,
    )
    return lgb.train(settings, lgb.Dataset(x[cols(x)], label=x.y > 0), num_boost_round=140)


def pointwise_delta(m, x):
    """Measure how much the repeat evidence changes the model's log odds."""
    a = x.loc[x.active & x.linked].copy()
    data = a[cols(a)]
    pred = m.predict(data, raw_score=True, num_threads=4)
    data = data.copy()
    data[data.filter(regex="^(earlier|later|before|after)_").columns] = np.nan
    delta = pred - m.predict(data, raw_score=True, num_threads=4)
    return a.row.values, delta


def solve(x, y, n, lam):
    """Regularized conditional logit, with linear gain normalized by ideal DCG."""
    st = n.cumsum() - n
    g = np.repeat(np.arange(len(n)), n)
    ideal = idcg(y, st)
    target = y / np.maximum(ideal, 1.0)[g]
    mass = np.add.reduceat(target, st)[g]

    def objective(w):
        s = (x @ w.astype("float32")).astype(float)
        s -= np.maximum.reduceat(s, st)[g]
        logp = s - np.log(np.add.reduceat(np.exp(s), st)[g])
        grad = x.T @ (mass * np.exp(logp) - target).astype("float32")
        return -target @ logp + 0.5 * lam @ (w * w), grad + lam * w

    opt = minimize(
        objective,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 80, "ftol": 1e-9},
    )
    if not np.isfinite(opt.fun) or not np.isfinite(opt.x).all():
        raise ValueError(opt.message)
    return opt.x


def fit_context(x, n, cut, names, y):
    scale = x.std(0).clip(min=0.04)
    lam = np.full(x.shape[1], len(n) * 0.45)
    lam[:cut] = len(n) * 0.012
    lam[:2] = 1
    w = solve((x / scale).clip(-5, 5), y, n, lam)
    return dict(scale=scale[cut:], coef=w[cut:] / w[0], names=names)


def context_delta(x, cut, names, m):
    assert np.array_equal(names, m["names"])
    z = (x[:, cut:] / m["scale"]).clip(-5, 5)
    return {
        name: z @ (m["coef"] * np.char.startswith(names, name + "_"))
        for name in ("base", "anchor", "page", "query")
    }


def final_change(u, z, delta, context):
    auxiliary = np.where(delta > 0, 4.0 * delta, 2.6 * delta)
    return 0.75 * z + 0.25 * (auxiliary - u) + context["base"] + context["anchor"]


@dataclass
class Stack:
    listwise: tuple
    pointwise: lgb.Booster
    affinity: dict

    @classmethod
    def restore(cls, cache):
        def booster(key):
            return lgb.Booster(model_str=str(cache[key]))

        return cls(
            (booster("listwise"), float(cache["temperature"])),
            booster("pointwise"),
            {k: cache[k] for k in ("scale", "coef", "names")},
        )

    def predict(self, day):
        x = day.candidates
        if (
            list(x) != self.listwise[0].feature_name()
            or cols(day.sample) != self.pointwise.feature_name()
        ):
            raise ValueError("Feature order differs from the fitted models")
        z = listwise_delta(self.listwise, x, day.matched)
        rows, value = pointwise_delta(self.pointwise, day.sample)
        delta = np.zeros(len(x))
        delta[rows] = value
        a, _, cut, names = day.comparisons
        cmp = context_delta(a, cut, names, self.affinity)
        correction = final_change(x.adj.values, z, delta, cmp) - 0.075 * day.age
        return day.journey + correction


def training_days(data, cache):
    days = []
    for d, _, frame, text, y in read_days(data / "train.csv.gz", TRAIN_DAYS):
        print(f"Training features, day {d}", flush=True)
        days.append(build_day(d, frame, text, y, cache))
    return days


def validate(data):
    """Train only on day 3, then measure the change on all active searches of day 4."""
    with np.load(RESULTS / "upstream.npz", allow_pickle=False) as cache:
        early, recent = training_days(data, cache)
    model = Stack(
        fit_listwise(early.candidates, early.journey, early.matched, early.sid, early.y),
        fit_pointwise(early.sample),
        fit_context(*early.comparisons, early.y),
    )
    # Original CSV order is lexical by search_id and item_id, verified by the day digest.
    metric = NDCGAt10(recent.sid, np.arange(len(recent.y)), recent.y, presorted=True)
    before = metric(recent.journey)
    after = metric(model.predict(recent))
    print(f"Day 4, {metric.search_count:,} searches with actions")
    print(f"NDCG@10  Journey {before:.8f}  Reserve {after:.8f}  change {after - before:+.8f}")


def train(data, cache):
    days = training_days(data, cache)
    early, recent = days
    a, n, c, names = early.comparisons
    b, nb, cb, cols = recent.comparisons
    if c != cb or not np.array_equal(cols, names):
        raise ValueError("Context features differ between training days")
    labels = np.r_[early.y, recent.y]
    print("Fitting binary, context and listwise models", flush=True)
    point = fit_pointwise(pd.concat([day.sample for day in days], ignore_index=True))
    affinity = fit_context(np.vstack([a, b]), np.r_[n, nb], c, names, labels)
    ranker = fit_listwise(
        pd.concat([day.candidates for day in days], ignore_index=True),
        np.r_[early.journey, recent.journey],
        np.r_[early.matched, recent.matched],
        np.r_[early.sid, recent.sid],
        labels,
    )
    return Stack(ranker, point, affinity)


def run(data, output, refit):
    required = ["test.csv.gz", "sample_submission.csv", "pack_submission.py"]
    if refit:
        required.append("train.csv.gz")
    for name in required:
        if not (data / name).is_file():
            raise FileNotFoundError(data / name)
    if output.resolve() in (data.resolve(), RESULTS.resolve()):
        raise ValueError("Use a separate output folder for verification")
    test = data / "test.csv.gz"
    keys = pd.read_csv(test, usecols=list(KEY_DTYPES), dtype=KEY_DTYPES, keep_default_na=False)
    scores = np.full(len(keys), np.nan)
    with np.load(RESULTS / "upstream.npz", allow_pickle=False) as cache:
        model = train(data, cache) if refit else Stack.restore(cache)
        for d, idx, frame, text, y in read_days(test, TEST_DAYS):
            print(f"Scoring day {d} ({len(idx):,} rows)", flush=True)
            scores[idx] = model.predict(build_day(d, frame, text, y, cache))
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        csv = Path(temp) / "submission.csv"
        packed = Path(temp) / "submission-top10.txt"
        write_submission(keys, scores, data / "sample_submission.csv", csv)
        result = pack_and_verify(csv, test, packed)
        print("Verified output", result, flush=True)
        csv.replace(output / csv.name)
        packed.replace(output / packed.name)
    # This is the first time the reference answer is read. Compare positions
    # as well as bytes, since zlib implementations can encode the same order differently.
    reference = RESULTS / "submission-top10.txt"
    answer = output / "submission-top10.txt"
    print("SHA-256", hashlib.sha256(answer.read_bytes()).hexdigest(), flush=True)
    if answer.read_bytes() == reference.read_bytes():
        print("Exact match with the submitted file.")
    else:
        verify_packed_submission(output / "submission.csv", test, reference)
        print("All top-10 positions match. The file encoding differs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--validate", action="store_true", help="Evaluate on day 4 without using test data"
    )
    mode.add_argument(
        "--refit",
        action="store_true",
        help="Train the final three models from the original train CSV",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        if args.validate:
            validate(args.data)
        else:
            run(args.data, args.output, args.refit)
