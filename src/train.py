"""Fit the submitted ranking ensemble from prepared feature caches."""


import argparse
import json
from pathlib import Path
import numpy as np
import torch
from ranking_catboost import predict_catboost, train_catboost
from ranking_context import predict_context, train_context
from ranking_deep_slate import fit_deep_slate
from ranking_lexical_idf import CORRECTION_WEIGHT
from ranking_shortlist import top_rows
from data_cache import Split, adjust_test_recency, scale_scores
from ranking_metric import evaluator
from joint_features import candidate_scores, read_joint
from ranking_inputs import contact_evaluator
from shortlist_bonus import cross_residual
from ranking_contact import BOOSTS, fit as fit_contact
from ranking_output import BGE_WEIGHT, publish


DAYS = (3, 4)


BASE_CAT_TREES = 149


BASE_CONTEXT_EPOCHS = 4


JOINT_CAT_TREES = 157


DEEP_EPOCHS = 6


DEEP_VALIDATION_HORIZON = 10


JOINT_SHARE = 0.40


NEURAL_SHARE = 0.35


SEED_SHARE = 0.30


CONTACT_SHARE = 0.15


BGE_LOGIT = "joint_bge_logit"


LEXICAL_RESIDUAL = "joint_lex_supported_residual"


def base_features(split):
    """View the prepared columns that precede the joint BGE and lexical blocks."""
    start = split.names.index(BGE_LOGIT)
    return Split(split.x[:, :start], split.y, split.sizes, split.day, split.names[:start])


def add_lexical_and_bge(base, split):
    """Rebuild the narrow shortlist correction from the BGE logits in the joint cache."""
    logits = split.x[:, split.names.index(BGE_LOGIT)]
    rows = top_rows(split.sizes, base)
    rows = rows[np.isfinite(logits[rows])]
    mapped = (rows, np.arange(len(rows), dtype=np.int64))
    bge = cross_residual(logits[rows], mapped, split.sizes, row_order=True)
    lexical = split.x[:, split.names.index(LEXICAL_RESIDUAL)].astype(np.float64)
    return base + BGE_WEIGHT * bge + CORRECTION_WEIGHT * lexical


def unit_scores(raw, sizes):
    return scale_scores(np.asarray(raw, dtype=np.float64), sizes)


def tree_and_context_scores(train, candidates, threads, *, validate=False):
    base_train = base_features(train)
    base_candidates = base_features(candidates)
    base_valid = base_candidates if validate else None
    print("Fitting base CatBoost", flush=True)
    model, trees = train_catboost(base_train, threads, valid=base_valid,
                                 rounds=None if validate else BASE_CAT_TREES)
    cat = unit_scores(predict_catboost(model, base_candidates, threads), candidates.sizes)

    print("Fitting base Context", flush=True)
    model, epochs = train_context(base_train, threads, valid=base_valid,
                                  rounds=None if validate else BASE_CONTEXT_EPOCHS)
    context = unit_scores(predict_context(model, base_candidates, threads), candidates.sizes)
    base = 0.70 * cat + 0.30 * context
    lexical = add_lexical_and_bge(base, candidates)

    print("Fitting joint CatBoost", flush=True)
    valid = candidates if validate else None
    model, joint_trees = train_catboost(train, threads, valid=valid,
                                       rounds=None if validate else JOINT_CAT_TREES)
    unit = unit_scores(predict_catboost(model, candidates, threads), candidates.sizes)
    scores = candidate_scores(lexical, unit, candidates.sizes, JOINT_SHARE)
    print(f"Fitted lengths: base CatBoost {trees}, Context {epochs}, joint CatBoost {joint_trees}", flush=True)
    return scores


def neural_scores(train, candidates, joint, threads, *, validate=False):
    print("Fitting DeepSlate seed 87", flush=True)
    model, _ = fit_deep_slate(train, candidates if validate else None, threads,
                              seed=87, epochs=DEEP_VALIDATION_HORIZON if validate else DEEP_EPOCHS)
    deep = candidate_scores(joint, unit_scores(predict_context(model, candidates, threads), candidates.sizes),
                            candidates.sizes, NEURAL_SHARE)
    print("Fitting DeepSlate seed 173", flush=True)
    model, _ = fit_deep_slate(train, None, threads, seed=173, epochs=DEEP_EPOCHS)
    seed = candidate_scores(joint, unit_scores(predict_context(model, candidates, threads), candidates.sizes),
                            candidates.sizes, NEURAL_SHARE)
    incumbent = (1 - SEED_SHARE) * deep + SEED_SHARE * seed

    print("Fitting contact-weighted DeepSlate", flush=True)
    model = fit_contact(train, threads, BOOSTS["contact300"])
    contact = candidate_scores(joint, unit_scores(predict_context(model, candidates, threads), candidates.sizes),
                               candidates.sizes, NEURAL_SHARE)
    final = (1 - CONTACT_SHARE) * incumbent + CONTACT_SHARE * contact
    return incumbent, final


def contacts_in_top10(split, scores):
    groups = np.repeat(np.arange(len(split.sizes)), split.sizes)
    starts = np.cumsum(split.sizes, dtype=np.int64) - split.sizes
    ranks = np.arange(len(scores)) - starts[groups]
    order = np.lexsort((-scores, groups))
    return int(np.count_nonzero((split.y[order] == 3) & (ranks < 10)))


def evaluate(args, train):
    results = {}
    for day in DAYS:
        earlier = train.subset(train.day <= day - 2)
        valid = train.subset(train.day == day)
        if not len(earlier.y) or not len(valid.y):
            raise ValueError(f"No available training or validation rows for day {day}")
        print(f"Day {day}: training through day {day - 2}", flush=True)
        joint = tree_and_context_scores(earlier, valid, args.threads, validate=True)
        incumbent, final = neural_scores(earlier, valid, joint, args.threads, validate=True)
        ndcg = evaluator(valid)
        contact_count, contacts = contact_evaluator(valid)
        metrics = {}
        for name, scores in (("neural_ensemble", incumbent), ("contact_ensemble", final)):
            contact_ndcg, rate = contacts(scores)
            metrics[name] = {"ndcg_at_10": ndcg(scores), "contact_ndcg_at_10": contact_ndcg,
                             "contact_hits": round(rate * contact_count) if contact_count else 0,
                             "contact_rows_at_10": contacts_in_top10(valid, scores),
                             "contact_searches": contact_count, "searches": ndcg.search_count}
        results[day] = metrics
        print(json.dumps({"day": day, **metrics}), flush=True)
    return results


def run(args):
    train = read_joint(args, "train")
    if args.validate:
        evaluate(args, train)
        return

    test = read_joint(args, "test")
    if train.names != test.names:
        raise ValueError("Prepared train and test feature columns differ")
    adjust_test_recency(test)
    joint = tree_and_context_scores(train, test, args.threads)
    _, final = neural_scores(train, test, joint, args.threads)
    publish(args, test, final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--work", type=Path, default=Path(".work"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--base-cache", type=Path, help="Override the base cache at WORK/base")
    parser.add_argument("--joint-cache", type=Path, help="Override the joint cache at WORK/joint")
    parser.add_argument("--validate", action="store_true", help="Evaluate days 3 and 4 with a full day gap")
    parser.set_defaults(lexical_only=False)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    args.cache = args.base_cache if args.base_cache is not None else args.work / "base"
    args.joint = args.joint_cache if args.joint_cache is not None else args.work / "joint"
    torch.set_num_interop_threads(1)
    run(args)


if __name__ == "__main__":
    main()
