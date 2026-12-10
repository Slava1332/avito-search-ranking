"""CatBoost search ranking with linear-gain YetiRank at cutoff ten."""


import numpy as np
from catboost import CatBoostRanker, FeaturesData, Pool
from ranking_metric import evaluator


LOSS = "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition;permutations=4;num_neighbors=3"


METRIC = "NDCG:top=10;type=Base;denominator=LogPosition"


CATEGORICAL = {"category", "location_id"}


def feature_data(split):
    names = [name for name in split.names if name != "same_location_share"
             and not name.startswith(("history_", "attr_"))]
    numeric = [name for name in names if name not in CATEGORICAL]
    categorical = [name for name in names if name in CATEGORICAL]
    num_data = np.ascontiguousarray(split.x[:, [split.names.index(name) for name in numeric]], dtype=np.float32)
    cat_data = None
    if categorical:
        values = split.x[:, [split.names.index(name) for name in categorical]]
        cat_data = np.where(np.isfinite(values), values, -1).astype(np.int32).astype(str).astype(object)
    return FeaturesData(
        num_feature_data=num_data, cat_feature_data=cat_data,
        num_feature_names=numeric, cat_feature_names=categorical or None,
    )


def labeled_pool(split, threads):
    groups = np.repeat(np.arange(len(split.sizes), dtype=np.int32), split.sizes)
    return Pool(feature_data(split), label=split.y, group_id=groups, thread_count=threads)


def train_catboost(train, threads, *, valid=None, rounds=None):
    training = labeled_pool(train, threads)
    validation = labeled_pool(valid, threads) if valid is not None else None
    params = {
        "loss_function": LOSS, "eval_metric": METRIC,
        "iterations": rounds or 144, "depth": 6, "learning_rate": 0.075,
        "l2_leaf_reg": 5, "border_count": 80, "max_ctr_complexity": 1,
        "random_seed": 31, "thread_count": threads, "allow_writing_files": False,
        "use_best_model": False, "verbose": False,
    }
    if validation is not None:
        params["od_type"] = "Iter"
        params["od_wait"] = 36
    model = CatBoostRanker(**params)
    model.fit(training, eval_set=validation)
    best_iteration = model.tree_count_
    if valid is not None:
        exact = evaluator(valid)
        period = 8
        best = -np.inf
        for step, scores in enumerate(model.staged_predict(validation, eval_period=period, thread_count=threads), 1):
            iteration = min(step * period, model.tree_count_)
            score = exact(scores)
            if score > best:
                best, best_iteration = score, iteration
        native_best = model.get_best_iteration() + 1
        if 1 <= native_best <= model.tree_count_:
            native_exact = exact(model.predict(validation, ntree_end=native_best, thread_count=threads))
            if native_exact > best:
                best_iteration = native_best
        model.shrink(ntree_end=best_iteration)
    return model, best_iteration


def predict_catboost(model, split, threads):
    candidates = Pool(feature_data(split), thread_count=threads)
    return model.predict(candidates, thread_count=threads)
