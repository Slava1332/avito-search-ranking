"""Build search-relative, user-history and text features in bounded CSV batches."""


import re
from functools import lru_cache
import numpy as np
import pandas as pd


KEYS = ["search_id", "item_id"]


BASE_COLUMNS = [
    "pctr", "category", "location_id", "user_known", "user_history_present",
    "user_logcat_view_share_7d", "price_vs_user_logcat_median_7d",
]


LOG_COLUMNS = [
    "price", "item_age_days", "user_views_7d", "user_item_views_7d",
    "user_logcat_views_7d", "user_item_hours_since_view",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
]


TEXT_FEATURES = [
    "query_words", "title_words", "query_chars", "title_chars", "title_digits",
    "matched_words", "matched_share", "matched_title_share", "matched_prefixes",
    "matched_digits", "matched_digit_share", "character_overlap", "character_dice",
    "matched_phrase", "matched_start", "normalized_equal", "matched_longest_word",
]


EDA_TEXT_FEATURES = ["eda_query_unique_words", "eda_full_query_match", "eda_numeric_match"]


WORD_PATTERN = re.compile(r"[^\W_]+", flags=re.UNICODE)


REDACTED = "[скрыто]"


@lru_cache(maxsize=32768)
def text_parts(value):
    words = WORD_PATTERN.findall(value.lower().replace("ё", "е").replace(REDACTED, " "))
    normalized = " ".join(words)
    unique = frozenset(words)
    prefixes = frozenset(word[:4] for word in unique)
    digits = frozenset(word for word in unique if any(char.isdigit() for char in word))
    padded = " " + normalized + " "
    trigrams = frozenset(padded[i:i + 3] for i in range(len(padded) - 2))
    longest = max(unique, key=lambda word: (len(word), word), default="")
    return normalized, len(words), unique, prefixes, digits, trigrams, longest


def text_features(query, title):
    q, nq, qw, qp, qd, qt, longest = text_parts(query)
    t, nt, tw, tp, td, tt, _ = text_parts(title)
    words = len(qw & tw)
    digits = len(qd & td)
    chars = len(qt & tt)
    unique_query_words = len(qw)
    return (
        nq, nt, len(q), len(t), len(td), words, words / max(unique_query_words, 1),
        words / max(len(tw), 1), len(qp & tp) / max(len(qp), 1),
        digits, digits / max(len(qd), 1), chars / max(len(qt), 1),
        2 * chars / max(len(qt) + len(tt), 1),
        bool(q and q in t), bool(q and t.startswith(q)), bool(q and q == t),
        longest in tw, unique_query_words, unique_query_words >= 3 and words == unique_query_words,
        digits > 0,
    )


def build_features(data, groups):
    f = {col: data[col].to_numpy(dtype=np.float32) for col in BASE_COLUMNS}
    for col in LOG_COLUMNS:
        values = data[col].to_numpy(dtype=np.float32)
        f[f"log_{col}"] = np.log1p(np.maximum(values, 0))

    per_search = pd.DataFrame({
        "pctr": f["pctr"],
        "price": f["log_price"],
        "age": f["log_item_age_days"],
    }).groupby(groups, sort=False)
    pctr = per_search["pctr"]
    f["search_size"] = pctr.transform("size").to_numpy()
    for col in ("pctr", "price", "age"):
        values = per_search[col]
        raw = f["pctr"] if col == "pctr" else f["log_price" if col == "price" else "log_item_age_days"]
        mean = values.transform("mean").to_numpy()
        std = values.transform("std").to_numpy()
        if col == "pctr":
            pctr_std = std
        f[f"{col}_mean"] = mean
        f[f"{col}_relative"] = raw - mean
        f[f"{col}_zscore"] = (raw - mean) / np.maximum(std, 1e-6)
        f[f"{col}_rank"] = values.rank(ascending=False, method="min").to_numpy()
        f[f"{col}_percentile"] = f[f"{col}_rank"] / f["search_size"]
    f["pctr_gap_to_max"] = pctr.transform("max").to_numpy() - f["pctr"]
    f["pctr_gap_to_min"] = f["pctr"] - pctr.transform("min").to_numpy()
    f["pctr_vs_mean"] = f["pctr"] / np.maximum(f["pctr_mean"], 1e-6)
    f["same_location_share"] = (
        data.groupby([groups, "location_id"], sort=False)["pctr"].transform("size").to_numpy()
        / f["search_size"]
    )

    pairs = zip(data["query"].fillna(""), data["title"].fillna(""))
    row_dtype = np.dtype((np.float32, len(TEXT_FEATURES) + len(EDA_TEXT_FEATURES)))
    text = np.fromiter((text_features(q, t) for q, t in pairs), dtype=row_dtype, count=len(data))
    f.update(zip(TEXT_FEATURES, text[:, :len(TEXT_FEATURES)].T))
    similarities = pd.DataFrame({key: f[key] for key in ("matched_prefixes", "character_overlap")})
    by_search = similarities.groupby(groups, sort=False)
    for key in similarities:
        f[f"{key}_gap_to_max"] = by_search[key].transform("max").to_numpy() - f[key]
        f[f"{key}_relative"] = f[key] - by_search[key].transform("mean").to_numpy()

    f.update(zip(EDA_TEXT_FEATURES, text[:, len(TEXT_FEATURES):].T))
    # Rows arrive in lexical item ID order, so equal pCTR scores retain that order.
    pctr_position = pctr.rank(ascending=False, method="first", na_option="bottom").to_numpy()
    mid_pctr = (pctr_position >= 11) & (pctr_position <= 30)
    cutoff_candidate = pctr_position == np.minimum(f["search_size"], 10)
    cutoff_scores = pd.Series(np.where(cutoff_candidate, f["pctr"], np.nan))
    cutoff = cutoff_scores.groupby(groups, sort=False).transform("max").to_numpy()
    f["eda_pctr_rank_11_30"] = mid_pctr
    f["eda_full_query_match_mid_pctr"] = f["eda_full_query_match"] * mid_pctr
    f["eda_numeric_match_mid_pctr"] = f["eda_numeric_match"] * mid_pctr
    f["eda_pctr_gap_to_top10"] = cutoff - f["pctr"]
    f["eda_pctr_std"] = pctr_std
    return np.column_stack(list(f.values())).astype(np.float32, copy=False), list(f)


def search_batches(path, rows_per_batch=150_000):
    dtypes = {key: "string" for key in KEYS}
    dtypes.update({key: "float32" for key in [*BASE_COLUMNS, *LOG_COLUMNS]})
    dtypes["day"] = "int8"
    if path.name == "train.csv.gz":
        dtypes["target"] = "int8"
    carry = None
    for chunk in pd.read_csv(path, dtype=dtypes, chunksize=rows_per_batch):
        if carry is not None:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        split = chunk["search_id"].searchsorted(chunk["search_id"].iloc[-1], side="left")
        carry = chunk.iloc[split:].copy()
        if split:
            yield chunk.iloc[:split]
    if carry is not None and len(carry):
        yield carry


def prepare(path, cache):
    training = path.name == "train.csv.gz"
    part = "train" if training else "test"
    total_rows = 0
    previous_search = ""
    for batch, raw in enumerate(search_batches(path)):
        search = raw["search_id"].to_numpy()
        items = raw["item_id"].to_numpy()
        if search[0] <= previous_search or np.any(search[1:] < search[:-1]):
            raise ValueError(f"Searches must be in lexical order in {path.name}")
        same = search[1:] == search[:-1]
        if np.any(items[1:][same] <= items[:-1][same]):
            raise ValueError(f"Items must be unique and in lexical order in {path.name}")
        previous_search = search[-1]
        group_starts = np.r_[0, np.flatnonzero(~same) + 1]
        sizes = np.diff(np.r_[group_starts, len(raw)]).astype(np.int32)
        day = raw["day"].to_numpy()[group_starts]
        target = raw["target"].to_numpy() if training else np.empty(0, dtype=np.int8)
        if training:
            active = np.maximum.reduceat(target, group_starts) > 0
            keep = np.repeat(active, sizes)
            raw = raw.loc[keep].reset_index(drop=True)
            target = target[keep]
            day, sizes = day[active], sizes[active]
        groups = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
        features, names = build_features(raw, groups)
        np.savez(cache / f"{part}_{batch:03d}.npz", x=features, sizes=sizes, day=day, y=target, names=names)
        total_rows += len(raw)
        if (batch + 1) % 4 == 0:
            print(f"{part}: {batch + 1} batches, {total_rows:,} rows prepared", flush=True)
    print(f"{part}: completed, {total_rows:,} rows prepared", flush=True)
