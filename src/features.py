"""Prepare tabular, history and attribute features from candidate rows."""

import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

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

def prepare_candidates(path, cache):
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


UNIT_GROUPS = {
    "capacity": {
        10**6: "mb мб мбайт",
        10**9: "gb гб гбайт",
        10**12: "tb тб тбайт",
        2**20: "mib миб",
        2**30: "gib гиб",
        2**40: "tib тиб",
    },
    "power": {1: "mw мвт", 1_000: "w вт watt ватт", 1_000_000: "kw квт"},
    "battery": {1: "mah мач", 1_000: "ah ач"},
    "screen": {1_000: 'inch inches дюйм дюйма дюймов " ″'},
    "length": {1_000: "mm мм", 10_000: "cm см"},
    "frequency": {1_000: "khz кгц", 10**6: "mhz мгц", 10**9: "ghz ггц"},
}
UNITS = {
    unit: (kind, factor)
    for kind, factors in UNIT_GROUPS.items()
    for factor, spellings in factors.items()
    for unit in spellings.split()
}
UNIT_ALTERNATIVES = "|".join(map(re.escape, sorted(UNITS, key=len, reverse=True)))
QUANTITY = re.compile(rf"(?<!\w)([0-9]{{1,6}}(?:[.,][0-9]{{1,3}})?)\s*({UNIT_ALTERNATIVES})(?!\w)")
NUMBER = re.compile(r"(?<![0-9])[0-9]{1,7}(?:[.,][0-9]{1,3})?(?![0-9])")
HAS_DIGIT = re.compile(r"[0-9０-９]")
FAMILY_ALIASES = {
    "айфон": "iphone", "айпад": "ipad", "пиксель": "pixel", "плейстейшен": "ps",
    "playstation": "ps", "пс": "ps", "пс5": "ps5", "ваз": "vaz", "бмв": "bmw",
    "редми": "redmi", "реалми": "realme", "хонор": "honor",
}
MODEL_PREFIXES = {
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "m", "n", "p", "q", "r", "s", "t", "v", "w", "x", "z",
    "iphone", "ipad", "pixel", "ps", "rtx", "gtx", "rx", "vaz", "bmw", "redmi", "realme", "honor",
}
HOMOGLYPHS = str.maketrans("авсенкмортху", "abcehkmoptxy")
DASHES = str.maketrans("\u2010\u2011\u2013\u2014\u2212", "-----")
MODEL = re.compile(r"(?<!\w)([a-zа-я]{1,8})(\s*-\s*|\s*)([0-9]{1,5})([a-zа-я]{0,4})(?!\w)")
CPU = re.compile(r"(?<!\w)(i[3579]|ryzen\s+[3579]|райзен\s+[3579])\s*[- ]\s*([0-9]{4,5})([a-zа-я]{0,3})(?!\w)")
SUFFIX_ALIASES = {
    "pro max": "promax", "про макс": "promax", "про max": "promax", "pro макс": "promax",
    "promax": "promax", "промакс": "promax", "pro": "pro", "про": "pro", "max": "max", "макс": "max",
    "mini": "mini", "мини": "mini", "plus": "plus", "плюс": "plus", "ultra": "ultra",
    "ультра": "ultra", "ti": "ti", "super": "super", "супер": "super",
}
SUFFIX = re.compile(r"\s+(" + "|".join(sorted(SUFFIX_ALIASES, key=len, reverse=True)) + r")(?!\w)")
NAMES = [
    "attr_query_model_count", "attr_title_model_count", "attr_model_matches",
    "attr_model_version_matches", "attr_model_missing_share", "attr_model_conflict_families",
    "attr_model_variant_conflict", "attr_query_amount_count", "attr_title_amount_count",
    "attr_amount_matches", "attr_amount_missing_share", "attr_amount_conflict_families",
    "attr_amount_family_matches", "attr_capacity_match", "attr_capacity_conflict",
    "attr_number_match_share", "attr_numbers_disjoint",
]
EMPTY = frozenset()

def canonical_number(value):
    whole, _, fraction = value.replace(",", ".").partition(".")
    return whole.lstrip("0") or "0", fraction.rstrip("0")

@lru_cache(maxsize=65536)
def describe(value):
    if not HAS_DIGIT.search(value):
        return EMPTY, EMPTY, EMPTY
    normalized = unicodedata.normalize("NFKC", value).lower().replace("ё", "е").translate(DASHES)
    numbers = frozenset(canonical_number(m[0]) for m in NUMBER.finditer(normalized))
    quantities = set()

    def collect_amount(match):
        raw, unit = match.groups()
        kind, factor = UNITS[unit]
        whole, fraction = canonical_number(raw)
        numer = int(whole + fraction) * factor
        quantities.add((kind, numer // 10 ** len(fraction)))
        return " "

    model_text = QUANTITY.sub(collect_amount, normalized)
    models = set()

    def collect_cpu(match):
        family, version, suffix = match.groups()
        models.add((" ".join(family.replace("райзен", "ryzen").split()), version, suffix.translate(HOMOGLYPHS)))
        return " "

    model_text = CPU.sub(collect_cpu, model_text)
    for match in MODEL.finditer(model_text):
        raw_family, gap, version, suffix = match.groups()
        family = FAMILY_ALIASES.get(raw_family, raw_family.translate(HOMOGLYPHS))
        if family not in MODEL_PREFIXES and (gap.strip() != "-" and (gap or not family.isascii())):
            continue
        if suffix:
            suffix = SUFFIX_ALIASES.get(suffix, suffix.translate(HOMOGLYPHS))
        else:
            separate_suffix = SUFFIX.match(model_text, match.end())
            if separate_suffix:
                suffix = SUFFIX_ALIASES[separate_suffix[1]]
        models.add((family, version, suffix))
    return frozenset(models), frozenset(quantities), numbers

def values_by_family(values):
    by_family = defaultdict(set)
    for family, *details in values:
        by_family[family].add(tuple(details))
    return by_family

def family_comparison(query, title):
    if not (query and title):
        return set(), set()
    q_families = values_by_family(query)
    t_families = values_by_family(title)
    shared = q_families.keys() & t_families.keys()
    conflicts = {family for family in shared if not q_families[family] & t_families[family]}
    return shared, conflicts

def compare(query, title):
    q_models, q_amounts, q_numbers = describe(query)
    t_models, t_amounts, t_numbers = describe(title)
    matching_models = q_models & t_models
    q_versions = {(family, version) for family, version, _ in q_models}
    t_versions = {(family, version) for family, version, _ in t_models}
    matching_versions = q_versions & t_versions
    _, model_conflicts = family_comparison(q_versions, t_versions)
    matching_amounts = q_amounts & t_amounts
    shared_amounts, amount_conflicts = family_comparison(q_amounts, t_amounts)
    return (
        len(q_models), len(t_models), len(matching_models), len(matching_versions),
        (len(q_models) - len(matching_models)) / max(len(q_models), 1), len(model_conflicts),
        any((family, version) in matching_versions and (family, version, suffix) not in matching_models
            for family, version, suffix in q_models),
        len(q_amounts), len(t_amounts), len(matching_amounts),
        (len(q_amounts) - len(matching_amounts)) / max(len(q_amounts), 1), len(amount_conflicts),
        len(shared_amounts), any(kind == "capacity" for kind, _ in matching_amounts),
        "capacity" in amount_conflicts,
        len(q_numbers & t_numbers) / max(len(q_numbers), 1),
        bool(q_numbers and t_numbers and q_numbers.isdisjoint(t_numbers)),
    )

def prepare_attributes(data, cache, part):
    blocks = []
    row_type = np.dtype((np.float32, len(NAMES)))
    source = data / f"{part}.csv.gz"
    for batch in search_batches(source):
        if part == "train":
            ids = batch["search_id"].to_numpy()
            starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
            sizes = np.diff(starts, append=len(batch))
            active = np.maximum.reduceat(batch["target"].to_numpy(), starts) > 0
            batch = batch.loc[np.repeat(active, sizes)]
        pairs = zip(batch["query"].fillna(""), batch["title"].fillna(""))
        blocks.append(np.fromiter((compare(query, title) for query, title in pairs), dtype=row_type, count=len(batch)))

    features = np.concatenate(blocks)
    destination = cache / f"attributes_{part}.npz"
    with NamedTemporaryFile(dir=cache, suffix=".npz", delete=False) as temporary:
        staged = Path(temporary.name)
        np.savez(temporary, x=features, names=NAMES)
    staged.replace(destination)
    print(f"{part}: {features.shape[0]:,} rows, {features.shape[1]} attribute features", flush=True)
    for name in ("attr_query_model_count", "attr_model_matches", "attr_query_amount_count", "attr_amount_matches"):
        print(f"{name}: {(features[:, NAMES.index(name)] > 0).mean():.2%} of rows", flush=True)
