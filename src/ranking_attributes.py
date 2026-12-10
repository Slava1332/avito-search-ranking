"""Compare model numbers and explicitly stated attributes in queries and titles."""


import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
from ranking_features import search_batches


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


DASHES = str.maketrans("‐‑–—−", "-----")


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


def make_cache(data, cache, part):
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
