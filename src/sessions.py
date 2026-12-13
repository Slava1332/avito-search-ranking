"""Batch features for Reserve. Build each day independently, before filtering inactive searches."""

import re
from collections import defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd

from text_features import lexical_features


def read_days(path, days):
    """Keep stable row order, even if a single search spans several CSV chunks."""
    fields = dict(
        s="search_id",
        i="item_id",
        q="query",
        p="pctr",
        price="price",
        age="item_age_days",
        cat="category",
        loc="location_id",
        uv="user_views_7d",
        iv="user_item_views_7d",
        lv="user_logcat_views_7d",
        med="user_logcat_median_view_price_7d",
        h="user_logcat_hours_since_view",
    )
    columns = [*fields.values(), "title", "day"]
    if path.name == "train.csv.gz":
        columns.append("target")
    chunks = []
    for batch in pd.read_csv(
        path,
        usecols=columns,
        chunksize=100000,
        keep_default_na=False,
        na_values={fields[k]: [""] for k in ("uv", "iv", "lv", "med", "h")},
    ):
        chunk = batch.loc[batch.day.isin(days)].copy()
        chunks.append(chunk)
    frame = pd.concat(chunks, ignore_index=True)
    del chunks
    if set(frame.day.unique()) != set(days):
        raise ValueError(f"Expected days {days} in {path}")
    for day in days:
        rows = np.flatnonzero(frame.day.values == day)
        df = frame.iloc[rows].reset_index(drop=True)
        data = {}
        for key, col in fields.items():
            if key in ("s", "i", "q"):
                data[key] = pd.util.hash_pandas_object(df[col], index=False).to_numpy()
            else:
                data[key] = df[col].to_numpy(dtype="float32")
        y = (
            df.target.astype("float32")
            if "target" in df
            else pd.Series(-1.0, index=df.index, dtype="float32")
        )
        yield day, rows, pd.DataFrame(data), df[["query", "title"]], y


def tabular(frame, text, cache, day):
    """Recompute within-search ranks and scales on the original candidate lists."""
    sid = frame.s.to_numpy()
    n = groups(sid)[1]
    p = frame.p
    g = p.groupby(sid, sort=False)

    def standardize(v):
        group = v.groupby(sid, sort=False)
        return (v - group.transform("mean")) / group.transform("std").clip(lower=1e-6)

    size = g.transform("size").astype("float32")
    age = np.log1p(frame.age)
    return pd.DataFrame(
        dict(
            sid=sid,
            pctr=p,
            pctr_mean=g.transform("mean"),
            eda_pctr_std=g.transform("std"),
            pctr_percentile=(g.rank(method="min", ascending=False) / size).astype("float32"),
            search_size=size,
            log_user_views_7d=np.log1p(frame.uv),
            log_item_age_days=age,
            log_user_item_views_7d=np.log1p(frame.iv),
            price_zscore=standardize(np.log1p(frame.price)),
            age_zscore=standardize(age),
            joint_bge_zscore=cache[f"bge_{day}"],
            joint_lex_weighted_coverage=lexical_features(text, n)[:, 1],
        )
    )


def groups(sid):
    s = np.asarray(sid)
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    n = np.diff(starts, append=len(s))
    assert len(n) == pd.Series(s).nunique()
    g = np.repeat(np.arange(len(n)), n)
    return starts, n, g


def changes(f, partitions=1):
    # Sort by age only within a matching item, same day and location.
    # Use integer search codes to keep comparisons exact after group shifts.
    f = f.copy()
    f["sid"] = pd.factorize(f.s)[0]
    f["querycode"] = pd.factorize(f.q)[0]
    f["fold"] = f.s % partitions
    f = f.sort_values("age", kind="stable")
    group = f.groupby(["i", "uv", "loc", "fold"], sort=False)
    result = {}
    for name, step in [("later", -1), ("earlier", 1)]:
        other = group[["sid", "age", "p", "querycode", "lv", "med", "iv"]].shift(step)
        ok = other.sid.notna() & (other.age != f.age)
        a = f.loc[ok]
        b = other.loc[ok]
        sec = (b.age - a.age).abs() * 86400
        delta = (b.p - a.p) * (-step)
        log = np.log((b.p + 0.0001) / (a.p + 0.0001)) * (-step)
        pairs = [a.sid, b.sid]
        shared = delta.groupby(pairs, sort=False)
        med = shared.transform("median")
        rel = delta - med
        fields = dict(
            delta=delta,
            rel=rel,
            sec=np.log1p(sec),
            other=b.p,
            absdelta=delta.abs(),
            log=log,
            logrel=log - log.groupby(pairs, sort=False).transform("median"),
            size=shared.transform("size"),
            median=med,
            sameq=a.querycode == b.querycode,
            matchlv=a.lv == b.lv,
            matchmed=a.med == b.med,
            spread=rel.abs().groupby(pairs, sort=False).transform("median"),
            rank=shared.rank(ascending=False, method="min"),
            absrank=rel.abs().groupby(pairs, sort=False).rank(ascending=False, method="min"),
            extreme=rel.abs() - rel.abs().groupby(pairs, sort=False).transform("max"),
            unchanged=(delta == 0).groupby(pairs, sort=False).transform("mean"),
        )
        for k, v in fields.items():
            result[name + "_" + k] = v.astype("float32")
    return pd.DataFrame(result, index=f.index).fillna(-99).sort_index()


def pairs(f, parts):
    x = f[["s", "i", "uv", "p", "age", "h", "lv", "med", "iv", "q", "cat", "loc"]].copy()
    x["part"] = x.s % parts
    x["row"] = np.arange(len(f), dtype="int32")
    x["sid"] = pd.factorize(x.s)[0].astype("int32")
    x["rank"] = x.groupby("sid", sort=False).p.rank(ascending=False, pct=True)
    keys = ["i", "uv", "part"]
    x = x[x.duplicated(keys, keep=False)]
    m = x.merge(x, on=keys, suffixes=("", "2"), sort=False)
    m = m.loc[m.age2 > m.age].copy()
    m["seconds"] = (m.age2 - m.age) * 86400
    m["lag"] = (m.h2 - m.h) * 3600
    # Tolerance accommodates float32 day precision for older listings.
    m["clock"] = ((m.seconds - m.lag).abs() < 2.0 + 0.012 * m.age) & (m.lag > 0) & (m.lv == m.lv2)
    m["same_loc"] = m["loc"] == m.loc2
    m["same_q"] = m.q == m.q2
    m["same_cat"] = m.cat == m.cat2
    pair = m.groupby(["sid", "sid2"], sort=False)
    m["n"] = pair.row.transform("size")
    m["dt"] = pair.seconds.transform("median")
    m["agree"] = pair.clock.transform("max")
    m["lag_ok"] = m.clock & (m.lag > 0)
    keep = (
        m.agree
        | ((m.n >= 2) & (m.uv > 0))
        | ((m.n >= 3) & (m.dt <= 3600))
        | ((m.uv > 0) & m.same_loc & m.same_cat & (m.dt <= 7200) & (m.h.isna() | m.h2.isna()))
    )
    m = m[keep & (m.dt <= 86400)].copy()
    m["delta"] = m.p2 - m.p
    m["ratio"] = np.log((m.p2 + 0.0001) / (m.p + 0.0001))
    m["rankdiff"] = m["rank"] - m.rank2
    pair = m.groupby(["sid", "sid2"], sort=False)
    m["meddelta"] = pair.delta.transform("median")
    m["medratio"] = pair.ratio.transform("median")
    m["rel"] = m.delta - m.meddelta
    m["relratio"] = m.ratio - m.medratio
    m["dev"] = m.relratio.abs()
    m["mad"] = pair.dev.transform("median")
    m["stretch"] = m.relratio / (0.003 + m.mad)
    m["best"] = m.relratio - pair.relratio.transform("max")
    m["rpos"] = pair.relratio.rank(method="min", ascending=False)
    m["static"] = (m.delta == 0).groupby([m.sid, m.sid2], sort=False).transform("mean")
    m["precise"] = np.where(m.lag_ok, m.lag, m.dt)
    m["speed"] = m.relratio / np.log1p(m.precise.clip(lower=1))
    return m


def contrasts(m):
    keys = [m.sid, m.sid2]

    def stat(v, how):
        return v.groupby(keys, sort=False).transform(how)

    # Baseline relationship between scores on the two pages, with a ridge
    # towards a unit slope for short lists and nearly constant predictions.
    xc = m.p - stat(m.p, "mean")
    yc = m.p2 - stat(m.p2, "mean")
    slope = (stat(xc * yc, "sum") + 0.0003) / (stat(xc**2, "sum") + 0.0003)
    err = m.p2 - slope * m.p
    err -= stat(err, "median")
    m["slope"] = slope
    m["resid"] = err
    m["err_abs"] = err.abs()
    m["scale"] = stat(err.abs(), "median")
    m["rz"] = err / (0.00005 + m.scale)
    m["strength"] = err.abs() / (0.00005 + stat(err.abs(), "sum"))
    m["ratio_dominance"] = m.dev / (0.0001 + stat(m.dev, "sum"))
    m["dist"] = m.rel.abs()
    m["dominance"] = m.dist / (0.00001 + stat(m.dist, "sum"))
    m["avg_shift"] = stat(m.dist, "mean")
    m["off"] = m.delta.abs()
    m["relative"] = m.off / (0.00001 + stat(m.off, "median"))
    m["gap"] = m.p - stat(m.p, "max")
    m["gap2"] = m.p2 - stat(m.p2, "max")
    m["rank_move"] = m.rankdiff.abs()
    m["tie"] = stat((m.p2 == m.p).astype(float), "mean")
    m["step"] = stat(m.off.where(m.off > 0), "min")
    m["spread"] = stat(m.ratio, "std")
    m["elapsed"] = np.log1p(m.precise)
    m["density"] = m.off / (1 + m.elapsed)
    return m


def summarize(m, prior):
    row = "row2" if prior else "row"
    label = "before_" if prior else "after_"
    first = m.sort_values("dt", kind="stable").drop_duplicates(row).set_index(row)
    cols = [
        "agree",
        "same_q",
        "n",
        "elapsed",
        "dominance",
        "ratio_dominance",
        "strength",
        "rz",
        "rank_move",
        "rankdiff",
        "slope",
    ]
    if not prior:
        cols += [
            "step",
            "scale",
            "tie",
            "mad",
            "avg_shift",
            "gap",
            "gap2",
            "spread",
            "resid",
            "err_abs",
            "density",
            "relative",
            "relratio",
            "stretch",
            "speed",
            "dist",
            "dev",
            "rank",
            "rank2",
        ]
    a = first[cols].copy()
    g = m.groupby(row, sort=False)
    a["count"] = g.sid.size()
    a["length"] = g.elapsed.max()
    for k in ["strength", "dominance", "off", "rank_move", "dev", "n"]:
        a[k + "_max"] = g[k].max()
        a[k + "_mean"] = g[k].mean()
    return a.astype("float32").add_prefix(label)


def covariates(f):
    group = f.groupby("s", sort=False)
    return pd.DataFrame(
        dict(
            p=f.p,
            rank=group.p.rank(ascending=False),
            pmean=group.p.transform("mean"),
            pgap=f.p - group.p.transform("max"),
            age=f.age,
            price=f.price,
            relative=np.log1p(f.price) - np.log1p(group.price.transform("median")),
            uv=f.uv,
            iv=f.iv,
            lv=f.lv,
            size=group.p.transform("size"),
        ),
        dtype="float32",
    )


def link_features(frame, parts):
    """Pair statistics for all rows, indexed by the original row number."""
    m = contrasts(pairs(frame, parts))
    return pd.concat([summarize(m, True), summarize(m, False)], axis=1)


def pointwise_frame(f, y, active, d, parts, z, link):
    """Keep all repeated items and a deterministic sample of the remaining items."""
    linked = ((z.earlier_size > 0) | (z.later_size > 0)).to_numpy(copy=True)
    linked[link.index] = True
    # Same sampling fraction among inactive and active pages.
    take = linked | (np.random.default_rng(311 + d).random(len(y)) < 0.18)
    c = covariates(f).loc[take]
    c["cat"] = f.loc[take, "cat"]
    c["med"] = f.loc[take, "med"]
    x = pd.concat([c, z.loc[take].replace(-99, np.nan), link], axis=1).astype("float32")
    assert x.index.equals(c.index)
    x["part"] = (f.s % parts).loc[take]
    x["active"] = active[take]
    x["linked"] = linked[take]
    x["row"] = np.cumsum(active)[take] - 1
    x["y"] = y[take]
    return x


def design(f, base, u, r):
    st, n, g = groups(f.sid)
    x = pd.DataFrame(
        dict(
            adj=u,
            base=base,
            rank=f.pctr_percentile,
            p=f.pctr,
            pm=f.pctr_mean,
            std=f.eda_pctr_std,
            views=f.log_user_views_7d,
            age=f.log_item_age_days,
            repeat=f.log_user_item_views_7d,
            price=f.price_zscore,
            size=f.search_size,
            text=f.joint_bge_zscore,
            coverage=f.joint_lex_weighted_coverage,
        )
    )
    x["peak"] = np.maximum.reduceat(u, st)[g]
    x["floor"] = np.minimum.reduceat(u, st)[g]
    x["fraction"] = np.add.reduceat(u != 0, st)[g] / n[g]
    x["lead"] = x.peak - u
    x["joint"] = base + u
    for direction in ("earlier", "later"):
        t = r.filter(regex="^" + direction + "_").copy()
        t = t.where(t[direction + "_size"] > 0)
        t[direction + "_absrel"] = t[direction + "_logrel"].abs()
        t[direction + "_z"] = t[direction + "_logrel"] / (0.003 + t[direction + "_spread"])
        x = pd.concat([x, t], axis=1)
    ok = (r.earlier_size > 0).to_numpy(copy=True)
    ok |= (r.later_size > 0).to_numpy()
    return x.astype("float32"), ok | (u != 0)


def extend(x, sid, a):
    """Compare each score against alternatives and attach sparse neighbour features."""
    assert x.index.equals(pd.RangeIndex(len(x)))
    extra = {}
    for k in ["joint", "base", "adj", "later_absdelta", "later_absrel", "later_sec"]:
        v = x[k]
        g = v.groupby(sid, sort=False)
        extra[k + "_gap"] = v - g.transform("max")
        extra[k + "_top"] = g.rank(ascending=False, method="min")
        extra[k + "_mean"] = g.transform("mean")
    return pd.concat([x, pd.DataFrame(extra), a.reindex(x.index)], axis=1).astype("float32")


@lru_cache(100000)
def words(s):
    return frozenset(
        w[:5]
        for w in re.findall(r"[а-яa-z0-9]+", s.lower().replace("ё", "е"))
        if len(w) > 1 or w.isdigit()
    )


def previous(f, parts, st):
    m = pairs(f, parts)
    shared = m.loc[
        m.agree | (m.same_loc & m.same_cat & (m.n >= 3) & (m.dt <= 1800) & (m.uv > 0)),
        ["sid", "sid2", "dt", "agree", "n"],
    ].drop_duplicates(["sid", "sid2"])
    # Allow changes of query without a common listing only on distinctive histories.
    a = f.iloc[st].reset_index(drop=True).copy()
    a["sid"] = np.arange(len(a))
    a["part"] = a.s % parts
    keys = ["part", "uv", "lv", "med", "loc", "cat"]
    ok = a[(a.lv >= 3) & (a.uv >= 10) & (a.med > 0) & a.h.notna()][keys + ["sid", "h"]]
    more = ok.merge(ok, on=keys, suffixes=("", "2"))
    more["dt"] = (more.h2 - more.h) * 3600
    more = more[(more.dt > 0) & (more.dt <= 1800)].copy()
    more["n"] = 0
    more["agree"] = False
    edges = pd.concat([shared, more[shared.columns]], ignore_index=True).drop_duplicates(
        ["sid", "sid2"]
    )
    edges = edges[edges.dt > 0].sort_values("dt", kind="stable")
    assert (a.part.values[edges.sid] == a.part.values[edges.sid2]).all()
    linked = defaultdict(list)
    for x, z, dt, agree, n in edges.itertuples(index=False, name=None):
        if len(linked[z]) < 6:
            linked[z].append((x, float(dt), 1.0 if agree else 0.72 if n else 0.55))
    return linked


def sim_matrix(tokens, qt, size):
    vocab = {w: i for i, w in enumerate(sorted(set().union(*tokens)))}
    mat = np.zeros((len(tokens), len(vocab)), np.float32)
    for i, t in enumerate(tokens):
        for w in t:
            mat[i, vocab[w]] = 1.0
    weights = np.array([0.10 if w in qt else 1.6 if w.isdigit() else 1.0 for w in vocab])
    mat *= np.sqrt(weights * (0.5 + np.log((len(tokens) + 1) / (mat.sum(0) + 1))))
    mat /= np.linalg.norm(mat, axis=1, keepdims=True).clip(min=0.01)
    return mat[:size] @ mat.T


def context(frame, text, active, parts, x):
    """Compare listings with the ensemble leaders. Neighbouring pages affect token weights."""
    st, n, g = groups(frame.s)
    active = active[st]
    prev = previous(frame, parts, st)
    future = {}
    for b, group in prev.items():
        for a, dt, q in group:
            future.setdefault(a, []).append((b, dt, q))
    titles = text.title.to_numpy(dtype=object)
    queries = text["query"].to_numpy(dtype=object)[st]
    item = frame.i.values
    p = frame.p.values
    price = np.log1p(frame.price.values)
    age = np.log1p(frame.age.values)
    assert np.allclose(x.p, p[active[g]])
    joint = x.joint.values
    adj = x.adj.values
    base = x.base.values
    results = {}
    start = 0
    for a in np.flatnonzero(active):
        k = n[a]
        sl = slice(start, start + k)
        start += k
        rows = np.arange(st[a], st[a] + k)
        following = sorted(future.get(a, []), key=lambda t: t[1])[:4]
        others = [np.arange(st[j], st[j] + n[j]) for j, _, _ in following]
        block = np.concatenate([rows, *others])
        qt = words(queries[a])
        tokens = [words(t) for t in titles[block]]
        sim = sim_matrix(tokens, qt, k)
        same = item[rows, None] == item[None, block]
        gap = price[rows, None] - price[None, block]
        distance = np.abs(gap)
        near = np.exp(-distance / 0.5)
        corr = np.tanh(gap)
        fresh = np.tanh(age[rows, None] - age[None, block])

        def add(name, v):
            if name not in results:
                results[name] = np.zeros(len(x), np.float32)
            results[name][sl] += v

        def affinity(label, w):
            m = len(w)
            # Omit self even on a related page. No predicted choices from other slates.
            wt = (~same[:, :m]) * w[None, :]
            wt = wt / np.maximum(wt.sum(1, keepdims=True), 1e-6)

            def feature(key, v):
                add(label + key, (v[:, :m] * wt).sum(1))

            feature("_title", sim)
            feature("_price", near)
            feature("_joint", sim * near)
            feature("_distance", distance.clip(max=2))
            feature("_direction", corr)
            feature("_discount", sim * (gap < -0.03) * (gap > -0.8))
            feature("_age", fresh)
            feature("_fresh", sim * fresh)
            add(label + "_nearest", np.max(sim[:, :m] * np.sqrt(wt), axis=1))

        def weights(z):
            return np.exp((z - z.max()).clip(min=-15))

        affinity("base", weights(1.3 * base[sl]))
        if adj[sl].max() > 0.6:
            affinity("anchor", weights(joint[sl]) * (adj[sl] > 0.6))
        if not following:
            continue
        w = np.zeros(len(block))
        t = k
        for (j, dt, conf), idx in zip(following, others):
            strength = conf / (1 + dt / 900.0)
            prob = weights((p[idx] - p[idx].mean()) / max(0.008, p[idx].std()))
            w[t : t + len(idx)] = strength * prob / prob.sum()
            t += len(idx)
            nq = words(queries[j])
            if nq == qt:
                continue
            for label, ws in [("new", nq - qt), ("gone", qt - nq), ("whole", nq)]:
                if not ws:
                    continue
                hit = np.array([len(terms & ws) / len(ws) for terms in tokens[:k]])
                add("query_" + label, strength * hit)
                add("query_full_" + label, strength * (hit == 1))
            budget = price[idx]
            add("query_budget", strength * np.exp(-abs(price[rows] - np.median(budget))))
        affinity("page", w)
    assert start == len(x)
    return pd.DataFrame(results).sort_index(axis=1)


def center(x, n):
    st = n.cumsum() - n
    g = np.repeat(np.arange(len(n)), n)
    mean = (np.add.reduceat(x, st, axis=0) / n[:, None]).astype("float32")
    return x - mean[g]


def context_matrix(x, sid, f):
    ctrl = (
        x[["base", "adj", "rank", "p", "age", "price", "repeat", "text", "coverage"]]
        .fillna(0)
        .copy()
    )
    ctrl["low"] = x.adj.clip(upper=0)
    ctrl["later"] = x.later_size > 0
    ctrl["earlier"] = x.earlier_size > 0
    ctrl["profile"] = x.adj > 0.6
    ctrl["head"] = x.base.clip(lower=1)
    ctrl["budget"] = x.price.abs().fillna(0)
    n = groups(sid)[1]
    arr = center(np.column_stack([ctrl, f]).astype("float32"), n)
    return arr, n, ctrl.shape[1], f.columns.to_numpy(str)
