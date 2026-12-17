"""Phase 3 trace tests: clusters, dual regimes, frozen scales, disjointness, outages."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRACES = ROOT / "data" / "traces"


def load_manifest():
    return json.loads((TRACES / "manifest.json").read_text())


def episode_dirs():
    return sorted(p for p in TRACES.glob("*_*/c*_ep*") if p.is_dir())


def test_counts_and_frozen_scales():
    m = load_manifest()
    scales = m["traffic_scales_frozen"]
    assert set(scales) == {"nominal", "stress"}
    assert abs(scales["nominal"] * m["raw_train_episode_mean_per_minute"] / 1200.0 - 0.75) < 1e-9
    assert abs(scales["stress"] * m["raw_train_episode_mean_per_minute"] / 1200.0 - 0.95) < 1e-9
    eps = m["episodes"]
    assert eps["v1_v2_train_nominal"]["episodes"] == 68
    assert eps["v1_v2_train_stress"]["episodes"] == 68
    assert eps["v1_v2_val_nominal"]["episodes"] == 20
    assert eps["v1_v2_test_nominal"]["episodes"] == 20
    assert eps["v1_v2_crossnode_test_nominal"]["episodes"] == 20
    assert eps["v1_v3_ghent_test_nominal"]["episodes"] == 20
    for ep in episode_dirs():
        meta = json.loads((ep / "meta.json").read_text())
        assert meta["traffic_scale_frozen"] == scales[meta["regime"]], f"{ep}: scale drift"
        assert meta["ticks"] == 6550 and meta["num_edges"] == 6
        assert meta["cluster_id"] in (0, 1, 2, 3)


def test_traffic_schema_and_spread():
    for ep in episode_dirs()[::37]:  # sample across all dirs/regimes/clusters
        meta = json.loads((ep / "meta.json").read_text())
        n = meta["num_edges"]
        rows = list(csv.DictReader(open(ep / "traffic.csv")))
        assert len(rows) == 6550 * n
        total = 0
        per_min = {}
        for r in rows:
            a = int(r["arrivals"])
            assert a >= 0
            total += a
            tick = int(r["tick"])
            if tick < 500:
                assert a == 0, f"{ep} warmup tick {tick} nonzero"
            else:
                per_min.setdefault((int(r["src_minute"]), int(r["edge_id"])), []).append(a)
        assert total == meta["canonical_total_arrivals_scaled"], f"{ep} sum mismatch"
        for key, vals in per_min.items():
            assert len(vals) == 10 and max(vals) - min(vals) <= 1, f"{ep} minute {key} bad spread"


def test_split_disjoint_cluster_purge():
    m = load_manifest()
    segs = {k: tuple(v) for k, v in m["segments_minutes"].items()}
    assert segs["val"][0] - segs["train"][1] >= 655
    assert segs["test"][0] - segs["val"][1] >= 655
    # per (split, cluster): windows inside segment, non-overlapping
    wins = {}
    for ep in episode_dirs():
        if ep.parent.name.startswith("v1_v2_") and "_test_" not in ep.parent.name and "crossnode" not in ep.parent.name:
            meta = json.loads((ep / "meta.json").read_text())
            split = meta["split"]
            a = meta["window_start_minute"]
            assert segs[split][0] <= a and a + 605 <= segs[split][1], f"{ep} outside segment"
            wins.setdefault((split, meta["cluster_id"], meta["regime"]), []).append((a, a + 605))
    for k, ivs in wins.items():
        ivs.sort()
        for i in range(len(ivs) - 1):
            assert ivs[i][1] <= ivs[i + 1][0], f"{k} windows overlap"
    for c in range(4):
        for reg in ("nominal", "stress"):
            for a in wins.get(("train", c, reg), []):
                for b in wins.get(("val", c, reg), []) + wins.get(("test", c, reg), []):
                    assert a[1] <= b[0] or b[1] <= a[0]
    # disjoint Irish pools incl cross-node reserve
    pools = {k: set(v) for k, v in m["v2_pools"].items()}
    cross = set(m["v2_cross_pool"])
    allp = list(pools.values()) + [cross]
    for i in range(len(allp)):
        for j in range(i + 1, len(allp)):
            assert not (allp[i] & allp[j]), "Irish session pools overlap"
    # clusters disjoint by construction check: 4 distinct app-set hashes per family
    for fam in ("clusters_main", "clusters_crossnode"):
        hs = [c["apps_sha256"] for c in m[fam]]
        assert len(set(hs)) == 4


def test_v35_manifest_capacity_matches_meta():
    man = json.loads((TRACES / "manifest_v35.json").read_text())
    n = 0
    for gname, grp in man["episodes"].items():
        for st in grp["episode_stats"]:
            meta = json.loads((TRACES / gname / st["episode"] / "meta.json").read_text())
            assert st["capacity_eff_mean"] == meta["capacity_eff_mean"], (gname, st["episode"])
            assert st["capacity_eff_min"] == meta["capacity_eff_min"], (gname, st["episode"])
            assert st["capacity_eff_max"] == meta["capacity_eff_max"], (gname, st["episode"])
            n += 1
    assert n == 280


def test_outages_valid_and_rule():
    m = load_manifest()
    assert m["v2_outage_rule"]["threshold_kbps_lt"] == 50
    assert m["v2_outage_rule"]["sustained_s_ge"] == 5
    for ep in episode_dirs():
        meta = json.loads((ep / "meta.json").read_text())
        min_ticks = 50 if meta["pairing"] == "v1_v2" else 10  # Irish >=5s; Ghent >=2 samples (~1s each)
        rows = list(csv.DictReader(open(ep / "outages.csv")))
        per_edge = {}
        for r in rows:
            a, b = int(r["t_start_tick"]), int(r["t_end_tick"])
            assert 0 <= a < b <= 6550, f"{ep} bad interval {(a, b)}"
            assert b - a >= min_ticks or b == 6550, f"{ep} interval below min duration: {(a,b)} (<{min_ticks} ticks, unless episode-end clipped)"
            per_edge.setdefault(int(r["edge_id"]), []).append((a, b))
        for e, ivs in per_edge.items():
            ivs.sort()
            for i in range(len(ivs) - 1):
                assert ivs[i][1] <= ivs[i + 1][0], f"{ep} edge {e} overlapping outages"

# ------------------------------------------------------------------ Phase 3.5 (v35)
import hashlib as _hashlib

import numpy as _np

V35_CACHE = ROOT / "data" / "raw_train_cache"
V35_SPLIT_NS = {"val_N6": 6, "val_N32": 32, "test_N6": 6, "crossnode_N6": 6,
                "ghent_unseen_N6": 6, "test_N64": 64, "test_N100": 100}
V35_DC_POOL = {label: ("val" if label.startswith("val_") else "test") for label in V35_SPLIT_NS}


def load_v35_manifest():
    return json.loads((TRACES / "manifest_v35.json").read_text())


def v35_split_names():
    return [f"v35_{label}_{mode}" for label in V35_SPLIT_NS for mode in ("derated", "faulty")]


def v35_episode_dirs(split_name):
    return sorted((TRACES / split_name).glob("ep*"))


def _sha256_file(p):
    h = _hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_v35_counts_modes_and_meta():
    m = load_v35_manifest()
    assert set(m["episodes"].keys()) == set(v35_split_names())
    dc_meta = json.loads((V35_CACHE / "dc_meta.json").read_text())
    for split_name in v35_split_names():
        info = m["episodes"][split_name]
        assert info["episodes"] == 20, split_name
        label = split_name[len("v35_"):].rsplit("_", 1)[0]
        mode = split_name.rsplit("_", 1)[1]
        assert info["capacity_mode"] == mode
        assert info["dc_pool"] == V35_DC_POOL[label]
        assert info["num_edges"] == V35_SPLIT_NS[label]
        eps = v35_episode_dirs(split_name)
        assert [p.name for p in eps] == [f"ep{i:03d}" for i in range(20)], split_name
        for ep in eps:
            for fn in ("traffic.csv", "outages.csv", "capacity.csv", "meta.json"):
                assert (ep / fn).exists(), f"{ep}/{fn} missing"
            meta = json.loads((ep / "meta.json").read_text())
            assert meta["capacity_mode"] == mode and meta["split"] == label
            assert meta["dc_pool"] == V35_DC_POOL[label]
            assert meta["num_edges"] == V35_SPLIT_NS[label]
            assert meta["ticks"] == 6550
            assert meta["beta"] == dc_meta["beta"] and meta["delta0"] == 0.10
            assert meta["locked"] == (not label.startswith("val_"))
            assert 0 <= meta["u_start_sample"] < 288
            assert meta["capacity_eff_max"] <= 108


def test_v35_capacity_bounds_and_mode_duplication():
    # sampled episodes across splits/modes (full N100 traffic readability checked separately by line count)
    sampled = []
    for label in V35_SPLIT_NS:
        for mode in ("derated", "faulty"):
            sampled.append(TRACES / f"v35_{label}_{mode}" / "ep000")
    sampled.append(TRACES / "v35_test_N100_derated" / "ep007")
    sampled.append(TRACES / "v35_val_N32_faulty" / "ep013")
    for ep in sampled:
        meta = json.loads((ep / "meta.json").read_text())
        rows = list(csv.DictReader(open(ep / "capacity.csv")))
        assert len(rows) == 6550, ep
        ticks = [int(r["tick"]) for r in rows]
        eff = [int(r["eff_tokens"]) for r in rows]
        assert ticks == list(range(6550))
        assert all(0 <= v <= 108 for v in eff), f"{ep} eff_tokens out of [0,108]"
        if meta["capacity_mode"] == "derated":
            assert min(eff) >= 96, f"{ep} derated eff below ceil(0.80*120)=96: min={min(eff)}"
    # traffic/outages duplicated across capacity modes; capacity differs in general
    for label in V35_SPLIT_NS:
        for ep_name in ("ep000", "ep003"):
            a = TRACES / f"v35_{label}_derated" / ep_name
            b = TRACES / f"v35_{label}_faulty" / ep_name
            assert _sha256_file(a / "traffic.csv") == _sha256_file(b / "traffic.csv"), (label, ep_name)
            assert _sha256_file(a / "outages.csv") == _sha256_file(b / "outages.csv"), (label, ep_name)


def test_v35_traffic_rows_and_spread_sample():
    for split_name, ep_name in (("v35_val_N6_derated", "ep000"), ("v35_val_N32_faulty", "ep000")):
        ep = TRACES / split_name / ep_name
        meta = json.loads((ep / "meta.json").read_text())
        n = meta["num_edges"]
        with open(ep / "traffic.csv") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 6550 * n, ep
        total = 0
        per_min = {}
        for r in rows:
            a = int(r["arrivals"]); assert a >= 0
            total += a
            tick = int(r["tick"])
            if tick < 500:
                assert a == 0
            else:
                per_min.setdefault((int(r["src_minute"]), int(r["edge_id"])), []).append(a)
        assert total == meta["canonical_total_arrivals_scaled"]
        for key, vals in per_min.items():
            assert len(vals) == 10 and max(vals) - min(vals) <= 1, f"{ep} minute {key} bad spread"
    # N100 line count (streaming count, no full parse)
    ep = TRACES / "v35_test_N100_faulty" / "ep000"
    with open(ep / "traffic.csv") as f:
        n_lines = sum(1 for _ in f)
    assert n_lines == 6550 * 100 + 1


def test_v35_dc_meta_disjoint_and_sampler_cache():
    dc_meta = json.loads((V35_CACHE / "dc_meta.json").read_text())
    pools = {p: set(v["hosts"]) for p, v in dc_meta["pools"].items()}
    assert set(pools) == {"train", "val", "test"}
    names = list(pools)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (pools[names[i]] & pools[names[j]]), f"DC pools overlap: {names[i]} {names[j]}"
    # locked calibration: beta = (0.90-0.25)/p99(u_train), u = overloaded-host fraction (>=90% util)
    assert abs(dc_meta["beta"] - 0.65 / dc_meta["p99_u_train"]) < 1e-9
    assert abs(dc_meta["u_cap"] - 0.10 / dc_meta["beta"]) < 1e-15
    assert dc_meta["delta0"] == 0.10
    assert "overloaded-host fraction" in dc_meta["u_definition"] and ">= 90%" in dc_meta["u_definition"]
    assert dc_meta["spike_band"]["lo"] == 0.10 and dc_meta["spike_band"]["hi"] == 0.45
    assert "fraction_in_band_train_faulty" in dc_meta["spike_band_train_theoretical"]
    assert dc_meta["quantiles_faulty_train_Ceff_over_C"]["median"] is not None
    # train-theoretical faulty median is in the brownout range by construction (~0.71);
    # realized medians are pool-dependent (test pool median overloaded fraction is 0.0)
    assert 0.65 <= dc_meta["quantiles_faulty_train_Ceff_over_C"]["median"] <= 0.85
    realized = dc_meta["realized_from_capacity_files"]["groups"]
    assert 0.65 <= realized["val_faulty"]["median"] <= 0.85
    for key, g in realized.items():
        if key.endswith("_derated"):
            assert g["min"] >= 0.80, f"{key} steady realized min {g['min']} < 0.80 (96 tokens scaled)"
    with _np.load(V35_CACHE / "dc_cache.npz") as z:
        assert set(z.files) >= {"days", "train_u", "val_u", "test_u", "train_u_p90", "val_u_p90", "test_u_p90"}
        for k in ("train_u", "val_u", "test_u"):
            assert z[k].shape == (len(dc_meta["days"]), 288), k
            assert float(z[k].min()) >= 0.0 and float(z[k].max()) <= 1.0, f"{k} overloaded fraction outside [0,1]"
    smeta = json.loads((V35_CACHE / "sampler_meta.json").read_text())
    train_len = smeta["train_segment_minutes"][1] - smeta["train_segment_minutes"][0]
    assert set(smeta["counts_files"].keys()) == {"4", "8", "16", "32"}
    for n_str, fname in smeta["counts_files"].items():
        with _np.load(V35_CACHE / fname) as z:
            assert set(z.files) == {f"rot{r}" for r in range(16)}
            for r in range(16):
                assert z[f"rot{r}"].shape == (train_len, int(n_str))
                assert z[f"rot{r}"].dtype == _np.int32
    sess = json.loads((V35_CACHE / "irish_train_sessions.json").read_text())
    assert len(sess["sessions"]) > 0


def test_v35_phase3_dirs_untouched_structure():
    # Phase-3 manifest/dirs still present under their original names, v35 separate
    m3 = load_manifest()
    assert set(m3["episodes"].keys()) == {
        "v1_v2_train_nominal", "v1_v2_train_stress", "v1_v2_val_nominal", "v1_v2_val_stress",
        "v1_v2_test_nominal", "v1_v2_test_stress", "v1_v2_crossnode_test_nominal",
        "v1_v2_crossnode_test_stress", "v1_v3_ghent_test_nominal", "v1_v3_ghent_test_stress"}
    assert (TRACES / "v1_v2_train_nominal").is_dir()
    for split_name in v35_split_names():
        assert not split_name.startswith("v1_")
        assert (TRACES / split_name).is_dir()

# ------------------------------------------------------------------ Phase-4 IoT locked
IOT_DIRS = {
    "iot_sensor_test": ("60x", 50, False),
    "iot_sensor_test_10x": ("10x", 300, False),
    "iot_sensor_test_1x": ("1x", 3000, True),
}


def test_iot_sensor_test_dirs():
    man = json.loads((TRACES / "manifest_iot.json").read_text())
    assert man["num_points"] == 136 and man["num_streams"] == 449
    assert man["zip_sha256"] == "c70415c02affbcbdc3e249c16b65b9d29ad29bc77afecb427d68dbbce2e6a191"
    assert man["metadata_sha256"].startswith("f0a900e6")
    assert man["validation"]["chosen_column_zero_based"] == 6
    assert man["validation"]["travel_time_identity_median_rel_err_subsample37"] < 0.05
    assert len(man["point_to_edge"]) == 136
    assert set(man["point_to_edge"].values()) == set(range(6))
    for dirname, (scale, tps, degenerate) in IOT_DIRS.items():
        info = man["episodes"][dirname]
        assert info["time_scale"] == scale and info["ticks_per_sample"] == tps
        assert info["degenerate_low_information"] is degenerate
        assert info["episodes"] == 20
        eps = sorted((TRACES / dirname).glob("ep*"))
        assert [p.name for p in eps] == [f"ep{i:03d}" for i in range(20)], dirname
        for ep in eps:
            for fn in ("traffic.csv", "outages.csv", "capacity.csv", "meta.json"):
                assert (ep / fn).exists(), f"{ep}/{fn} missing"
            meta = json.loads((ep / "meta.json").read_text())
            assert meta["locked"] is True and meta["split"] == dirname
            assert meta["num_edges"] == 6 and meta["ticks"] == 6550
            assert meta["time_scale"] == scale and meta["ticks_per_sample"] == tps
            assert meta["degenerate_low_information"] is degenerate
            assert meta["canonical_outages"] == 0
            assert len(meta["point_to_edge"]) == 136
        # capacity: rotated val derated series, eff_tokens <= 108 everywhere (sampled eps)
        for ep_name in ("ep000", "ep007", "ep019"):
            cap = list(csv.DictReader(open(TRACES / dirname / ep_name / "capacity.csv")))
            assert len(cap) == 6550
            assert all(0 <= int(r["eff_tokens"]) <= 108 for r in cap)
            out_rows = list(csv.DictReader(open(TRACES / dirname / ep_name / "outages.csv")))
            assert out_rows == [], "IoT outages.csv must be empty (no link state in source)"
    # full traffic parse on one episode per scale: rows, warmup zeros, totals
    for dirname, (_scale, _tps, _deg) in IOT_DIRS.items():
        ep = TRACES / dirname / "ep000"
        meta = json.loads((ep / "meta.json").read_text())
        total = 0
        n_rows = 0
        with open(ep / "traffic.csv") as f:
            for r in csv.DictReader(f):
                n_rows += 1
                a = int(r["arrivals"])
                assert a >= 0
                total += a
                if int(r["tick"]) < 500:
                    assert a == 0, f"{ep} warmup tick nonzero"
        assert n_rows == 6550 * 6
        assert total == meta["canonical_total_arrivals_scaled"]
