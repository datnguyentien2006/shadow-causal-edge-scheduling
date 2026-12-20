"""Build a compact manifest/archive of V1 TRAIN + VALIDATION splits only.

Path-agnostic via V2_DATA_ROOT (default C:/MMT_261/data).
Hard guarantee: zero files from the six locked held-out Test splits.
Upload result as a PRIVATE Kaggle Dataset 'edge-sched-v2-trainval'.
"""
import argparse
import hashlib
import json
import os
import zipfile
from pathlib import Path

FORBIDDEN_PREFIXES = (
    "v35_test_N6", "v35_crossnode_N6", "v35_ghent_unseen_N6",
    "iot_sensor_test", "v35_test_N64", "v35_test_N100",
)
ROOT_DIST = Path(__file__).resolve().parent / "dist"


def is_forbidden(path_str):
    norm = str(path_str).replace("\\", "/")
    for pref in FORBIDDEN_PREFIXES:
        if f"/{pref}_" in "/" + norm or norm.endswith("/" + pref) or ("/" + pref + "/") in "/" + norm:
            return True
        if norm.startswith(pref) or f"/traces/{pref}" in "/" + norm:
            return True
    return False


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect(data_root):
    root = Path(data_root) / "traces"
    allowed_dirs = [root / "v1_v2_train_nominal"] + sorted(root.glob("v35_val_N*"))
    files = []
    for d in allowed_dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root)
            if is_forbidden(str(rel)):
                raise AssertionError(f"FORBIDDEN test-split file reached: {rel}")
            files.append({"path": str(rel).replace("\\", "/"), "size": p.stat().st_size,
                           "sha256": sha256_file(p), "abs": str(p)})
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--zip", action="store_true", help="also build the Kaggle dataset archive")
    ap.add_argument("--out", default="v2/kaggle/trainval_manifest.json")
    a = ap.parse_args()
    data_root = os.environ.get("V2_DATA_ROOT", "C:/MMT_261/data")
    files = collect(data_root)
    # hard assertion pass
    bad = [f for f in files if is_forbidden(f["path"])]
    assert not bad, bad
    by_dir = {}
    for f in files:
        top = "/".join(f["path"].split("/")[:1])
        by_dir[top] = by_dir.get(top, 0) + 1
    total_mb = round(sum(f["size"] for f in files) / 1e6, 1)
    print(f"[kaggle] data_root={data_root} files={len(files)} total={total_mb} MB by_dir={by_dir}")
    print(f"[kaggle] ZERO test-split leakage asserted over {len(FORBIDDEN_PREFIXES)} forbidden prefixes")
    if a.dry_run:
        print("[kaggle] dry-run: manifest NOT written")
        return
    manifest = {"dataset": "edge-sched-v2-trainval", "data_root": data_root,
                "n_files": len(files), "total_mb": total_mb,
                "forbidden_prefixes": list(FORBIDDEN_PREFIXES),
                "files": [{k: f[k] for k in ("path", "size", "sha256")} for f in files]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(manifest, indent=1))
    print(f"[kaggle] wrote {a.out}")
    if a.zip:
        zpath = ROOT_DIST / "edge-sched-v2-trainval.zip"
        zpath.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for f in files:
                z.write(f["abs"], arcname=f["path"])
        # Re-open the FINAL archive and assert zero test-split entries.
        with zipfile.ZipFile(zpath) as z:
            names = z.namelist()
        bad = [n for n in names if is_forbidden(n)]
        assert not bad, f"FORBIDDEN test-split entries inside archive: {bad[:5]}"
        raw_mb = sum(f["size"] for f in files) / 1e6
        comp_mb = zpath.stat().st_size / 1e6
        print(f"[kaggle] wrote {zpath} files={len(names)} compressed={comp_mb:.1f} MB "
              f"uncompressed={raw_mb:.1f} MB test_leakage=0")


if __name__ == "__main__":
    main()
