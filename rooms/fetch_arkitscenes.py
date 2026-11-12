#!/usr/bin/env python3
"""Fetch ONLY the ARKitScenes 3DOD box-annotation JSONs (no images, depth, or meshes).

URL pattern, from the official download script (apple-aiml-research/ARKitScenes, formerly
apple/ARKitScenes, download_data.py at commit 474aaa83d7b1c9080619d8485de2d7c885c01fc5):

    ARkitscense_url = 'https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1'
    raw dataset, asset 'annotation' -> f"{ARkitscense_url}/raw/{split}/{video_id}/{video_id}_3dod_annotation.json"

The 3DOD dataset itself is served only as one zip per video (images + depth + mesh + annotation), so the
annotation-only path is the raw dataset's 'annotation' asset, which is the same {video_id}_3dod_annotation.json
file. Video ids and folds come from the official threedod/3dod_train_val_splits.csv (saved copy, md5-checked
against the repository at the commit above).

Downloaded files are untrusted data. They are never executed; they are only checked by md5 (against the
S3 ETag when it is a plain md5) and parsed with json.loads. Run with: python3 -I fetch_arkitscenes.py SPLIT_CSV OUT_DIR
"""
import concurrent.futures as cf
import csv
import datetime as dt
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1"
REPO_COMMIT = "474aaa83d7b1c9080619d8485de2d7c885c01fc5"
N_THREADS = 8
TIMEOUT = 60
RETRIES = 4


def fetch_one(video_id, fold, out_dir):
    url = f"{BASE}/raw/{fold}/{video_id}/{video_id}_3dod_annotation.json"
    dst_dir = os.path.join(out_dir, fold)
    dst = os.path.join(dst_dir, f"{video_id}_3dod_annotation.json")
    rec = {"video_id": video_id, "fold": fold, "url": url, "path": os.path.relpath(dst, out_dir)}
    last_err = None
    for attempt in range(RETRIES):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "xr-minimization-study/1.0"})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                body = resp.read()
                etag = (resp.headers.get("ETag") or "").strip('"')
                last_mod = resp.headers.get("Last-Modified")
            md5 = hashlib.md5(body).hexdigest()
            if etag and "-" not in etag and etag != md5:
                raise IOError(f"md5 {md5} != ETag {etag}")
            doc = json.loads(body.decode("utf-8"))  # parse only; never executed
            if not isinstance(doc, dict) or "data" not in doc:
                raise ValueError("JSON has no 'data' key")
            tmp = dst + ".tmp"
            with open(tmp, "wb") as f:
                f.write(body)
            os.replace(tmp, dst)
            rec.update({"ok": True, "bytes": len(body), "md5": md5,
                        "sha256": hashlib.sha256(body).hexdigest(),
                        "etag_md5_match": bool(etag) and "-" not in etag and etag == md5,
                        "last_modified": last_mod, "n_boxes_raw": len(doc.get("data") or []),
                        "attempts": attempt + 1})
            return rec
        except (urllib.error.URLError, urllib.error.HTTPError, IOError, ValueError, TimeoutError) as e:
            last_err = f"{type(e).__name__}: {e}"
            code = getattr(e, "code", None)
            if code in (403, 404):
                break
            time.sleep(2 * (attempt + 1))
    rec.update({"ok": False, "error": last_err})
    return rec


def main():
    split_csv, out_dir = sys.argv[1], sys.argv[2]
    out_dir = os.path.abspath(out_dir)
    with open(split_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if r["fold"] in ("Training", "Validation")]
    for fold in ("Training", "Validation"):
        os.makedirs(os.path.join(out_dir, fold), exist_ok=True)
    started = dt.datetime.now(dt.timezone.utc)
    t0 = time.time()
    with cf.ThreadPoolExecutor(N_THREADS) as ex:
        recs = list(ex.map(lambda r: fetch_one(r["video_id"], r["fold"], out_dir), rows))
    elapsed = time.time() - t0
    ok = [r for r in recs if r["ok"]]
    bad = [r for r in recs if not r["ok"]]
    by_fold = {fold: {"requested": sum(1 for r in recs if r["fold"] == fold),
                      "ok": sum(1 for r in ok if r["fold"] == fold),
                      "failed": sum(1 for r in bad if r["fold"] == fold)} for fold in ("Training", "Validation")}
    manifest = {"source": BASE, "repo": "github.com/apple-aiml-research/ARKitScenes", "repo_commit": REPO_COMMIT,
                "split_csv": os.path.basename(split_csv),
                "split_csv_md5": hashlib.md5(open(split_csv, "rb").read()).hexdigest(),
                "fetched_utc": started.isoformat(timespec="seconds"), "elapsed_s": round(elapsed, 1),
                "by_fold": by_fold, "total_bytes": sum(r["bytes"] for r in ok),
                "etag_md5_verified": sum(1 for r in ok if r["etag_md5_match"]),
                "files": recs}
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    lines = [
        f"ARKitScenes 3DOD annotation-only fetch, started {started.isoformat(timespec='seconds')} (UTC), "
        f"elapsed {elapsed:.0f} s, {N_THREADS} threads",
        f"source: {BASE}/raw/{{fold}}/{{video_id}}/{{video_id}}_3dod_annotation.json "
        f"(raw 'annotation' asset in download_data.py, repo commit {REPO_COMMIT[:12]})",
        f"video list: official threedod/3dod_train_val_splits.csv, md5 {manifest['split_csv_md5']}, "
        f"{len(rows)} videos",
        "nothing else was fetched: no images, depth, meshes, trajectories, metadata.csv or point clouds",
    ]
    for fold, c in by_fold.items():
        lines.append(f"{fold}: requested {c['requested']}, ok {c['ok']}, failed {c['failed']}")
    lines.append(f"total {len(ok)} files, {manifest['total_bytes'] / 1e6:.2f} MB; md5 matched the S3 ETag for "
                 f"{manifest['etag_md5_verified']} of {len(ok)}; every file parsed as JSON with a 'data' list")
    lines.append(f"retried (>1 attempt) but succeeded: {sum(1 for r in ok if r['attempts'] > 1)}")
    for r in bad:
        lines.append(f"FAILED {r['fold']} {r['video_id']}: {r['error']}")
    with open(os.path.join(out_dir, "fetch.log"), "a") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
