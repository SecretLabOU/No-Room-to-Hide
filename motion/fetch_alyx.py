"""Download only the motion CSVs needed for the motion study.

Source: "Who is Alyx?" dataset (Rack et al. 2023), GitHub cschell/who-is-alyx,
tag v2.1 (Zenodo DOI 10.5281/zenodo.8379914), license CC BY-NC-SA 4.0.
The repository stores DVC pointer files; the CSVs live on the authors' DVC
HTTP remote (https://downloads.hci.informatik.uni-wuerzburg.de/cschell/who-is-alyx/),
addressed by md5 as <remote>/<md5[:2]>/<md5[2:]>.

We fetch only players 42-76 (the 90 Hz recordings) and only vr-controllers*.csv
(head and controller poses).  Every file is checked against the size and md5 in
its DVC pointer.  Downloaded files are treated as untrusted data: they are only
read as bytes here and parsed as CSV later; nothing from them is executed.

The data are not redistributed here (CC BY-NC-SA 4.0). The README passes OUT_DIR=data/alyx;
without it, OUT defaults to motion/data (git-ignored).

Usage:  python -I fetch_alyx.py [OUT_DIR]
"""
import hashlib
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

COMMIT = "eecdd254fc2a93283a99bf552e4fb5efcda32ac4"  # tag v2.1
REPO = "cschell/who-is-alyx"
REMOTE = "https://downloads.hci.informatik.uni-wuerzburg.de/cschell/who-is-alyx"
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
FIRST_HIGH_RATE_PLAYER = 42  # README: frame-rate bug fixed from player 42 on (90 Hz)


def get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "xr-minimization-study/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def parse_pointer(text):
    """Parse the tiny YAML of a DVC pointer without a YAML library."""
    md5 = size = path = None
    for line in text.splitlines():
        s = line.strip().lstrip("- ").strip()
        if s.startswith("md5:"):
            md5 = s.split(":", 1)[1].strip()
        elif s.startswith("size:"):
            size = int(s.split(":", 1)[1].strip())
        elif s.startswith("path:"):
            path = s.split(":", 1)[1].strip()
    if not (md5 and size and path) or len(md5) != 32 or not all(c in "0123456789abcdef" for c in md5):
        raise ValueError("bad DVC pointer: %r" % text[:200])
    if "/" in path or ".." in path:
        raise ValueError("unexpected path in pointer: %r" % path)
    return md5, size, path


def md5_of(fn):
    h = hashlib.md5()
    with open(fn, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download(item, out):
    player, date, md5, size, name = item
    dst_dir = os.path.join(out, "raw", "players", player, date)
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, name)
    if os.path.exists(dst) and os.path.getsize(dst) == size and md5_of(dst) == md5:
        return dst, "cached"
    url = "%s/%s/%s" % (REMOTE, md5[:2], md5[2:])
    tmp = dst + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "xr-minimization-study/1.0"})
    h = hashlib.md5()
    n = 0
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            h.update(chunk)
            f.write(chunk)
            n += len(chunk)
    if n != size or h.hexdigest() != md5:
        os.remove(tmp)
        raise IOError("checksum/size mismatch for %s" % dst)
    os.replace(tmp, dst)
    return dst, "downloaded"


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT
    os.makedirs(out, exist_ok=True)
    tree = json.loads(get("https://api.github.com/repos/%s/git/trees/%s?recursive=1" % (REPO, COMMIT)))
    assert not tree.get("truncated")
    blobs = [t["path"] for t in tree["tree"] if t["type"] == "blob"]
    ptrs = [p for p in blobs if p.startswith("players/") and "/vr-controllers" in p and p.endswith(".csv.dvc")]
    # sessions per player (directory = recording date)
    sessions = {}
    for p in ptrs:
        _, player, date, _ = p.split("/")
        if int(player) >= FIRST_HIGH_RATE_PLAYER:
            sessions.setdefault(player, set()).add(date)
    keep = {pl for pl, ds in sessions.items() if len(ds) == 2}
    dropped = sorted(set(sessions) - keep)
    items = []
    for p in sorted(ptrs):
        _, player, date, _ = p.split("/")
        if player not in keep:
            continue
        txt = get("https://raw.githubusercontent.com/%s/%s/%s" % (REPO, COMMIT, p)).decode("utf-8")
        md5, size, name = parse_pointer(txt)
        items.append((player, date, md5, size, name))
    # demographics table (player id, self-reported height, ...); used only for one
    # descriptive check (head height vs reported height), never as a feature
    os.makedirs(os.path.join(out, "meta"), exist_ok=True)
    with open(os.path.join(out, "meta", "summary.csv"), "wb") as f:
        f.write(get("https://raw.githubusercontent.com/%s/%s/summary.csv" % (REPO, COMMIT)))
    total = sum(i[3] for i in items)
    print("players with 2 high-rate sessions: %d (dropped single-session: %s)" % (len(keep), dropped))
    print("files: %d, total %.2f GB" % (len(items), total / 1e9))
    if total > 15e9:
        sys.exit("refusing: more than 15 GB")
    manifest = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(download, it, out): it for it in items}
        for fu in as_completed(futs):
            it = futs[fu]
            dst, status = fu.result()
            print(status, dst, flush=True)
            manifest.append({"player": it[0], "date": it[1], "file": it[4], "md5": it[2], "size": it[3]})
    manifest.sort(key=lambda m: (m["player"], m["date"], m["file"]))
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump({"repo": REPO, "commit": COMMIT, "tag": "v2.1", "doi": "10.5281/zenodo.8379914",
                   "remote": REMOTE, "license": "CC BY-NC-SA 4.0", "files": manifest}, f, indent=1)
    print("done")


if __name__ == "__main__":
    main()
