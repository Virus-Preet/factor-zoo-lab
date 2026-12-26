"""Download the pinned Open Source Asset Pricing (Chen-Zimmermann) inputs.

Source : https://huggingface.co/datasets/OpenSourceAP/CrossSection
Release: Data-Release-2026.10   (dataset commit pinned below, CC-BY-4.0)
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.parse
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

HF_REPO = "OpenSourceAP/CrossSection"
HF_COMMIT = "ad1dfba5a6d80c4ce53ce6b8127f5a949dda1e40"
RELEASE = "Data-Release-2026.10"

FILES = {
    # local name -> path inside the dataset repo
    "PredictorLSretWide.parquet": "Portfolios/Full Sets OP/PredictorLSretWide.parquet",
    "SignalDoc.csv": "SignalDoc.csv",
    "PredictorSummary.xlsx": "Portfolios/Full Sets OP/PredictorSummary.xlsx",
}


def url_for(repo_path: str) -> str:
    quoted = urllib.parse.quote(repo_path, safe="/")
    return f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_COMMIT}/{quoted}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(force: bool = False) -> dict[str, Path]:
    RAW.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for name, repo_path in FILES.items():
        dst = RAW / name
        if force or not dst.exists() or dst.stat().st_size == 0:
            tmp = dst.with_suffix(dst.suffix + ".part")
            print(f"downloading {name} <- {repo_path}", flush=True)
            with requests.get(url_for(repo_path), stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        fh.write(chunk)
            tmp.replace(dst)
        out[name] = dst
    record = {
        "dataset": HF_REPO,
        "release": RELEASE,
        "commit": HF_COMMIT,
        "license": "CC-BY-4.0",
        "files": {n: {"bytes": (RAW / n).stat().st_size, "sha256": sha256(RAW / n)} for n in FILES},
    }
    (RAW / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    return out


if __name__ == "__main__":
    force = "--force" in sys.argv
    paths = fetch(force=force)
    for n, p in paths.items():
        print(f"{n:30s} {p.stat().st_size:>10,d} bytes")
