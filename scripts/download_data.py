"""Download the DataCo Smart Supply Chain dataset (CC BY 4.0) from Mendeley Data.

Source: Constante, F., Silva, F., Pereira, A. (2019). "DataCo SMART SUPPLY CHAIN FOR BIG
DATA ANALYSIS", Mendeley Data, V5, doi:10.17632/8gx2fvg2k6.5

Mendeley sits behind a browser challenge that blocks scripted downloads. Two ways in:
  1. Download DataCoSupplyChainDataset.csv by hand from
     https://data.mendeley.com/datasets/8gx2fvg2k6/5 into data/raw/ and run this script
     to verify it, or
  2. run with --mirror to fetch a byte-identical copy from a Hugging Face mirror.
Either way the file is checked against the SHA-256 hash that Mendeley publishes for
version 5, which is the proof that it is the same file.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

MIRROR = "https://huggingface.co/datasets/TychoTychoTycho/dataco-supply-chain/resolve/main"
FILES = {
    # name: sha256 published by Mendeley Data for version 5
    "DataCoSupplyChainDataset.csv": "fa6d022ed437155e1a2f0378710602848703c8a7f203f7ff5d77805bf8480aa6",
}
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    use_mirror = "--mirror" in sys.argv
    RAW.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        target = RAW / name
        if target.exists():
            got = sha256(target)
            if got == expected:
                print(f"ok      {name} (hash matches Mendeley v5)")
                continue
            print(f"FAILED  {name}: sha256 {got} != {expected}", file=sys.stderr)
            return 1
        if not use_mirror:
            print(f"missing {name}: download it from Mendeley into {RAW}, or rerun with --mirror")
            return 1
        url = f"{MIRROR}/{name}"
        print(f"fetch   {name}")
        urllib.request.urlretrieve(url, target)
        got = sha256(target)
        if got != expected:
            print(f"FAILED  {name}: sha256 {got} != {expected}", file=sys.stderr)
            return 1
        print(f"ok      {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
