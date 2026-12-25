#!/usr/bin/env python3
"""Benchmark files and checkpoints for one cluster (run where there is internet).

    HF_HOME=<cache> python scripts/fetch_data.py --out <data>/lmudata [--models smolvlm llava15_7b ...]

The multiple-choice benchmarks are VLMEvalKit's TSV files, taken from the Hugging
Face mirror mm-eval/VLMEvalKit (the original host's certificate has expired) and
checked against the md5 sums that VLMEvalKit and LSVD list.
"""

import argparse
import hashlib
import os
from pathlib import Path

MD5 = {"ScienceQA_TEST": "e42e9e00f9c59a80d8a5db35bc32b71f", "SEEDBench_IMG": "68017231464752261a2526d6ca3a10c0"}


def md5(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    from huggingface_hub import hf_hub_download, snapshot_download

    from vislane.models import HF_ID
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--benchmarks", nargs="*", default=list(MD5))
    ap.add_argument("--models", nargs="*", default=[], choices=list(HF_ID))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.benchmarks:
        src = Path(hf_hub_download("mm-eval/VLMEvalKit", f"{name}.tsv", repo_type="dataset"))
        got = md5(src)
        if got != MD5[name]:
            raise SystemExit(f"{name}: md5 {got}, expected {MD5[name]}")
        dst = args.out / f"{name}.tsv"
        dst.unlink(missing_ok=True)
        # relative, so the link holds where the same disk is mounted under another path
        dst.symlink_to(os.path.relpath(src.parent.resolve() / src.name, args.out.resolve()))
        print("ok", name, got, flush=True)
    for name in args.models:
        path = snapshot_download(HF_ID[name], allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model", "*.jinja"])
        print("ok", name, path, flush=True)


if __name__ == "__main__":
    main()
