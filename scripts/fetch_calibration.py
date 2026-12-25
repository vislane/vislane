#!/usr/bin/env python3
"""Calibration prompts from the instruction mixture of LLaVA-1.5 -> <out>/draws.json and <out>/images/.

    python scripts/fetch_calibration.py --out <data>/llava665k [--seeds 0 1 2] [--samples 1024 256 256]

Downloads the mixture's text (llava_v1_5_mix665k.json, 1 GB), shuffles its conversations about photographs once per
seed, and fetches the images of the first ones from their original hosts: COCO train2017, Visual Genome (GQA uses the
same photographs) and Open Images (TextVQA). Text-only conversations are left out, and so is a conversation whose image
cannot be fetched. Only the image and the first question are kept, no answers.
draws.json: {seed: [{image, prompt}, ...]}; the first n of a seed are its draw of size n.

--covers draws from the conversations about the book covers of OCR-VQA as well, an eighth of the mixture. The covers
come from the copy of OCR-VQA on the Hugging Face hub (its shards, 7 GB, are deleted once read with --discard).
"""

import argparse
import json
import random
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MIX = "https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K/resolve/main/llava_v1_5_mix665k.json"
VG = "https://cs.stanford.edu/people/rak248/"
COVERS = "howard-hou/OCR-VQA"


def urls(path: str) -> list[str]:
    source, rest = path.split("/", 1)
    name = rest.rsplit("/", 1)[-1]
    return {"coco": [f"http://images.cocodataset.org/{rest}"], "vg": [VG + rest], "gqa": [f"{VG}VG_100K/{name}", f"{VG}VG_100K_2/{name}"],
            "textvqa": [f"https://open-images-dataset.s3.amazonaws.com/train/{name}"]}[source]


def covers(paths: set[str], out: Path, discard: bool) -> None:
    """The images ocr_vqa/images/<id>.<ext> from the copy of OCR-VQA on the hub."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    left = {Path(p).stem: out / "images" / p for p in paths if not (out / "images" / p).exists()}
    for name in sorted(HfApi().list_repo_files(COVERS, repo_type="dataset")):
        if not left or not name.endswith(".parquet"):
            continue
        shard = Path(hf_hub_download(COVERS, name, repo_type="dataset"))
        f = pq.ParquetFile(shard)
        for g in range(f.num_row_groups):
            ids = f.read_row_group(g, columns=["image_id"])["image_id"].to_pylist()
            if left.keys() & set(ids):
                for i, image in zip(ids, f.read_row_group(g, columns=["image"])["image"].to_pylist()):
                    if i in left:
                        to = left.pop(i)
                        to.parent.mkdir(parents=True, exist_ok=True)
                        to.write_bytes(image["bytes"])
        if discard:
            shard.resolve().unlink()
            shard.unlink()
    print(f"{len(left)} book covers not found", flush=True)


def fetch(path: str, out: Path) -> bool:
    to = out / "images" / path
    if to.exists():
        return True
    if path.startswith("ocr_vqa/"):                                  # fetched before, or missing
        return False
    to.parent.mkdir(parents=True, exist_ok=True)
    for url in urls(path):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(to.with_suffix(".part"), "wb") as f:
                shutil.copyfileobj(r, f)
            to.with_suffix(".part").rename(to)
            return True
        except OSError:
            continue
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--samples", type=int, nargs="+", default=[1024, 256, 256])
    ap.add_argument("--covers", action="store_true", help="with the book covers of OCR-VQA")
    ap.add_argument("--discard", action="store_true", help="delete the shards of OCR-VQA once they are read")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mix = args.out / "mix665k.json"
    if not mix.exists():
        urllib.request.urlretrieve(MIX, mix.with_suffix(".part"))
        mix.with_suffix(".part").rename(mix)
    sources = ("coco", "vg", "gqa", "textvqa") + ("ocr_vqa",) * args.covers
    pool = [r for r in json.loads(mix.read_text()) if r.get("image", "").split("/")[0] in sources]
    print(len(pool), "conversations about images", flush=True)
    draws = {seed: [pool[i] for i in random.Random(seed).sample(range(len(pool)), n + n // 8)]                # some in reserve
             for seed, n in zip(args.seeds, args.samples, strict=True)}
    if args.covers:
        covers({r["image"] for rows in draws.values() for r in rows if r["image"].startswith("ocr_vqa/")}, args.out, args.discard)
    with ThreadPoolExecutor(8) as threads:
        for (seed, rows), n in zip(draws.items(), args.samples):
            there = list(threads.map(lambda r: fetch(r["image"], args.out), rows))
            draws[seed] = [{"image": r["image"], "prompt": r["conversations"][0]["value"].replace("<image>", "").strip()}
                           for r, ok in zip(rows, there) if ok][:n]
            print(f"seed {seed}: {len(draws[seed])} prompts, {there.count(False)} images not found", flush=True)
            assert len(draws[seed]) == n
    (args.out / "draws.json").write_text(json.dumps(draws))


if __name__ == "__main__":
    main()
