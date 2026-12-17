"""Run systems with their weights stored in 4 bits by bitsandbytes, and save their outputs.

    python scripts/deploy_eval.py --yad path/to/YAD

The storage is described in yobyt5/deploy.py and needs a GPU. Decoding is
greedy with the token limits and batch sizes of the main runs. With
--sample the run covers a seeded random sample of the test sentences.

Each run writes <system>.bnb4-full.greedy.jsonl, one {"id", "hyp"} object per
sentence with `id` the YAD test line index, and a .meta.json file. A run
whose output exists is skipped.
"""

import argparse
import json
import os
import platform
import random
import time
from pathlib import Path

import bitsandbytes
import torch
import transformers

from yobyt5.data import REPO, SYSTEMS, YAD_TEST, load_yad
from yobyt5.deploy import KIND, load_4bit, storage_report
from yobyt5.generation import generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yad", required=True, help="clone of github.com/ajesujoba/YAD")
    ap.add_argument("--systems", nargs="+", default=["yo-byt5", "mt5-base"], choices=list(SYSTEMS))
    ap.add_argument("--sample", type=int, help="use a random sample of this many test sentences")
    ap.add_argument("--first", type=int, help="use only the first sentences of the selection")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPO / "outputs" / "deploy"))
    args = ap.parse_args()

    src, _ = load_yad(Path(args.yad) / YAD_TEST)
    ids = list(range(len(src)))
    if args.sample:
        ids = sorted(random.Random(args.seed).sample(ids, args.sample))
    ids = ids[:args.first]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in args.systems:
        out = out_dir / f"{name}.{KIND}.greedy.jsonl"
        if out.exists():
            continue
        print(f"start {out.name}", flush=True)
        _, repo_id, revision = SYSTEMS[name]
        byte_level = "byt5" in repo_id.lower()
        max_length = 1024 if byte_level else 512
        batch_size = 8 if byte_level else 16
        tok, model, device = load_4bit(repo_id, revision)
        storage = storage_report(model)
        start = time.time()
        hyps = generate(tok, model, device, [src[i] for i in ids], num_beams=1,
                        max_length=max_length, batch_size=batch_size)
        seconds = time.time() - start
        meta = {"system": name, "repository": repo_id, "revision": revision, "kind": KIND,
                "sentences": len(ids), "sample_seed": args.seed if args.sample else None,
                "max_length": max_length, "batch_size": batch_size, "storage": storage,
                "generation_seconds": seconds, "device": torch.cuda.get_device_name(0),
                "cpu_threads": torch.get_num_threads(),
                "torch": torch.__version__, "transformers": transformers.__version__,
                "python": platform.python_version(),
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "bitsandbytes": bitsandbytes.__version__}
        tmp = out.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            for i, h in zip(ids, hyps):
                fh.write(json.dumps({"id": i, "hyp": h}, ensure_ascii=False) + "\n")
        with open(out.with_suffix(".meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=1)
        os.replace(tmp, out)
        print(f"done  {out.name}  generate {seconds:.0f}s  size {storage['size_mb']:.0f} MB  "
              f"layers {storage['linear_layers']}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
