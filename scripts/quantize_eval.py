"""Run systems with quantized weights over YAD and save their outputs.

    python scripts/quantize_eval.py --yad path/to/YAD --settings fp32 rtn8 rtn4 gptq4

Decoding is greedy. Byte-level models use a 1,024-token limit, subword
models 512. Setting names are described in yobyt5/quantize.py.

Each run writes <system>.<setting>.greedy.jsonl and a .meta.json file with
the quantization report, the calibration sentences, the run time and the
software versions. A run whose output exists in --out or in a --prior folder
is skipped. Several copies of this script can share one --out folder: each
run is claimed with a lock file.
"""

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import torch
import transformers

from yobyt5 import metrics, quantize
from yobyt5.data import (SYSTEMS, YAD_TEST, calibration_pairs, load_dev, load_yad,
                         read_outputs, write_outputs)
from yobyt5.generation import generate, load_model

REPO = Path(__file__).resolve().parents[1]
CODE = ("yobyt5/quantize.py", "yobyt5/generation.py", "yobyt5/data.py",
        "yobyt5/metrics.py", "scripts/quantize_eval.py")


def code_hashes():
    return {f: hashlib.sha256((REPO / f).read_bytes()).hexdigest() for f in CODE}


def calibration_batches(tok, device, sources, targets, max_length):
    batches = []
    for s, t in zip(sources, targets):
        enc = tok(s, return_tensors="pt", truncation=True, max_length=max_length)
        labels = tok(text_target=t, return_tensors="pt", truncation=True,
                     max_length=max_length).input_ids
        batches.append({"input_ids": enc.input_ids.to(device),
                        "attention_mask": enc.attention_mask.to(device),
                        "labels": labels.to(device)})
    return batches


def run(name, setting, src, ref, args, out):
    _, repo_id, revision = SYSTEMS[name]
    byte_level = "byt5" in repo_id.lower()
    max_length = 1024 if byte_level else 512
    tok, model, device = load_model(repo_id, revision)

    meta = {"system": name, "repository": repo_id, "revision": revision,
            "split": args.split, "sentences": len(src), "max_length": max_length,
            "batch_size": 8 if byte_level else 16}
    batches = None
    if setting.method == "gptq":
        ids, cal_src, cal_ref = calibration_pairs(args.yad, args.calibration, setting.seed)
        batches = calibration_batches(tok, device, cal_src, cal_ref, max_length)
        meta["calibration"] = {"file": "menyo_train.json", "seed": setting.seed, "lines": ids,
                               "tokens": sum(b["input_ids"].numel() for b in batches)}

    start = time.time()
    meta["quantization"] = quantize.apply(model, setting, batches)
    meta["quantization_seconds"] = time.time() - start

    start = time.time()
    hyps = generate(tok, model, device, src, num_beams=1, max_length=max_length,
                    batch_size=meta["batch_size"])
    meta["generation_seconds"] = time.time() - start

    if args.published:
        published = read_outputs(Path(args.published) / f"{name}.greedy.jsonl", args.published_size)
        meta["equal_to_published"] = sum(h == p for h, p in zip(hyps, published))
    if args.score:
        meta["scores"] = metrics.evaluate(ref, hyps)

    meta.update(device=torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
                torch=torch.__version__, transformers=transformers.__version__,
                python=platform.python_version(), code_sha256=code_hashes(),
                finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    tmp = out.with_suffix(".tmp")
    write_outputs(tmp, hyps)
    with open(out.with_suffix(".meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    os.replace(tmp, out)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yad", required=True, help="clone of github.com/ajesujoba/YAD")
    ap.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=list(SYSTEMS))
    ap.add_argument("--settings", nargs="+", required=True)
    ap.add_argument("--split", choices=("test", "dev"), default="test")
    ap.add_argument("--limit", type=int, help="use only the first sentences of the split")
    ap.add_argument("--out", default=str(REPO / "outputs" / "quant"))
    ap.add_argument("--prior", nargs="*", default=[], help="folders with outputs of earlier runs")
    ap.add_argument("--published", help="folder with the published greedy outputs, to compare")
    ap.add_argument("--calibration", type=int, default=128, help="GPTQ calibration sentences")
    ap.add_argument("--score", action="store_true", help="score each run and store it in the meta file")
    ap.add_argument("--budget-hours", type=float, help="start no run after this many hours")
    args = ap.parse_args()

    settings = [quantize.parse_setting(s) for s in args.settings]
    if args.split == "test":
        src, ref = load_yad(Path(args.yad) / YAD_TEST)
        args.published_size = len(src)
        src, ref = src[:args.limit], ref[:args.limit]
    else:
        src, ref = load_dev(args.yad, args.limit)
        args.published = None
    tag = "" if args.split == "test" and not args.limit else f".{args.split}{len(src)}"

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    began = time.time()
    for setting in settings:
        for name in args.systems:
            out = out_dir / f"{name}.{setting.name}{tag}.greedy.jsonl"
            if any((Path(d) / out.name).exists() for d in [out_dir, *args.prior]):
                continue
            if args.budget_hours and time.time() - began > args.budget_hours * 3600:
                print(f"time budget reached, not starting {out.name}", flush=True)
                continue
            try:
                os.close(os.open(out.with_suffix(".lock"), os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
            print(f"start {out.name}", flush=True)
            meta = run(name, setting, src, ref, args, out)
            line = (f"done  {out.name}  quantize {meta['quantization_seconds']:.0f}s  "
                    f"generate {meta['generation_seconds']:.0f}s  "
                    f"size {meta['quantization']['size_mb']:.0f} MB")
            if "equal_to_published" in meta:
                line += f"  equal to published {meta['equal_to_published']}/{len(src)}"
            if "scores" in meta:
                s = meta["scores"]
                line += (f"  DER {s['DER'] * 100:.2f}  CER {s['CER'] * 100:.2f}  "
                         f"text-altering {s['text_altering_rate'] * 100:.2f}")
            print(line, flush=True)


if __name__ == "__main__":
    main()
