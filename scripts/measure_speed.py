"""Measure the speed and the memory use of Yo-ByT5 and mT5-base on the GPU.

    python scripts/measure_speed.py --yad path/to/YAD --published outputs

Every system restores the same random sample of YAD test sentences, one
sentence at a time, with greedy decoding and the token limits of the main
runs. Each setting is timed in a process of its own so that its peak memory
is its own:

    gpu-1            weights in 32-bit floating point
    gpu-1-bnb4-full  weights of the blocks in 4 bits (yobyt5/deploy.py)

A setting is run once to warm up and then --repeats times. The time of a
sentence (or of a batch) is the median over the repeats. Each run writes
results/speed/<system>.<setting>.json, and the summary of all runs is
written to results/speed/summary.json and summary.md.
"""

import argparse
import json
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STUDIED = ["yo-byt5", "mt5-base"]
# name: whether the weights of the blocks are stored in 4 bits
SETTINGS = {"gpu-1": False, "gpu-1-bnb4-full": True}
MB = 1e6


def sample_ids(total, n, seed):
    return sorted(random.Random(seed).sample(range(total), n))


def measure(args):
    import resource

    import torch
    import transformers

    from yobyt5.data import SYSTEMS, YAD_TEST, load_yad, read_outputs
    from yobyt5.generation import load_model

    device, batch_size = "cuda", 1
    src, _ = load_yad(Path(args.yad) / YAD_TEST)
    ids = sample_ids(len(src), args.sentences, args.seed)
    sources = [src[i] for i in ids]

    _, repo_id, revision = SYSTEMS[args.system]
    max_length = 1024 if "byt5" in repo_id.lower() else 512
    if SETTINGS[args.setting]:
        from yobyt5.deploy import load_4bit, storage_report
        tok, model, _ = load_4bit(repo_id, revision)
        storage = storage_report(model)
    else:
        tok, model, _ = load_model(repo_id, revision, device)
        storage = None
    weights_mb = torch.cuda.memory_allocated() / MB

    def run_pass():
        seconds, steps, tokens_in, hyps = [], [], [], []
        for i in range(0, len(sources), batch_size):
            torch.cuda.synchronize()
            start = time.perf_counter()
            enc = tok(sources[i:i + batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=max_length).to(device)
            with torch.no_grad():
                gen = model.generate(**enc, num_beams=1, max_length=max_length, do_sample=False)
            texts = tok.batch_decode(gen, skip_special_tokens=True)
            torch.cuda.synchronize()
            seconds.append(time.perf_counter() - start)
            steps.append(gen.shape[1] - 1)
            tokens_in.append(int(enc.attention_mask.sum()))
            hyps.extend(texts)
        return seconds, steps, tokens_in, hyps

    run_pass()
    torch.cuda.reset_peak_memory_stats()
    passes = [run_pass() for _ in range(args.repeats)]
    seconds = [statistics.median(p[0][b] for p in passes) for b in range(len(passes[0][0]))]
    _, steps, tokens_in, hyps = passes[0]

    result = {
        "system": args.system, "repository": repo_id, "revision": revision,
        "setting": args.setting, "device": device, "batch_size": batch_size,
        "max_length": max_length, "repeats": args.repeats, "seed": args.seed,
        "sentence_ids": ids, "source_chars": [len(s) for s in sources],
        "seconds": seconds, "decoder_steps": steps, "input_tokens": tokens_in,
        "pass_seconds": [sum(p[0]) for p in passes],
        "same_output_in_every_pass": all(p[3] == hyps for p in passes),
        "weights_gpu_mb": weights_mb, "storage": storage,
        "peak_gpu_mb": torch.cuda.max_memory_allocated() / MB,
        "peak_process_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / MB,
        "hardware": torch.cuda.get_device_name(0),
        "cpu_threads": torch.get_num_threads(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(),
    }
    if args.published:
        published = read_outputs(Path(args.published) / f"{args.system}.greedy.jsonl", len(src))
        result["equal_to_published"] = sum(h == published[i] for h, i in zip(hyps, ids))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{args.system}.{args.setting}.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(f"done  {args.system}.{args.setting}  {sum(seconds):.0f}s per pass", flush=True)


def summarize(out):
    from yobyt5.data import SYSTEMS

    rows = []
    for path in sorted(out.glob("*.*.json")):
        if path.name == "summary.json":
            continue
        with open(path, encoding="utf-8") as fh:
            r = json.load(fh)
        n, total = len(r["sentence_ids"]), sum(r["seconds"])
        ordered = sorted(r["seconds"])
        row = {"system": r["system"], "setting": r["setting"], "sentences": n,
               "seconds_per_sentence": total / n,
               "sentences_per_second": n / total,
               "ms_per_source_char": total / sum(r["source_chars"]) * 1000,
               "median_seconds": statistics.median(ordered),
               "p90_seconds": ordered[int(0.9 * (n - 1))],
               "decoder_steps_per_sentence": sum(r["decoder_steps"]) / n,
               "ms_per_decoder_step": total / sum(r["decoder_steps"]) * 1000,
               "peak_gpu_mb": r["peak_gpu_mb"], "weights_gpu_mb": r["weights_gpu_mb"],
               "peak_process_mb": r["peak_process_mb"],
               "size_mb": (r.get("storage") or {}).get("size_mb"),
               "equal_to_published": r.get("equal_to_published"),
               "same_output_in_every_pass": r["same_output_in_every_pass"]}
        rows.append(row)
    with open(out / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)

    def cell(value, form):
        return "" if value is None else format(value, form)

    lines = ["# Speed and memory", "",
             "| System | Setting | Sentences | Seconds per sentence | Median | 90th percentile | "
             "Sentences per second | Decoder steps per sentence | ms per decoder step | "
             "Peak GPU MB | Peak process MB |", "|---" * 11 + "|"]
    order = {s: i for i, s in enumerate(STUDIED)}
    for row in sorted(rows, key=lambda r: (list(SETTINGS).index(r["setting"]), order[r["system"]])):
        lines.append(" | ".join([
            f"| {SYSTEMS[row['system']][0]}", row["setting"], str(row["sentences"]),
            cell(row["seconds_per_sentence"], ".3f"), cell(row["median_seconds"], ".3f"),
            cell(row["p90_seconds"], ".3f"), cell(row["sentences_per_second"], ".2f"),
            cell(row["decoder_steps_per_sentence"], ".1f"), cell(row["ms_per_decoder_step"], ".2f"),
            cell(row["peak_gpu_mb"], ".0f"), cell(row["peak_process_mb"], ".0f")]) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(rows)} runs, wrote {out / 'summary.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yad", help="clone of github.com/ajesujoba/YAD")
    ap.add_argument("--systems", nargs="+", default=STUDIED)
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    ap.add_argument("--sentences", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--published", help="folder with the published greedy outputs, to compare")
    ap.add_argument("--out", default=str(REPO / "results" / "speed"))
    ap.add_argument("--summarize", action="store_true", help="only rebuild the summary")
    ap.add_argument("--system", help=argparse.SUPPRESS)
    ap.add_argument("--setting", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.system:
        measure(args)
        return
    failed = []
    if not args.summarize:
        for setting in args.settings:
            for system in args.systems:
                cmd = [sys.executable, __file__, "--yad", args.yad, "--out", args.out,
                       "--system", system, "--setting", setting,
                       "--sentences", str(args.sentences),
                       "--repeats", str(args.repeats), "--seed", str(args.seed)]
                if args.published:
                    cmd += ["--published", args.published]
                print(f"start {system}.{setting}", flush=True)
                if subprocess.run(cmd).returncode:
                    failed.append(f"{system}.{setting}")
                    print(f"failed {system}.{setting}", flush=True)
    summarize(Path(args.out))
    if failed:
        sys.exit("failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
