"""Repair each greedy output onto its input and score it again.

    python scripts/repair_by_alignment.py --yad path/to/YAD

The repair aligns output words with input words on their unmarked forms
(the Needleman-Wunsch alignment of `metrics.align_words`). An output word
whose unmarked form equals its input word is kept with its marks. Every other
input word is copied without marks, inserted output words are dropped, and
the input's spacing is kept. The repaired text therefore has the input's base
text by construction.

Writes results/repair.json with the raw and repaired scores of every system,
and prints them as a table. Rates are in percent.
"""

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from yobyt5 import metrics
from yobyt5.data import RESULTS, SYSTEMS, YAD_TEST, load_yad, output_path, read_outputs

COLUMNS = ["DER", "WDER", "CER", "WER", "BTCR"]


def repair(source, output):
    parts = re.split(r"(\s+)", source)
    slots = [i for i in range(0, len(parts), 2) if parts[i]]
    words = [parts[i] for i in slots]
    out = output.split()
    pairs = metrics.align_words([metrics.base_of(w) for w in words],
                                [metrics.base_of(w) for w in out])
    for si, oi in pairs:
        if si is not None and oi is not None and metrics.base_of(out[oi]) == metrics.base_of(words[si]):
            parts[slots[si]] = out[oi]
    return "".join(parts)


def btcr(sources, hyps):
    changed = sum(metrics.base_of(metrics.prepare(h)) != metrics.base_of(s) for s, h in zip(sources, hyps))
    return changed / len(sources) * 100


def scores(ref, sources, hyps):
    s = metrics.evaluate(ref, hyps)
    row = {k: s[k] * 100 for k in ("DER", "WDER", "CER", "WER")}
    row["BTCR"] = btcr(sources, hyps)
    return row


def score_system(job):
    name, sources, ref = job
    hyps = read_outputs(output_path(name, "greedy"), len(ref))
    repaired = [repair(s, h) for s, h in zip(sources, hyps)]
    return name, {"raw": scores(ref, sources, hyps), "repaired": scores(ref, sources, repaired)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yad", required=True, help="clone of github.com/ajesujoba/YAD")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    sources, ref = load_yad(Path(args.yad) / YAD_TEST)
    with ProcessPoolExecutor(args.workers) as pool:
        results = dict(pool.map(score_system, [(n, sources, ref) for n in SYSTEMS]))

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "repair.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print("| System | Output | " + " | ".join(COLUMNS) + " |")
    print("|---" * (len(COLUMNS) + 2) + "|")
    for name in SYSTEMS:
        for kind in ("raw", "repaired"):
            cells = [f"{results[name][kind][c]:.2f}" for c in COLUMNS]
            print(f"| {SYSTEMS[name][0]} | {kind} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
