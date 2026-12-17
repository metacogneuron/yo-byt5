"""Write per-sentence error counts for saved outputs.

    python scripts/sentence_counts.py --yad path/to/YAD outputs/quant/*.greedy.jsonl

For each output file this writes <name>.counts.json beside it: one row per
test sentence with the error and total counts behind every metric of
`metrics.evaluate`, and whether the output keeps the base text of the input.
Corpus scores and bootstrap intervals are computed from these rows, with the
rate definitions in RATES. Files that already have counts are skipped.

With --watch the script keeps scanning a folder until a file named DONE
appears in it, so it can score outputs while other processes produce them.
"""

import argparse
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from yobyt5 import metrics
from yobyt5.data import YAD_TEST, load_yad, read_outputs

CLASSES = ("correct", "tone_only", "underdot_only", "mixed", "other", *metrics.TEXT_ALTERING)
COLUMNS = ("der_wrong", "der_total", "tone_wrong", "tone_total", "underdot_wrong", "underdot_total",
           "cer_edits", "cer_total", "wer_edits", "wer_total", "wder_wrong", "wder_total",
           *CLASSES, "base_kept", "source_chars", "output_chars")
# Outputs over part of a split, such as yo-byt5.fp32.dev300.greedy.jsonl.
PARTIAL = re.compile(r"\.(dev|test)\d+\.")
ALTERING = list(metrics.TEXT_ALTERING)
WRONG = ["tone_only", "underdot_only", "mixed", "other", *ALTERING]
# metric: (columns summed for the numerator, columns summed for the denominator).
# BTCR is the share of sentences whose output, with all marks removed, differs
# from the input. AWR is text-altering words per 100 reference words.
RATES = {
    "DER": (["der_wrong"], ["der_total"]),
    "DER_tone": (["tone_wrong"], ["tone_total"]),
    "DER_underdot": (["underdot_wrong"], ["underdot_total"]),
    "CER": (["cer_edits"], ["cer_total"]),
    "WER": (["wer_edits"], ["wer_total"]),
    "WDER": (["wder_wrong"], ["wder_total"]),
    "BTCR": (["base_changed"], ["sentences"]),
    "AWR": (ALTERING, ["wer_total"]),
}


def counts_path(path):
    return Path(str(path).removesuffix(".jsonl") + ".counts.json")


def count_rows(src, ref, hyps):
    """One row of COLUMNS per sentence."""
    R = [metrics.prepare(x) for x in ref]
    H = [metrics.prepare(x) for x in hyps]
    aligned = metrics.align_all(R, H)
    pairs = [metrics.der_counts(R, H, kind, aligned=aligned) for kind in ("all", "tone", "underdot")]
    pairs += [metrics.cer_counts(R, H), metrics.wer_counts(R, H),
              metrics.wder_counts(R, H, aligned=aligned)]
    rows = []
    for i, sentence in enumerate(aligned):
        row = [n for p in pairs for n in p[i]]
        tally = metrics.taxonomy(R[i:i + 1], H[i:i + 1], aligned=[sentence])
        row += [tally.get(c, 0) for c in CLASSES]
        row += [int(metrics.base_of(H[i]) == metrics.base_of(src[i])), len(src[i]), len(H[i])]
        rows.append(row)
    return rows


def as_columns(columns, rows):
    """Per-sentence counts as one array per column, with the derived columns of RATES."""
    rows = np.array(rows, dtype=np.int64)
    cols = {c: rows[:, i] for i, c in enumerate(columns)}
    cols["base_changed"] = 1 - cols["base_kept"]
    cols["sentences"] = np.ones(len(rows), dtype=np.int64)
    return cols


def series(cols, metric):
    """Per-sentence numerator and denominator of `metric`."""
    num, den = RATES[metric]
    return sum(cols[c] for c in num), sum(cols[c] for c in den)


def rate(num, den):
    return float(num.sum() / den.sum() * 100) if den.sum() else 0.0


def typology(cols):
    """Each class of wrong word as a percentage of all wrong words."""
    wrong = sum(int(cols[c].sum()) for c in WRONG)
    return {c: float(cols[c].sum() / wrong * 100) if wrong else 0.0 for c in WRONG}


def count_file(job):
    src, ref, path = job
    rows = count_rows(src, ref, read_outputs(path, len(ref)))
    target = counts_path(path)
    tmp = target.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"columns": COLUMNS, "rows": rows}, fh)
    os.replace(tmp, target)
    return target.name


def pending(paths):
    return [p for p in paths if not counts_path(p).exists()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yad", required=True, help="clone of github.com/ajesujoba/YAD")
    ap.add_argument("--watch", help="folder to scan until it holds a file named DONE")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("files", nargs="*")
    args = ap.parse_args()

    src, ref = load_yad(Path(args.yad) / YAD_TEST)
    with ProcessPoolExecutor(args.workers) as pool:
        while True:
            last = not args.watch or (Path(args.watch) / "DONE").exists()
            paths = [Path(f) for f in args.files]
            if args.watch:
                paths += [p for p in sorted(Path(args.watch).glob("*.greedy.jsonl"))
                          if not PARTIAL.search(p.name)]
            for name in pool.map(count_file, [(src, ref, p) for p in pending(paths)]):
                print(f"counted {name}", flush=True)
            if last:
                break
            time.sleep(20)


if __name__ == "__main__":
    main()
