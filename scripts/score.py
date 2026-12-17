"""Score the greedy outputs of the six systems against the corrected YAD test set.

    python scripts/score.py --yad path/to/YAD

Writes results/scores.json and prints the main table of the paper. The rates
are defined in scripts/sentence_counts.py and are in percent. `BTCR_letters`
is the share of sentences whose output differs from the input in its letters
or digits once marks are removed and case is ignored. The rest of BTCR
changes only punctuation, spacing or case. `typology` gives each class of
wrong word as a percentage of all wrong words.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sentence_counts import COLUMNS, RATES, as_columns, count_rows, rate, series, typology

from yobyt5 import metrics
from yobyt5.data import RESULTS, SYSTEMS, YAD_TEST, load_yad, output_path, read_outputs

SHOWN = ["CER", "WER", "DER", "WDER", "BTCR", "AWR"]


def letters(s):
    return [c.lower() for c in metrics.base_of(s) if c.isalnum()]


def score_system(job):
    name, src, ref = job
    hyps = read_outputs(output_path(name, "greedy"), len(ref))
    cols = as_columns(COLUMNS, count_rows(src, ref, hyps))
    row = {m: rate(*series(cols, m)) for m in RATES}
    changed = sum(letters(metrics.prepare(h)) != letters(s) for s, h in zip(src, hyps))
    row["BTCR_letters"] = changed / len(src) * 100
    row["typology"] = typology(cols)
    return name, row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yad", required=True, help="clone of github.com/ajesujoba/YAD")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    metrics.selftest()
    src, ref = load_yad(Path(args.yad) / YAD_TEST)
    with ProcessPoolExecutor(args.workers) as pool:
        scores = dict(pool.map(score_system, [(n, src, ref) for n in SYSTEMS]))

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "scores.json", "w", encoding="utf-8") as fh:
        json.dump(scores, fh, indent=2)

    print("| System | " + " | ".join(SHOWN) + " | BTCR letters |")
    print("|---" * (len(SHOWN) + 2) + "|")
    for name in SYSTEMS:
        s = scores[name]
        cells = [f"{s[c]:.2f}" for c in SHOWN + ["BTCR_letters"]]
        print(f"| {SYSTEMS[name][0]} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
