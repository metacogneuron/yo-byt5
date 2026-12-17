"""Scores and changes from fp32 of the quantized runs.

    python scripts/analyze_quant.py

Reads the per-sentence counts written by scripts/sentence_counts.py for every
<system>.<setting>.greedy.jsonl in outputs/quant and writes to results/quant:

    scores.json     every metric of every run, and the model size
    drops.json      change from fp32 of each run, with a 95% interval
    lengths.json    fidelity by input length band
    tables.md       the same numbers as tables

Intervals come from a paired bootstrap: the test sentences are resampled with
replacement 10,000 times, and every run is recomputed on the same resamples.
All rates are in percent.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sentence_counts import ALTERING, RATES, as_columns, rate, series, typology

from yobyt5.data import OUTPUTS, RESULTS, SYSTEMS

RESAMPLES = 10_000
SEED = 0
BOOTSTRAPPED = ["DER", "CER", "WER", "WDER", "AWR", "BTCR"]
LENGTH_BANDS = ["< 60", "60–119", "120–179", "180–239", "≥ 240"]


def load_counts(path):
    with open(path, encoding="utf-8") as fh:
        table = json.load(fh)
    return as_columns(table["columns"], table["rows"])


def resample_weights(n, rng):
    """How often each sentence occurs in each resample, in batches of 500."""
    for start in range(0, RESAMPLES, 500):
        size = min(500, RESAMPLES - start)
        yield rng.multinomial(n, np.full(n, 1 / n), size=size).astype(np.float64)


def bootstrap_rates(runs, metric):
    """Rate of `metric` for each run on each resample: array (runs, RESAMPLES)."""
    nums = np.stack([series(r, metric)[0] for r in runs], 1).astype(np.float64)
    dens = np.stack([series(r, metric)[1] for r in runs], 1).astype(np.float64)
    rng = np.random.default_rng(SEED)
    out = []
    for w in resample_weights(len(nums), rng):
        d = w @ dens
        out.append(np.divide(w @ nums, d, out=np.zeros_like(d), where=d > 0) * 100)
    return np.concatenate(out).T


def interval(samples):
    low, high = np.percentile(samples, [2.5, 97.5])
    return [float(low), float(high)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(OUTPUTS / "quant"))
    args = ap.parse_args()
    folder = Path(args.dir)

    runs = {}
    for path in sorted(folder.glob("*.greedy.counts.json")):
        system, setting = path.name.removesuffix(".greedy.counts.json").split(".", 1)
        runs[system, setting] = load_counts(path)
    systems = [s for s in SYSTEMS if any(k[0] == s for k in runs)]
    settings = sorted({k[1] for k in runs})

    scores = {}
    for (system, setting), cols in runs.items():
        row = {m: rate(*series(cols, m)) for m in RATES}
        row["typology"] = typology(cols)
        row["output_chars_per_source_char"] = float(cols["output_chars"].sum() / cols["source_chars"].sum())
        meta = folder / f"{system}.{setting}.greedy.meta.json"
        if meta.exists():
            with open(meta, encoding="utf-8") as fh:
                m = json.load(fh)
            row["size_mb"] = m["quantization"]["size_mb"]
            row["generation_seconds"] = m["generation_seconds"]
        scores[f"{system}.{setting}"] = row

    drops = {}
    for metric in BOOTSTRAPPED:
        keys = list(runs)
        samples = dict(zip(keys, bootstrap_rates([runs[k] for k in keys], metric)))
        for system, setting in keys:
            if setting == "fp32" or (system, "fp32") not in runs:
                continue
            change = samples[system, setting] - samples[system, "fp32"]
            point = scores[f"{system}.{setting}"][metric] - scores[f"{system}.fp32"][metric]
            drops.setdefault(f"{system}.{setting}", {})[metric] = {
                "fp32": scores[f"{system}.fp32"][metric],
                "quantized": scores[f"{system}.{setting}"][metric],
                "change": point, "ci95": interval(change),
                "share_of_resamples_worse": float((change > 0).mean()),
            }

    lengths = {}
    for (system, setting), cols in runs.items():
        band = np.minimum(cols["source_chars"] // 60, 4)
        lengths[f"{system}.{setting}"] = [{
            "band": LENGTH_BANDS[b], "sentences": int((band == b).sum()),
            "BTCR": rate(cols["base_changed"][band == b], cols["sentences"][band == b]),
            "AWR": rate(sum(cols[c][band == b] for c in ALTERING), cols["wer_total"][band == b]),
            "DER": rate(cols["der_wrong"][band == b], cols["der_total"][band == b]),
        } for b in range(5)]

    out = RESULTS / "quant"
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("scores", scores), ("drops", drops), ("lengths", lengths)):
        with open(out / f"{name}.json", "w", encoding="utf-8") as fh:
            json.dump({"resamples": RESAMPLES, "seed": SEED, "runs": data} if name == "drops"
                      else data, fh, indent=1, ensure_ascii=False)

    shown = ["DER", "CER", "WER", "WDER", "AWR", "BTCR"]
    lines = ["# Quantized runs on the YAD test set (greedy decoding)", "",
             "All rates in percent. AWR is text-altering words per 100 reference words. "
             "BTCR is the share of sentences whose output differs from the input "
             "after all marks are removed.", ""]
    for system in systems:
        lines += [f"## {SYSTEMS[system][0]}", "", "| Setting | Size MB | " + " | ".join(shown) + " |",
                  "|---" * (len(shown) + 2) + "|"]
        for setting in settings:
            s = scores.get(f"{system}.{setting}")
            if s:
                lines.append(f"| {setting} | {s.get('size_mb', float('nan')):.0f} | "
                             + " | ".join(f"{s[m]:.2f}" for m in shown) + " |")
        lines.append("")
    lines += ["## Change from fp32, with 95% interval", ""]
    for metric in BOOTSTRAPPED:
        lines += [f"### {metric}", "", "| Setting | " + " | ".join(SYSTEMS[s][0] for s in systems) + " |",
                  "|---" * (len(systems) + 1) + "|"]
        for setting in settings:
            cells = []
            for system in systems:
                d = drops.get(f"{system}.{setting}", {}).get(metric)
                cells.append(f"{d['change']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]" if d else "")
            if any(cells):
                lines.append(f"| {setting} | " + " | ".join(cells) + " |")
        lines.append("")
    (out / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(runs)} runs, wrote {out}")


if __name__ == "__main__":
    main()
