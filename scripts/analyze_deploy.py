"""Scores of the runs with weights stored in 4 bits, against the unmodified systems.

    python scripts/analyze_deploy.py --yad path/to/YAD

Reads every <system>.<kind>.greedy.jsonl in outputs/deploy. Each run is
compared with the published greedy outputs of the same system on the same
sentences. Writes results/deploy/scores.json and tables.md. Intervals come
from the paired bootstrap of scripts/analyze_quant.py. All rates are in
percent.
"""

import argparse
import json
from pathlib import Path

from analyze_quant import BOOTSTRAPPED, bootstrap_rates, interval
from sentence_counts import COLUMNS, RATES, as_columns, count_rows, rate, series

from yobyt5.data import OUTPUTS, RESULTS, SYSTEMS, YAD_TEST, load_yad, output_path, read_outputs

SHOWN = ["DER", "CER", "AWR", "BTCR"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yad", required=True, help="clone of github.com/ajesujoba/YAD")
    ap.add_argument("--dir", default=str(OUTPUTS / "deploy"))
    ap.add_argument("--out", default=str(RESULTS / "deploy"))
    args = ap.parse_args()

    src, ref = load_yad(Path(args.yad) / YAD_TEST)
    scores = {}
    for path in sorted(Path(args.dir).glob("*.greedy.jsonl")):
        system, kind = path.name.removesuffix(".greedy.jsonl").split(".", 1)
        with open(path, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        ids = [r["id"] for r in rows]
        published = read_outputs(output_path(system, "greedy"), len(src))
        sub_src, sub_ref = [src[i] for i in ids], [ref[i] for i in ids]
        low = as_columns(COLUMNS, count_rows(sub_src, sub_ref, [r["hyp"] for r in rows]))
        full = as_columns(COLUMNS, count_rows(sub_src, sub_ref, [published[i] for i in ids]))
        with open(path.with_suffix(".meta.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
        entry = {"sentences": len(ids), "size_mb": meta["storage"]["size_mb"],
                 "size_measure": meta["storage"]["size_measure"],
                 "linear_layers": meta["storage"]["linear_layers"],
                 "generation_seconds": meta["generation_seconds"],
                 "same_output_as_fp32": sum(r["hyp"] == published[r["id"]] for r in rows),
                 "metrics": {}}
        for metric in RATES:
            entry["metrics"][metric] = {"fp32": rate(*series(full, metric)),
                                        "4bit": rate(*series(low, metric))}
        for metric in BOOTSTRAPPED:
            samples = bootstrap_rates([full, low], metric)
            m = entry["metrics"][metric]
            m.update(change=m["4bit"] - m["fp32"], ci95=interval(samples[1] - samples[0]))
        scores[f"{system}.{kind}"] = entry
        print(f"scored {path.name}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scores.json", "w", encoding="utf-8") as fh:
        json.dump(scores, fh, indent=1, ensure_ascii=False)

    lines = ["# Runs with weights stored in 4 bits (greedy decoding)", "",
             "Each run is compared with the unmodified system on the same sentences. "
             "Changes carry a 95% interval.", "",
             "| System | Kind | Sentences | Size MB | " + " | ".join(
                 f"{m} fp32 | {m} | change" for m in SHOWN) + " |",
             "|---" * (4 + 3 * len(SHOWN)) + "|"]
    for key, e in scores.items():
        system, kind = key.split(".", 1)
        cells = []
        for metric in SHOWN:
            m = e["metrics"][metric]
            cells += [f"{m['fp32']:.2f}", f"{m['4bit']:.2f}",
                      f"{m['change']:+.2f} [{m['ci95'][0]:+.2f}, {m['ci95'][1]:+.2f}]"]
        lines.append(f"| {SYSTEMS[system][0]} | {kind} | {e['sentences']} | {e['size_mb']:.0f} | "
                     + " | ".join(cells) + " |")
    (out / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(scores)} runs, wrote {out}")


if __name__ == "__main__":
    main()
