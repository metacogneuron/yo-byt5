# Yo-ByT5

Code and system outputs for "Yo-ByT5: High-Fidelity Yorùbá Diacritic Restoration and Its Robustness to Quantization".

Model: https://huggingface.co/lazymonster/yobyt5-restoration

## Setup

```bash
pip install -e .
git clone https://github.com/ajesujoba/YAD.git
```

All scores use the YAD test set (3,330 sentences) with greedy decoding. The scoring code converts references and outputs to Unicode NFD and corrects the underdot encoding on both sides on the fly.

## Results

| Paper | Command | Written to |
|---|---|---|
| Main table: CER, WER, DER, WDER, BTCR, AWR | `python scripts/score.py --yad YAD` | `results/scores.json` |
| Intervals of the Yo-ByT5 and mT5-base differences | `python scripts/bootstrap.py --yad YAD` | `results/bootstrap.json` |
| Error typology figure | `python scripts/make_figures.py` (after `score.py`) | `figures/error-typology.pdf` |
| Weights in vocabulary tables and blocks | `python scripts/count_weights.py` | `results/weights.json` |
| Overlap of the training data with YAD dev and test | `python scripts/check_contamination.py --train train_diac_restore.csv --yad YAD` | printed |

BTCR (Base-Text Corruption Rate) is the share of sentences whose output, with all diacritics removed, differs from the input. AWR (Altered Word Rate) is the number of text-altering words (lexical substitutions, deletions and insertions) per 100 reference words.

`scripts/repair_yad.py` writes a copy of a YAD reference file with the underdot encoding corrected, for inspection or reuse.

## Generating outputs

```bash
pip install -e ".[generate]"
python scripts/generate.py --yad YAD
```

## Training

```bash
pip install -e ".[train]"
python training/train.py --phase 1 --data-dir data --output phase1
python training/train.py --phase 2 --data-dir data --init phase1 --output phase2
```

The released model is `phase2/checkpoint-2896`. The training data is not included.

## Outputs

Each line of `outputs/<system>.greedy.jsonl` is `{"id": ..., "hyp": ...}`. `id` is the line number in YAD's `data/json/test/no_diac/yad_test.json`, starting at 0.

## License

Apache 2.0
