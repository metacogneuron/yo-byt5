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
| Scores after repair by alignment | `python scripts/repair_by_alignment.py --yad YAD` | `results/repair.json` |
| Overlap of the training data with YAD dev and test | `python scripts/check_contamination.py --train train_diac_restore.csv --yad YAD` | printed |

BTCR (Base-Text Corruption Rate) is the share of sentences whose output, with all diacritics removed, differs from the input. AWR (Altered Word Rate) is the number of text-altering words (lexical substitutions, deletions and insertions) per 100 reference words.

Repair by alignment copies each input word into the output unless the aligned output word has the same letters, so the repaired text always keeps the base text of the input.

`scripts/repair_yad.py` writes a copy of a YAD reference file with the underdot encoding corrected, for inspection or reuse.

## Quantization

Yo-ByT5 and mT5-base are quantized with round-to-nearest (RTN) at 8, 6, 4, 3 and 2 bits and with GPTQ at 4, 3 and 2 bits. The 3-bit and 2-bit GPTQ runs repeat over three calibration samples (`gptqN`, `gptqN-s1`, `gptqN-s2`). The vocabulary tables stay at full precision. Setting names are described in `yobyt5/quantize.py`.

| Paper | Command | Written to |
|---|---|---|
| Quantized runs | `python scripts/quantize_eval.py --yad YAD --systems yo-byt5 mt5-base --settings fp32 rtn8 rtn6 rtn4 rtn3 rtn2 gptq4 gptq3 gptq3-s1 gptq3-s2 gptq2 gptq2-s1 gptq2-s2` | `outputs/quant/` |
| Per-sentence counts | `python scripts/sentence_counts.py --yad YAD outputs/quant/*.greedy.jsonl` | `outputs/quant/*.counts.json` |
| Quantization table, changes from fp32 with intervals | `python scripts/analyze_quant.py` | `results/quant/` |
| Quantization and length figures | `python scripts/make_quant_figures.py` | `figures/quantization-curves.pdf`, `figures/fidelity-by-length.pdf` |

The quantization runs need a GPU and `pip install -e ".[generate]"`. The tests run with `PYTHONPATH=. python tests/test_quantize.py`.

## 4-bit storage

Yo-ByT5 and mT5-base are also loaded with bitsandbytes NF4, with every linear layer of the encoder and decoder blocks stored in 4 bits (`yobyt5/deploy.py`). These runs need a GPU and `pip install bitsandbytes`.

| Paper | Command | Written to |
|---|---|---|
| 4-bit outputs | `python scripts/deploy_eval.py --yad YAD` | `outputs/deploy/` |
| Size and fidelity against full precision | `python scripts/analyze_deploy.py --yad YAD` | `results/deploy/` |
| Speed and GPU memory | `python scripts/measure_speed.py --yad YAD --published outputs` | `results/speed/` |

The tests run with `PYTHONPATH=. python tests/test_deploy.py`.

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
