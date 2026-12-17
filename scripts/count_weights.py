"""Count the weights of each system in its vocabulary tables and its transformer blocks.

    python scripts/count_weights.py

Reads the config.json of each system from Hugging Face at the commit
evaluated in the paper and counts the weights of the T5 architecture it
describes. The vocabulary tables are the input embedding and, when it is
not shared with it, the output layer. The blocks are the weight matrices of
the attention and feed-forward layers, which are the weights that
quantization changes. The total also counts the layer norms and the relative
position biases. Writes results/weights.json. Counts are in millions.
"""

import json
import urllib.request

from yobyt5.data import RESULTS, SYSTEMS

URL = "https://huggingface.co/{}/resolve/{}/config.json"


def fetch_config(repo_id, revision):
    with urllib.request.urlopen(URL.format(repo_id, revision), timeout=60) as response:
        return json.load(response)


def count(config):
    d, ff, heads = config["d_model"], config["d_ff"], config["num_heads"]
    inner = heads * config["d_kv"]
    encoder_layers = config["num_layers"]
    decoder_layers = config.get("num_decoder_layers") or encoder_layers
    gated = config.get("feed_forward_proj", "relu").startswith("gated")
    attention = 4 * d * inner
    feed_forward = (3 if gated else 2) * d * ff
    position_bias = config["relative_attention_num_buckets"] * heads
    blocks = (encoder_layers * (attention + feed_forward)
              + decoder_layers * (2 * attention + feed_forward))
    norms = (2 * encoder_layers + 3 * decoder_layers + 2) * d
    tables = config["vocab_size"] * d * (1 if config.get("tie_word_embeddings", True) else 2)
    return {"total": (tables + blocks + norms + 2 * position_bias) / 1e6, "tables": tables / 1e6,
            "blocks": blocks / 1e6,
            "encoder_layers": encoder_layers, "decoder_layers": decoder_layers}


def main():
    weights = {name: count(fetch_config(repo_id, revision))
               for name, (_, repo_id, revision) in SYSTEMS.items()}
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "weights.json", "w", encoding="utf-8") as fh:
        json.dump(weights, fh, indent=2)

    print("| System | Total | Tables | Blocks | Layers |")
    print("|---|---|---|---|---|")
    for name, w in weights.items():
        print(f"| {SYSTEMS[name][0]} | {w['total']:.1f} | {w['tables']:.1f} | {w['blocks']:.1f} | "
              f"{w['encoder_layers']} + {w['decoder_layers']} |")


if __name__ == "__main__":
    main()
