# Runs with weights stored in 4 bits (greedy decoding)

Each run is compared with the unmodified system on the same sentences. Changes carry a 95% interval.

| System | Kind | Sentences | Size MB | DER fp32 | DER | change | CER fp32 | CER | change | AWR fp32 | AWR | change | BTCR fp32 | BTCR | change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mT5-base | bnb4-full | 3330 | 868 | 10.50 | 10.49 | -0.01 [-0.09, +0.06] | 4.50 | 4.53 | +0.03 [-0.03, +0.10] | 3.87 | 3.86 | -0.01 [-0.09, +0.06] | 41.29 | 40.87 | -0.42 [-0.84, -0.03] |
| Yo-ByT5 | bnb4-full | 3330 | 152 | 10.00 | 10.04 | +0.04 [-0.02, +0.11] | 3.55 | 3.49 | -0.06 [-0.21, +0.02] | 0.13 | 0.05 | -0.07 [-0.21, +0.00] | 0.81 | 0.84 | +0.03 [-0.09, +0.15] |
