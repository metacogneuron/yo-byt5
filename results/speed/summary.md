# Speed and memory

| System | Setting | Sentences | Seconds per sentence | Median | 90th percentile | Sentences per second | Decoder steps per sentence | ms per decoder step | Peak GPU MB | Peak process MB |
|---|---|---|---|---|---|---|---|---|---|---|
| Yo-ByT5 | gpu-1 | 200 | 1.294 | 1.202 | 2.426 | 0.77 | 165.5 | 7.81 | 1242 | 2839 |
| mT5-base | gpu-1 | 200 | 1.520 | 1.430 | 2.692 | 0.66 | 70.7 | 21.51 | 2367 | 4151 |
| Yo-ByT5 | gpu-1-bnb4-full | 200 | 2.405 | 2.252 | 4.476 | 0.42 | 165.7 | 14.51 | 215 | 2949 |
| mT5-base | gpu-1-bnb4-full | 200 | 2.969 | 2.793 | 5.208 | 0.34 | 70.7 | 42.00 | 903 | 4267 |
