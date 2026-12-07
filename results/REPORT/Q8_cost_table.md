# Q8 - ToT results and cost accounting

Cost per instance. 'calls' = generation requests (one sample = one call). Input tokens count the FULL prompt of every call (no discount for vLLM prefix caching). Elapsed = wall-clock of the whole run (for CoT-SC@k derived from the k=20 run: k x per-sample share).


## olmo2-1b - game24

| method | accuracy % | calls/inst | input tok/inst | output tok/inst | total tok/inst | elapsed (s) |
|---|---|---|---|---|---|---|
| IO (1 sample) | 3.2 | 1.0 | 239 | 55 | 294 | 1 |
| CoT (1 sample) | 0.1 | 1.0 | 537 | 90 | 627 | 2 |
| CoT-SC k=5 | 0.3 | 5.0 | 2685 | 449 | 3134 | 12 |
| CoT-SC k=10 | 0.0 | 10.0 | 5370 | 898 | 6268 | 24 |
| CoT-SC k=20 | 0.0 | 20.0 | 10740 | 1796 | 12536 | 47 |
| tot_b1 | 0.0 | 44.6 | 21170 | 664 | 21834 | 52 |
| tot_b3 | 0.0 | 103.0 | 48594 | 1660 | 50255 | 87 |
| tot_b5 | 0.0 | 150.6 | 70851 | 2542 | 73393 | 118 |
| CoT-SC k=100 (ToT-matched) | 0.0 | 100.0 | 53700 | 8545 | 62245 | 202 |

- game24_tot_b1: top-1 acc 0.0%, any-of-b (oracle) 0.0%; cache hits 495 (calls 4457); elapsed 52s

- game24_tot_b3: top-1 acc 0.0%, any-of-b (oracle) 0.0%; cache hits 1306 (calls 10295); elapsed 87s

- game24_tot_b5: top-1 acc 0.0%, any-of-b (oracle) 0.0%; cache hits 2233 (calls 15059); elapsed 118s

## olmo2-1b - mini_crosswords

| method | accuracy % | calls/inst | input tok/inst | output tok/inst | total tok/inst | elapsed (s) |
|---|---|---|---|---|---|---|
| IO (1 sample) | 0.2 | 1.0 | 846 | 52 | 898 | 0 |
| CoT (1 sample) | 0.1 | 1.0 | 1510 | 172 | 1683 | 2 |
| CoT-SC k=5 | 0.3 | 5.0 | 7551 | 862 | 8413 | 9 |
| CoT-SC k=10 | 0.0 | 10.0 | 15102 | 1723 | 16826 | 17 |
| tot_dfs | 7.0 | 78.5 | 43202 | 3944 | 47146 | 155 |
| tot_dfs_nobacktrack | 2.5 | 18.3 | 6990 | 1471 | 8461 | 26 |
| CoT-SC k=28 (ToT-matched) | 0.0 | 28.0 | 42287 | 4834 | 47121 | 40 |

- crosswords_tot_dfs: letter/word/game = 19.4 / 7.0 / 0.0; +best state (oracle) = 24.0 / 11.5 / 0.0; avg states 46.0, backtracks 26.8, pruned 21.6; cache hits 4292 (calls 1570); elapsed 155s

- crosswords_tot_dfs_nobacktrack: letter/word/game = 9.6 / 2.5 / 0.0; +best state (oracle) = 4.8 / 2.5 / 0.0; avg states 3.3, backtracks 0.0, pruned 0.7; cache hits 78 (calls 366); elapsed 26s

## qwen3-1.7b - game24

| method | accuracy % | calls/inst | input tok/inst | output tok/inst | total tok/inst | elapsed (s) |
|---|---|---|---|---|---|---|
| IO (1 sample) | 9.4 | 1.0 | 239 | 22 | 261 | 6 |
| CoT (1 sample) | 3.1 | 1.0 | 568 | 77 | 645 | 62 |
| CoT-SC k=5 | 2.7 | 5.0 | 2840 | 387 | 3227 | 312 |
| CoT-SC k=10 | 2.7 | 10.0 | 5680 | 775 | 6455 | 625 |
| CoT-SC k=20 | 3.7 | 20.0 | 11360 | 1549 | 12909 | 1250 |
| tot_b1 | 1.0 | 46.3 | 23305 | 1736 | 25041 | 1269 |
| tot_b3 | 2.0 | 100.2 | 49986 | 3706 | 53692 | 1533 |
| tot_b5 | 5.0 | 122.7 | 60127 | 4794 | 64921 | 198 |
| CoT-SC k=100 (ToT-matched) | 3.0 | 100.0 | 56801 | 7726 | 64527 | 225 |

- game24_tot_b1: top-1 acc 1.0%, any-of-b (oracle) 1.0%; cache hits 823 (calls 4633); elapsed 1269s

- game24_tot_b3: top-1 acc 2.0%, any-of-b (oracle) 7.0%; cache hits 2194 (calls 10024); elapsed 1533s

- game24_tot_b5: top-1 acc 5.0%, any-of-b (oracle) 8.0%; cache hits 4702 (calls 12268); elapsed 198s

## qwen3-1.7b - mini_crosswords

| method | accuracy % | calls/inst | input tok/inst | output tok/inst | total tok/inst | elapsed (s) |
|---|---|---|---|---|---|---|
| IO (1 sample) | 1.0 | 1.0 | 831 | 51 | 882 | 13 |
| CoT (1 sample) | 6.6 | 1.0 | 1495 | 200 | 1696 | 73 |
| CoT-SC k=5 | 7.8 | 5.0 | 7476 | 1002 | 8478 | 365 |
| CoT-SC k=10 | 8.0 | 10.0 | 14953 | 2003 | 16956 | 729 |
| tot_dfs | 11.0 | 88.8 | 47961 | 7648 | 55609 | 240 |
| tot_dfs_nobacktrack | 6.0 | 22.6 | 9549 | 1985 | 11534 | 25 |
| CoT-SC k=33 (ToT-matched) | 7.5 | 33.0 | 49345 | 6629 | 55974 | 64 |

- crosswords_tot_dfs: letter/word/game = 28.8 / 11.0 / 0.0; +best state (oracle) = 34.4 / 18.0 / 0.0; avg states 38.8, backtracks 24.1, pruned 21.6; cache hits 2908 (calls 1776); elapsed 240s

- crosswords_tot_dfs_nobacktrack: letter/word/game = 18.6 / 6.0 / 0.0; +best state (oracle) = 13.4 / 6.0 / 0.0; avg states 2.5, backtracks 0.0, pruned 0.9; cache hits 39 (calls 451); elapsed 25s
