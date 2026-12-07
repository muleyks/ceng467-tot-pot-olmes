# Q5 - Part 1 results (mean ± std over 3 seeds; accuracy in %)


## olmo2-1b

### Game of 24 (100 test puzzles)

| method | accuracy (mean single sample) | accuracy (sample 0) | maj@1 | maj@5 | maj@10 | maj@20 | pass@20 (oracle) |
|---|---|---|---|---|---|---|---|
| IO | 3.2 ± 0.4 | 3.0 ± 0.0 | 3.0 ± 0.0 | 2.7 ± 0.6 | 3.3 ± 0.6 | 3.7 ± 0.6 | 6.0 ± 0.0 |
| CoT / CoT-SC | 0.1 ± 0.0 | 0.3 ± 0.6 | 0.3 ± 0.6 | 0.3 ± 0.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 1.3 ± 0.6 |

### Mini Crosswords (20 test games): letter / word / game

| method | mean single sample | sample 0 | maj@5 (per cell) | maj@10 (per cell) |
|---|---|---|---|---|
| IO | 9.2 ± 0.3 / 0.2 ± 0.2 / 0.0 ± 0.0 | 8.1 ± 2.1 / 0.0 ± 0.0 / 0.0 ± 0.0 | 11.0 ± 0.9 / 0.2 ± 0.3 / 0.0 ± 0.0 | 11.8 ± 1.1 / 0.2 ± 0.3 / 0.0 ± 0.0 |
| CoT / CoT-SC | 8.1 ± 0.3 / 0.1 ± 0.1 / 0.0 ± 0.0 | 7.5 ± 1.3 / 0.2 ± 0.3 / 0.0 ± 0.0 | 10.1 ± 0.6 / 0.3 ± 0.3 / 0.0 ± 0.0 | 10.8 ± 1.0 / 0.0 ± 0.0 / 0.0 ± 0.0 |

CoT-SC at ToT-matched budget (Game24, k=100): maj@100 = 0.0%, tokens/inst = 62245

CoT-SC at ToT-matched budget (Crosswords, k=28): letter/word/game maj@28 = 12.6 / 0.0 / 0.0, tokens/inst = 47121

## qwen3-1.7b

### Game of 24 (100 test puzzles)

| method | accuracy (mean single sample) | accuracy (sample 0) | maj@1 | maj@5 | maj@10 | maj@20 | pass@20 (oracle) |
|---|---|---|---|---|---|---|---|
| IO | 9.4 ± 0.4 | 10.0 ± 1.0 | 10.0 ± 1.0 | 10.0 ± 1.0 | 9.0 ± 1.0 | 9.3 ± 0.6 | 17.3 ± 1.5 |
| CoT / CoT-SC | 3.1 ± 0.3 | 3.0 ± 1.0 | 3.0 ± 1.0 | 2.7 ± 1.2 | 2.7 ± 1.2 | 3.7 ± 0.6 | 7.3 ± 0.6 |

### Mini Crosswords (20 test games): letter / word / game

| method | mean single sample | sample 0 | maj@5 (per cell) | maj@10 (per cell) |
|---|---|---|---|---|
| IO | 16.7 ± 0.2 / 1.0 ± 0.1 / 0.0 ± 0.0 | 16.8 ± 0.9 / 0.8 ± 0.3 / 0.0 ± 0.0 | 17.3 ± 0.6 / 0.8 ± 0.3 / 0.0 ± 0.0 | 17.1 ± 0.7 / 1.0 ± 0.0 / 0.0 ± 0.0 |
| CoT / CoT-SC | 26.9 ± 0.2 / 6.6 ± 0.3 / 0.0 ± 0.0 | 27.1 ± 1.2 / 7.0 ± 0.5 / 0.0 ± 0.0 | 31.0 ± 0.5 / 7.8 ± 1.0 / 0.0 ± 0.0 | 31.7 ± 0.8 / 8.0 ± 0.5 / 0.0 ± 0.0 |

CoT-SC at ToT-matched budget (Crosswords, k=33): letter/word/game maj@33 = 29.4 / 7.5 / 0.0, tokens/inst = 55974

CoT-SC at ToT-matched budget (Game24, k=100): maj@100 = 3.0%, tokens/inst = 64527
