# Q13 - Paper (GPT-4) vs. this reproduction

## Game of 24 (success %)

| setting | paper | olmo2-1b | qwen3-1.7b |
|---|---|---|---|
| IO (mean single sample) | 7.3 | 3.2 ± 0.4 | 9.4 ± 0.4 |
| CoT (mean single sample) | 4.0 | 0.1 ± 0.0 | 3.1 ± 0.3 |
| CoT-SC (paper k=100; ours k=20) | 9.0 | 0.0 ± 0.0 | 3.7 ± 0.6 |
| ToT b=1 | 45.0 | 0.0 | 1.0 |
| ToT b=5 top-1 (authors' rerun 62) | 62.0 | 0.0 | 5.0 |
| ToT b=5 any-of-5 (oracle; paper 74, rerun 69) | 74.0 | 0.0 | 8.0 |

## Mini Crosswords (letter / word / game %)

| setting | paper | olmo2-1b | qwen3-1.7b |
|---|---|---|---|
| IO | 38.7 / 14.0 / 0.0 | 9.2 ± 0.3 / 0.2 ± 0.2 / 0.0 ± 0.0 | 16.7 ± 0.2 / 1.0 ± 0.1 / 0.0 ± 0.0 |
| CoT | 40.6 / 15.6 / 1.0 | 8.1 ± 0.3 / 0.1 ± 0.1 / 0.0 ± 0.0 | 26.9 ± 0.2 / 6.6 ± 0.3 / 0.0 ± 0.0 |
| ToT (DFS) | 78.0 / 60.0 / 20.0 | 19.4 / 7.0 / 0.0 | 28.8 / 11.0 / 0.0 |
| ToT -backtrack | 54.6 / 20.0 / 5.0 | 9.6 / 2.5 / 0.0 | 18.6 / 6.0 / 0.0 |
| ToT +best state (oracle) | 82.4 / 67.5 / 35.0 | 24.0 / 11.5 / 0.0 | 34.4 / 18.0 / 0.0 |

Notes: paper IO/CoT crossword logs used games 0-19 (not the ToT test games); we use the same 20 test games for every method. Paper CoT number = mean single-sample success; ours likewise.
