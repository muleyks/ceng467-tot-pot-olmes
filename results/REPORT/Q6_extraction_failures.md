# Q6 - Extraction failures (separate from wrong answers)

| model | run | seed | failures / samples | rate | Game24: no 'Answer:' line at all | Crosswords: outputs not in the 5x5 letter format (scored as wrong, not failures) |
|---|---|---|---|---|---|---|
| olmo2-1b | game24_io_seed1234 | 1234 | 2 / 2000 | 0.10% | 1 |  |
| olmo2-1b | game24_cot_seed1234 | 1234 | 38 / 2000 | 1.90% | 20 |  |
| olmo2-1b | mini_crosswords_io_seed1234 | 1234 | 0 / 200 | 0.00% |  | 200 |
| olmo2-1b | mini_crosswords_cot_seed1234 | 1234 | 0 / 200 | 0.00% |  | 200 |
| olmo2-1b | game24_io_seed42 | 42 | 1 / 2000 | 0.05% | 0 |  |
| olmo2-1b | game24_cot_seed42 | 42 | 25 / 2000 | 1.25% | 12 |  |
| olmo2-1b | mini_crosswords_io_seed42 | 42 | 0 / 200 | 0.00% |  | 200 |
| olmo2-1b | mini_crosswords_cot_seed42 | 42 | 0 / 200 | 0.00% |  | 200 |
| olmo2-1b | game24_io_seed2026 | 2026 | 5 / 2000 | 0.25% | 2 |  |
| olmo2-1b | game24_cot_seed2026 | 2026 | 35 / 2000 | 1.75% | 24 |  |
| olmo2-1b | mini_crosswords_io_seed2026 | 2026 | 0 / 200 | 0.00% |  | 200 |
| olmo2-1b | mini_crosswords_cot_seed2026 | 2026 | 1 / 200 | 0.50% |  | 200 |
| olmo2-1b | game24_cotsc_matched_k100_seed1234 | 1234 | 152 / 10000 | 1.52% | 86 |  |
| olmo2-1b | mini_crosswords_cotsc_matched_k28_seed1234 | 1234 | 0 / 560 | 0.00% |  | 560 |
| qwen3-1.7b | game24_io_seed1234 | 1234 | 4 / 2000 | 0.20% | 0 |  |
| qwen3-1.7b | game24_cot_seed1234 | 1234 | 0 / 2000 | 0.00% | 0 |  |
| qwen3-1.7b | mini_crosswords_io_seed1234 | 1234 | 5 / 200 | 2.50% |  | 37 |
| qwen3-1.7b | mini_crosswords_cot_seed1234 | 1234 | 6 / 200 | 3.00% |  | 153 |
| qwen3-1.7b | game24_io_seed42 | 42 | 2 / 2000 | 0.10% | 0 |  |
| qwen3-1.7b | game24_cot_seed42 | 42 | 2 / 2000 | 0.10% | 0 |  |
| qwen3-1.7b | mini_crosswords_io_seed42 | 42 | 2 / 200 | 1.00% |  | 32 |
| qwen3-1.7b | mini_crosswords_cot_seed42 | 42 | 2 / 200 | 1.00% |  | 146 |
| qwen3-1.7b | game24_io_seed2026 | 2026 | 2 / 2000 | 0.10% | 0 |  |
| qwen3-1.7b | game24_cot_seed2026 | 2026 | 1 / 2000 | 0.05% | 1 |  |
| qwen3-1.7b | mini_crosswords_io_seed2026 | 2026 | 2 / 200 | 1.00% |  | 28 |
| qwen3-1.7b | mini_crosswords_cot_seed2026 | 2026 | 7 / 200 | 3.50% |  | 139 |
| qwen3-1.7b | mini_crosswords_cotsc_matched_k33_seed1234 | 1234 | 20 / 660 | 3.03% |  | 480 |
| qwen3-1.7b | game24_cotsc_matched_k100_seed1234 | 1234 | 7 / 10000 | 0.07% | 1 |  |

Threshold: extraction failures should be < 2% of samples.
