# Q11 - PoT vs. ToT vs. CoT-SC (same puzzle subset)


## qwen3-1.7b - pot_game24_G8_R4 (20 instances: g24_900 .. g24_919)

hyperparameters: {"group": 8, "rounds": 4, "ppo_epochs": 3, "lr": 0.0001, "lora_r": 8, "lora_alpha": 16, "beta": 0.02, "clip": 0.3, "no_update": false, "early_stop": true}

- acc before update (1 sample, fixed seed): 0.0%
- acc after update (1 sample, same seed): 0.0%
- solved by any sample during PoT (checker = execution feedback): 10.0%
- per instance: generation calls 31.6, gen input tok 17940, gen output tok 2347, forward passes 24.0, backward passes 14.4, tokens through training passes 15504, optimizer steps 1.8; total time 984s
- instances whose committed answer changed after the update: 7
- CoT-SC k=20 (cot) on the same subset: maj@20 5.0%, pass@20 (checker oracle) 5.0%, tokens/inst 12913
- game24_tot_b1 on the same subset: top-1 0.0%, any-of-b (oracle) 0.0%, tokens/inst 25041
- game24_tot_b3 on the same subset: top-1 5.0%, any-of-b (oracle) 10.0%, tokens/inst 53692
- game24_tot_b5 on the same subset: top-1 5.0%, any-of-b (oracle) 10.0%, tokens/inst 64921
- CoT-SC k=100 (cotsc_matched_k100) on the same subset: maj@100 5.0%, pass@100 (checker oracle) 10.0%, tokens/inst 64527

## qwen3-1.7b - pot_game24_G8_R4_noupdate (20 instances: g24_900 .. g24_919)

hyperparameters: {"group": 8, "rounds": 4, "ppo_epochs": 3, "lr": 0.0001, "lora_r": 8, "lora_alpha": 16, "beta": 0.02, "clip": 0.3, "no_update": true, "early_stop": true}

- acc before update (1 sample, fixed seed): 0.0%
- acc after update (1 sample, same seed): 0.0%
- solved by any sample during PoT (checker = execution feedback): 10.0%
- per instance: generation calls 31.6, gen input tok 17940, gen output tok 2398, forward passes 0.0, backward passes 0.0, tokens through training passes 0, optimizer steps 0.0; total time 862s
- instances whose committed answer changed after the update: 0
- CoT-SC k=20 (cot) on the same subset: maj@20 5.0%, pass@20 (checker oracle) 5.0%, tokens/inst 12913
- game24_tot_b1 on the same subset: top-1 0.0%, any-of-b (oracle) 0.0%, tokens/inst 25041
- game24_tot_b3 on the same subset: top-1 5.0%, any-of-b (oracle) 10.0%, tokens/inst 53692
- game24_tot_b5 on the same subset: top-1 5.0%, any-of-b (oracle) 10.0%, tokens/inst 64921
- CoT-SC k=100 (cotsc_matched_k100) on the same subset: maj@100 5.0%, pass@100 (checker oracle) 10.0%, tokens/inst 64527

## qwen3-1.7b - pot_mini_crosswords_G8_R3 (5 instances: cw_0 .. cw_20)

hyperparameters: {"group": 8, "rounds": 3, "ppo_epochs": 3, "lr": 0.0001, "lora_r": 8, "lora_alpha": 16, "beta": 0.02, "clip": 0.3, "no_update": false, "early_stop": true}

- acc before update (1 sample, fixed seed): 6.0%
- acc after update (1 sample, same seed): 8.0%
- solved by any sample during PoT (checker = execution feedback): 0.0%
- per instance: generation calls 26.0, gen input tok 38896, gen output tok 4803, forward passes 120.0, backward passes 72.0, tokens through training passes 201838, optimizer steps 9.0; total time 883s
- instances whose committed answer changed after the update: 5
