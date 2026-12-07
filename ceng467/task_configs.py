# CENG467 HW1 - Student: Refia Müleyke Kılıç
"""Named OLMES task configs so that e.g. `olmes --task game24:cot::ceng467` works from the CLI.
Kept dependency-free because oe_eval/configs/tasks.py imports it."""

CENG467_TASK_CONFIGS = {
    "game24:io::ceng467": {"task_name": "game24:io", "split": "test", "primary_metric": "acc_mean"},
    "game24:cot::ceng467": {"task_name": "game24:cot", "split": "test", "primary_metric": "acc_mean"},
    "mini_crosswords:io::ceng467": {"task_name": "mini_crosswords:io", "split": "test",
                                    "primary_metric": "word_mean"},
    "mini_crosswords:cot::ceng467": {"task_name": "mini_crosswords:cot", "split": "test",
                                     "primary_metric": "word_mean"},
}
