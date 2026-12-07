# CENG467 HW1 - Student: Refia Müleyke Kılıç
"""Idempotently adds the two registration hooks to OLMES core files:
  oe_eval/tasks/oe_eval_tasks/__init__.py  -> TASK_REGISTRY.update(CENG467_TASK_REGISTRY)
  oe_eval/configs/tasks.py                 -> TASK_CONFIGS.update(CENG467_TASK_CONFIGS)
Usage:  python oe_eval/ceng467/install_hooks.py"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../oe_eval
MARK = "# >>> CENG467 HW1 hook"
HOOKS = {
    os.path.join(ROOT, "tasks", "oe_eval_tasks", "__init__.py"):
        f"\n{MARK} (modified by Refia Müleyke Kılıç)\n"
        "from oe_eval.ceng467.olmes_tasks import CENG467_TASK_REGISTRY  # noqa: E402\n\n"
        "TASK_REGISTRY.update(CENG467_TASK_REGISTRY)\n",
    os.path.join(ROOT, "configs", "tasks.py"):
        f"\n{MARK} (modified by Refia Müleyke Kılıç)\n"
        "from oe_eval.ceng467.task_configs import CENG467_TASK_CONFIGS  # noqa: E402\n\n"
        "TASK_CONFIGS.update(CENG467_TASK_CONFIGS)\n",
}

if __name__ == "__main__":
    for path, hook in HOOKS.items():
        src = open(path).read()
        if MARK in src:
            print("already installed:", path)
            continue
        with open(path, "a") as f:
            f.write(hook)
        print("installed hook:", path)
