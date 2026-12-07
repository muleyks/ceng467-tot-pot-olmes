# CENG467 HW1 - Student: Refia Müleyke Kılıç
"""1) writes your name / student ID into the header of every file written or modified for the homework,
2) builds CENG467_hw1_code_<ID>.zip (< 5 MB) with the code, LOGS/, FIGURES/, REPORT/ and the notebook.

  python oe_eval/ceng467/make_submission.py --name "Ad Soyad" --id 123456789 --sub SUBMISSION
Essential files are added first; if the 5 MB budget is reached, the largest non-essential OLMES files
(third-party dependency data) are left out and listed in EXCLUDED_FILES.txt inside the zip."""
import argparse
import glob
import os
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OLMES = os.path.dirname(os.path.dirname(HERE))
BUDGET = int(4.85 * 1024 * 1024)


def fill_headers(name, sid):
    files = glob.glob(os.path.join(HERE, "*.py")) + [
        os.path.join(OLMES, "oe_eval", "tasks", "oe_eval_tasks", "__init__.py"),
        os.path.join(OLMES, "oe_eval", "configs", "tasks.py")]
    for f in files:
        s = open(f).read()
        if "Refia Müleyke Kılıç" in s or "" in s:
            open(f, "w").write(s.replace("Refia Müleyke Kılıç", name).replace("", sid))
    # mark the two modified OLMES core files at the very top as well
    for f in files[-2:]:
        s = open(f).read()
        head = f"# Modified for CENG467 HW1 by {name} ({sid}): CENG467 task registration hook at the end of file\n"
        if not s.startswith(head):
            open(f, "w").write(head + s)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--sub", default="SUBMISSION", help="folder with LOGS/ FIGURES/ REPORT/ from analyze.py")
    p.add_argument("--notebook", default=None)
    a = p.parse_args()
    fill_headers(a.name, a.id)
    zpath = f"CENG467_hw1_code_{a.id}.zip"
    skip_dirs = {".git", "__pycache__", "outputs", "workspace", ".ipynb_checkpoints", "SUBMISSION"}
    essential, other = [], []
    for root, dirs, files in os.walk(OLMES):
        dirs[:] = [d for d in dirs if d not in skip_dirs and not d.endswith(".egg-info")]
        for fn in files:
            full = os.path.join(root, fn)
            arc = os.path.join("olmes", os.path.relpath(full, OLMES))
            if "/ceng467/" in full or fn in ("pyproject.toml", "README.md", "LICENSE") and root == OLMES \
                    or full.endswith(("oe_eval_tasks/__init__.py", "configs/tasks.py")):
                essential.append((full, arc))
            else:
                other.append((full, arc))
    for sub in ("LOGS", "FIGURES", "REPORT"):
        for full in glob.glob(os.path.join(a.sub, sub, "**", "*"), recursive=True):
            if os.path.isfile(full):
                essential.append((full, os.path.relpath(full, a.sub)))
    if a.notebook and os.path.exists(a.notebook):
        essential.append((a.notebook, os.path.basename(a.notebook)))
    other.sort(key=lambda x: os.path.getsize(x[0]))
    excluded = []
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for full, arc in essential:
            z.write(full, arc)
        z.fp.flush()
        for full, arc in other:
            if os.path.getsize(zpath) + os.path.getsize(full) * 0.35 > BUDGET:
                excluded.append(arc)
                continue
            z.write(full, arc)
            z.fp.flush()
        if excluded:
            z.writestr("EXCLUDED_FILES.txt", "Left out to respect the 5 MB limit (unmodified OLMES files, "
                                             "available at github.com/allenai/olmes):\n" + "\n".join(excluded))
    size = os.path.getsize(zpath) / 1024 / 1024
    print(f"wrote {zpath}: {size:.2f} MB, {len(excluded)} unmodified OLMES files excluded")
    if size > 5:
        print("WARNING: > 5 MB. Remove some LOGS files (e.g. LOGS/runs/*/*predictions.jsonl) and rerun.")


if __name__ == "__main__":
    main()
