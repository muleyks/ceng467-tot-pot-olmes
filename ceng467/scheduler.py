# CENG467 HW1 - Student: Refia Müleyke Kılıç
"""Lock-step batching of many searches. Each search is a Python generator that yields a list of
CallSpecs and receives the list of outputs (n strings per spec). All pending requests of all
instances are sent to the model as ONE batch, e.g. one BFS level of all Game-of-24 puzzles, or one
DFS step of all 20 crossword games."""
from collections import defaultdict
from typing import Callable, Dict, Generator


def run_lockstep(searches: Dict[str, Generator], backend, on_done: Callable[[str, dict], None],
                 progress: bool = True):
    pending = {}

    def advance(iid, value):
        g = searches[iid]
        try:
            specs = g.send(value) if value is not None else next(g)
            while specs is not None and len(specs) == 0:
                specs = g.send([])
            pending[iid] = specs
        except StopIteration as e:
            pending.pop(iid, None)
            on_done(iid, e.value)

    for iid in list(searches):
        advance(iid, None)
    rnd = 0
    while pending:
        rnd += 1
        batch, owners = [], []
        for iid, specs in pending.items():
            for s in specs:
                batch.append((iid, s))
                owners.append(iid)
        if progress:
            n_req = sum(s.n for _, s in batch)
            print(f"[scheduler] round {rnd}: {len(pending)} active searches, {len(batch)} call-specs, "
                  f"{n_req} samples", flush=True)
        outs = backend.run(batch)
        per = defaultdict(list)
        for iid, o in zip(owners, outs):
            per[iid].append(o)
        for iid in list(pending.keys()):
            advance(iid, per[iid])
