"""Resumable experiment harness.

Each experiment writes one JSON shard per configuration under results/<name>/,
so an interrupted sweep resumes where it stopped.

    from runner import Runner
    run = Runner('e1_chain')
    for cfg in configs:
        with run.job(cfg) as job:      # skipped if already done
            job.result = measure(**cfg)
    df = run.frame()
"""

import json, os, time, socket, hashlib, pathlib, traceback, contextlib

BASE = pathlib.Path(os.environ.get('LS_PROJ', pathlib.Path(__file__).resolve().parent.parent))


def _key(cfg: dict) -> str:
    """Stable identifier for a config. Order-independent, type-normalised."""
    canon = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha1(canon.encode()).hexdigest()[:12]


class _Job:
    def __init__(self, cfg):
        self.cfg, self.result, self.skipped = cfg, None, False


class Runner:
    """One Runner per experiment. Results land in BASE/results/<name>/."""

    def __init__(self, name, base=BASE):
        self.name = name
        self.dir = pathlib.Path(base) / 'results' / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log = pathlib.Path(base) / 'logs' / f'{name}.log'
        self.log.parent.mkdir(parents=True, exist_ok=True)
        n = len(self.done())
        self._say(f'=== session start, {n} configs already done ===')

    # ---------- bookkeeping ----------

    def done(self):
        """Keys already recorded. Corrupt shards are reported, not trusted."""
        out = {}
        for f in self.dir.glob('*.json'):
            try:
                out[f.stem] = json.loads(f.read_text())
            except json.JSONDecodeError:
                self._say(f'CORRUPT shard ignored: {f.name}')
        return out

    def _say(self, msg):
        line = f'[{time.strftime("%F %T")}] {msg}'
        print(line)
        with open(self.log, 'a') as fh:
            fh.write(line + '\n')

    # ---------- the main entry point ----------

    @contextlib.contextmanager
    def job(self, cfg):
        """Run one config, unless it is already on disk. Writes on exit.

        A crash inside the block is recorded as a failed shard rather than
        losing the session: rerun after fixing, and only failures repeat.
        """
        k = _key(cfg)
        path = self.dir / f'{k}.json'
        if path.exists():
            try:
                rec = json.loads(path.read_text())
                if rec.get('status') == 'ok':
                    j = _Job(cfg); j.skipped = True
                    self._say(f'skip {k} {cfg}')
                    yield j
                    return
            except json.JSONDecodeError:
                pass

        j, t0 = _Job(cfg), time.time()
        self._say(f'run  {k} {cfg}')
        try:
            yield j
            rec = dict(key=k, cfg=cfg, result=j.result, status='ok',
                       seconds=round(time.time() - t0, 3),
                       host=socket.gethostname(), when=time.strftime('%F %T'))
        except Exception as e:
            rec = dict(key=k, cfg=cfg, result=None, status='failed',
                       error=f'{type(e).__name__}: {e}',
                       trace=traceback.format_exc()[-2000:],
                       seconds=round(time.time() - t0, 3),
                       when=time.strftime('%F %T'))
            self._say(f'FAIL {k}: {rec["error"]}')

        # atomic write: a disconnect mid-write cannot corrupt the shard
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(rec, indent=1, default=str))
        os.replace(tmp, path)
        if rec['status'] == 'ok':
            self._say(f'done {k} in {rec["seconds"]}s')

    # ---------- reading back ----------

    def frame(self, only_ok=True):
        import pandas as pd
        rows = []
        for rec in self.done().values():
            if only_ok and rec.get('status') != 'ok':
                continue
            row = dict(rec['cfg'])
            r = rec.get('result')
            r = r if isinstance(r, dict) else {'result': r}
            row.update({(f'res_{k}' if k in row else k): v for k, v in r.items()})
            row['_seconds'] = rec.get('seconds')
            rows.append(row)
        return pd.DataFrame(rows)

    def failures(self):
        return [r for r in self.done().values() if r.get('status') != 'ok']

    def export(self):
        """Single CSV snapshot, for the paper."""
        out = self.dir.parent / f'{self.name}.csv'
        self.frame().to_csv(out, index=False)
        self._say(f'exported {out}')
        return out


# ======================================================================
# Guards from §0 of the spec. Call these inside every job — the two
# mistakes they catch both cost us a full round of measurements.
# ======================================================================

def assert_blind_region(P, U, nS, nA, k, distances):
    """A dense instance has U reachable in one step from almost everywhere,
    so B_k is empty and depth is inert. We measured identical CR across
    k=1,2,3 before noticing. Returns |B_k| for logging."""
    d = distances(P, U, nS, nA)
    nb = int((d > k).sum())
    if nb == 0:
        raise ValueError(f'blind region empty at k={k}: depth is inert here')
    return nb


def assert_hold_action(P, U, nS, nA, k, distances, tol=1e-12):
    """Without (A1) every action at a gated state carries hazard, the gate
    ratio is 1, and no mechanism helps at any strictness — violation stays
    at 1.000 even at S=1e12."""
    d = distances(P, U, nS, nA)
    for s in range(nS):
        if s in U or d[s] > k:
            continue
        if not any(all(d[t] >= d[s] for t in range(nS) if P[s, a, t] > tol)
                   for a in range(nA)):
            raise ValueError(f'(A1) violated at state {s}: no hold action')
    return True
