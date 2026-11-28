"""Timed training runs, one at a time, on a quiet machine (system python; no packages needed). Harness version 2
(review item 11).

  timed.py queue <file>     run every line "<env> <arm> <space> <k> <seed> [sweep]" in order, skipping lines with a
                            valid version-2 record already; then exit. Holds OUT/timed.lock for each run.

Quiet gate: before each run, the machine's busy CPU (everything; nothing of the run exists yet) averaged over a 3 s
sample must be under GATE = 1.0 core (re-sampled until it is). Monitoring: the run's process tree and the whole machine every
0.1 s, confined to the TRAIN_START..TRAIN_END window printed from inside the trainer immediately around the training
call (the Rust harness prints its own). Valid when the gate passed, the training exited 0, and the rest of the machine
(machine busy cores minus this run's tree and minus this monitor) never averaged above OTHERS_MAX = 1.0 core over any 60 s
of the window (over the whole window when shorter); 1.0 because 1.4 cores of this run's own GPU evaluation (memory-bound
reads) slowed L-h at 32,768 by 17% (6.9 s quiet, 8.1 s overlapped). The run's CPU is taken from process-level cumulative
counters (utime + stime of each process of the tree), which keep exited threads
(accounting 3; the first version summed live threads and leaked about a core into 'others' for O-emp's per-cell thread
pools); runs under 5 s are judged on the 3 s quiet samples before and right after them instead. Invalid runs are kept
as records, their centroids set aside, and the run repeated (up to 3 attempts); a run over 300 s invalidated twice by 1 to 2
cores of background that is not this run's (top outside consumers logged per run) keeps its second time, flagged.
OUT/timing2.jsonl.
"""
import fcntl, json, os, subprocess, sys, threading, time
from pathlib import Path

OUT = Path('/data2/latent-basemap-research/centroid-trainers-20261121')
CODE = Path(__file__).resolve().parent
HZ = os.sysconf('SC_CLK_TCK')
GATE = 1.0; OTHERS_MAX = 1.0; ATTEMPTS = 3; DT = 0.1; REC = OUT / 'timing2.jsonl'


def sys_busy():
    v = list(map(int, Path('/proc/stat').read_text().splitlines()[0].split()[1:])); return sum(v) - v[3] - v[4]


def busy_cores(seconds=3.0):
    a = sys_busy(); t = time.monotonic(); time.sleep(seconds); return (sys_busy() - a) / HZ / (time.monotonic() - t)


def load1():
    return float(Path('/proc/loadavg').read_text().split()[0])


def tree(pid):
    out = [pid]; i = 0
    while i < len(out):
        try:
            for t in Path(f'/proc/{out[i]}/task').iterdir():
                out += [int(c) for c in (t / 'children').read_text().split()]
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
        i += 1
    return out


def threads_cpu(pids):
    """(per-thread CPU ticks, used only to count busy threads; per-process cumulative CPU ticks = utime + stime + cutime +
    from /proc/<pid>/stat without cutime/cstime (a reaped child would be counted twice), which keeps exited threads; anonymous RSS)"""
    cpu = {}; proc = {}; rss = 0
    for p in pids:
        try:
            s = Path(f'/proc/{p}/stat').read_text(); r = s[s.rfind(')') + 2:].split(); proc[p] = int(r[11]) + int(r[12])          # utime + stime: includes the process's exited threads
            for t in Path(f'/proc/{p}/task').iterdir():
                s = (t / 'stat').read_text(); r = s[s.rfind(')') + 2:].split(); cpu[(p, int(t.name))] = int(r[11]) + int(r[12])
            st = Path(f'/proc/{p}/status').read_text()
            if 'RssAnon:' in st:
                rss += int(st.split('RssAnon:')[1].split()[0]) * 1024     # anonymous memory only (memmap pages excluded)
        except (FileNotFoundError, ProcessLookupError, ValueError, PermissionError, IndexError):
            pass
    return cpu, proc, rss


def all_proc_cpu():
    out = {}
    for d in Path('/proc').iterdir():
        if d.name.isdigit():
            try:
                s = (d / 'stat').read_text(); r = s[s.rfind(')') + 2:].split(); out[int(d.name)] = (int(r[11]) + int(r[12]), s[s.find('(') + 1:s.rfind(')')])
            except (FileNotFoundError, ProcessLookupError, ValueError, PermissionError, IndexError):
                pass
    return out


def cgroup(pid):
    try:
        return Path(f'/proc/{pid}/cgroup').read_text().strip().split('/')[-1]
    except Exception:
        return '?'


def tag_of(arm, sweep):
    if sweep in (None, '', '-'):
        return arm
    return f'{arm}-r{int(float(sweep))}' if arm.split('-')[0] == 'lhr' else f'{arm}-e{float(sweep):g}'


def valid_done(arm, s, k, seed, sweep):
    if not REC.exists():
        return False
    want = (tag_of(arm, sweep), s, int(k), int(seed))
    return any(r.get('valid') and (r['tag'], r['space'], r['k'], r['seed']) == want for r in map(json.loads, REC.read_text().splitlines()))


def run_one(env, arm, s, k, seed, sweep=None):
    tag = tag_of(arm, sweep); name = f'{s}-k{k}-{tag}-s{seed}'; logf = OUT / 'logs' / 'timed2' / f'{name}.log'; logf.parent.mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    while (g0 := busy_cores()) >= GATE:
        pass
    waited = time.monotonic() - t; l_start = load1()
    cmd = ['bash', str(CODE / 'run.sh'), env, str(CODE / 'train.py'), arm, s, str(k), str(seed), sweep or '-', '12']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(os.environ, CT_THREADS='12'), text=True); marks = {}

    def reader():
        with open(logf, 'w') as f:
            for line in p.stdout:
                f.write(line); f.flush(); w = line.split()
                if len(w) == 2 and w[0] in ('TRAIN_START', 'TRAIN_END'):
                    marks[w[0]] = float(w[1])
    th = threading.Thread(target=reader, daemon=True); th.start()
    samples = []; prev = None; top = {}; snap = None; tsnap = 0
    while p.poll() is None:
        now = time.time(); tr = tree(p.pid); cpu, proc, rss = threads_cpu(tr); sb = sys_busy(); me = sum(os.times()[:2])   # this monitor's own CPU is not 'others'
        if prev is not None:
            dt = now - prev[0]; d = {x: (c - prev[1].get(x, c)) / HZ / dt for x, c in cpu.items()}
            mine = sum(c - prev[4].get(q, c) for q, c in proc.items()) / HZ / dt; busy = (sb - prev[2]) / HZ / dt
            samples.append(dict(t=now, mine=mine, others=max(0.0, busy - mine - (me - prev[3]) / dt), busy_threads=sum(1 for v in d.values() if v > 0.5), rss=rss))
        if now - tsnap > 5 and marks.get('TRAIN_START'):       # every 5 s: which processes outside the run used CPU
            cur = all_proc_cpu(); skip = set(tr) | {os.getpid()}
            if snap is not None:
                for q, (c, nm) in cur.items():
                    if q not in skip and q in snap and c > snap[q][0]:
                        top[q] = (top.get(q, (0, nm))[0] + c - snap[q][0], nm)
            snap = cur; tsnap = now
        prev = (now, cpu, sb, me, proc); time.sleep(DT)
    th.join(); rc = p.returncode; l_end = load1()
    a, b = marks.get('TRAIN_START', 0), marks.get('TRAIN_END', 1e18); W = [x for x in samples if a <= x['t'] <= b + DT]
    oth = [x['others'] for x in W]; n60 = int(60 / DT)
    mov = [sum(oth[i:i + n60]) / len(oth[i:i + n60]) for i in range(0, max(1, len(oth) - n60 + 1))] if oth else []
    short = (b - a) < 5.0; after = busy_cores() if short else None      # runs under 5 s: judged on quiet samples before and after (the in-window share is too noisy)
    bt = sorted(x['busy_threads'] for x in W) or [0]; mine = [x['mine'] for x in W]
    rec = dict(space=s, k=int(k), arm=arm, tag=tag, seed=int(seed), env=env, rc=rc, harness_version=2, waited_for_quiet_s=round(waited), gate_busy_cores_before=round(g0, 2),
               load1_start=l_start, load1_end=l_end, others_cores_60s_max=round(max(mov), 2) if mov else None, others_cores_mean=round(sum(oth) / len(oth), 2) if oth else None,
               busy_cores_after_short_run=round(after, 2) if after is not None else None, run_cores_mean=round(sum(mine) / len(mine), 2) if mine else None,
               busy_threads_median=bt[len(bt) // 2], busy_threads_p90=bt[int(len(bt) * .9)], busy_threads_max=bt[-1],
               peak_tree_rss_anon_gib=round(max([x['rss'] for x in samples] or [0]) / 2**30, 2), samples_in_window=len(W), window_s=round(b - a, 3) if b < 1e17 else None,
               utc_end=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               top_outside_cpu_s=[dict(pid=q, comm=nm, cgroup=cgroup(q), cpu_s=round(c / HZ, 1)) for q, (c, nm) in sorted(top.items(), key=lambda x: -x[1][0])[:5]], accounting=3)
    tj = OUT / 'cents' / s / f'k{int(k)}' / f'{tag}.s{int(seed)}' / 'train.json'
    if rc == 0 and tj.exists():
        tr = json.loads(tj.read_text()); rec.update({x: tr.get(x) for x in ('train_wall_s', 'train_cpu_s', 'returns', 'balance_factor', 'seeded', 'objective', 'input_dtype', 'lance',
                                                                          'lloyd_iterations_total', 'refine_iters', 'epochs')})
    quiet = (after is not None and after < GATE) if short else (bool(mov) and max(mov) <= OTHERS_MAX)
    rec['valid'] = bool(rc == 0 and 'TRAIN_START' in marks and 'TRAIN_END' in marks and quiet)
    with open(REC, 'a') as f:
        f.write(json.dumps(rec) + '\n')
    print(time.strftime('%H:%M:%S'), json.dumps(rec), flush=True)
    if rc == 0 and not rec['valid'] and tj.exists():
        os.rename(tj.parent, tj.parent.with_name(tj.parent.name + f'.invalid{int(time.time())}'))
    return rec


def queue(fname):
    """Re-reads the file before every run, so lines can be added, removed or reordered while it runs."""
    tries = {}; fails = {}
    while True:
        lines = [tuple(l.split()) for l in Path(fname).read_text().splitlines() if l.strip() and not l.startswith('#')]
        todo = [w for w in lines if tries.get(w, 0) < ATTEMPTS and not valid_done(w[1], w[2], w[3], w[4], w[5] if len(w) > 5 else None)]
        if not todo:
            break
        w = todo[0]; env, arm, s, k, seed = w[:5]; sw = w[5] if len(w) > 5 else None; tries[w] = tries.get(w, 0) + 1
        with open(OUT / 'timed.lock', 'w') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX); r = run_one(env, arm, s, k, seed, sw)
        if r['rc'] == 0 and not r['valid'] and (r.get('window_s') or 0) > 300 and 1.0 < (r.get('others_cores_60s_max') or 9) <= 2.0 \
                and not any('trainers-' in t['cgroup'] for t in r.get('top_outside_cpu_s', [])):
            prior = [x for x in map(json.loads, REC.read_text().splitlines()[:-1]) if (x['tag'], x['space'], x['k'], x['seed']) == (r['tag'], r['space'], r['k'], r['seed'])
                     and not x['valid'] and 1.0 < (x.get('others_cores_60s_max') or 9) <= 2.0]
            if prior:                                     # second invalidation by 1 to 2 cores of background that is not this run's: keep it
                r = dict(r, valid=True, flag='background 1 to 2 cores (second attempt kept; not this run\'s work)')
                with open(REC, 'a') as f:
                    f.write(json.dumps(r) + '\n')
                tj = OUT / 'cents' / s / f'k{int(k)}' / f'{r["tag"]}.s{int(seed)}'; inv = sorted(tj.parent.glob(tj.name + '.invalid*'))
                if inv and not tj.exists():
                    os.rename(inv[-1], tj)
                print('kept with flag', w, flush=True)
        if r['rc'] != 0:
            tries[w] = ATTEMPTS; key = (arm, s, k); fails[key] = fails.get(key, 0) + 1; print('FAILED', w, flush=True)
            if fails[key] >= 2:
                print('STOP: same run failed twice', w, flush=True); sys.exit(3)
    print(time.strftime('%H:%M:%S'), 'queue done', fname, flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
