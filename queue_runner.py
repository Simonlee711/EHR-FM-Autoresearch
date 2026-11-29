"""Sequential experiment queue for the research agent (fault tolerant).

Append lines to results/queue.txt:   <objective> <size> <budget> <seed> <fidelity> [notes...]
  * notes may include `site=<eicu|nwicu>` to pretrain on another site
  * fidelity `scale`/`full` automatically evaluates on every site (--transport)

Robustness:
  * every line runs once (tracked in results/queue_done.txt); a failed run is retried up to
    MAX_TRIES times (attempts tracked in results/queue_attempts.json, survives restarts)
  * each run has a wall-clock timeout by model size; on timeout its whole process group is killed
  * after MAX_TRIES failures the line is marked done and listed in results/queue_failed.txt
  * a pid lock prevents two runners from sharing the GPU
"""
import json, os, signal, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
Q = os.path.join(ROOT, "results", "queue.txt")
DONE = os.path.join(ROOT, "results", "queue_done.txt")
FAILED = os.path.join(ROOT, "results", "queue_failed.txt")
ATT = os.path.join(ROOT, "results", "queue_attempts.json")
LOCK = os.path.join(ROOT, "results", "queue_runner.pid")
MAX_TRIES = 5
TIMEOUT_H = {"xs": 1.5, "s": 3, "m": 8, "l": 14, "xl": 30, "xs_mamba": 3, "s_mamba": 6, "m_mamba": 10, "l_mamba": 20, "xl_mamba": 40}


def lines(p):
    return [l.strip() for l in open(p)] if os.path.exists(p) else []


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M')}] {msg}", flush=True)


def take_lock():
    if os.path.exists(LOCK):
        try:
            pid = int(open(LOCK).read().strip())
            if pid != os.getpid():
                os.kill(pid, 0)
                log(f"another runner (pid {pid}) is alive; exiting")
                sys.exit(0)
        except (ValueError, ProcessLookupError, PermissionError):
            pass
    open(LOCK, "w").write(str(os.getpid()))


def run_line(l):
    if l.startswith("@evalckpt"):  # "@evalckpt <run_id> <size> - full [site ...]": full protocol from a saved checkpoint
        f = l.split()                 # <run_id> may be "<objective>|<size>": latest checkpoint of that pair
        rid = f[1]
        if "|" in rid:
            import pandas as pd
            o, sz = rid.split("|")
            idx = pd.read_csv(os.path.join(ROOT, "checkpoints", "index.tsv"), sep="\t")
            m = idx[(idx.objective == o) & (idx["size"] == sz)]
            if m.empty:
                return False, f"no checkpoint for {rid}", "", "", 0.0
            rid = m.run_id.iloc[-1]
        cmd = [sys.executable, "-u", "run.py", "evalckpt", "--run-id", rid] + (["--sites"] + f[5:] if len(f) > 5 else [])
        return _exec(cmd, f[2])
    if l.startswith("@utility"):  # "@utility <run_id> <size> - util": clinical-utility eval (utility.py)
        return _exec([sys.executable, "-u", "utility.py", l.split()[1]], l.split()[2])
    obj, size, budget, seed, fid, *notes = l.split()
    site = next((n.split("=", 1)[1] for n in notes if n.startswith("site=")), "mimic")
    cmd = [sys.executable, "-u", "run.py", "train", "--objective", obj, "--size", size, "--budget", budget,
           "--seed", seed, "--fidelity", fid, "--pretrain-site", site, "--notes", " ".join(notes) or "agent"]
    if fid in ("scale", "full"):
        cmd.append("--transport")  # evaluate on every site (MIMIC-IV, eICU-CRD, NWICU)
    return _exec(cmd, size)


def _exec(cmd, size):
    env = dict(os.environ, PYTORCH_MPS_HIGH_WATERMARK_RATIO="0.5", PYTORCH_MPS_LOW_WATERMARK_RATIO="0.4")
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                         start_new_session=True)
    try:
        out, err = p.communicate(timeout=TIMEOUT_H.get(size, 8) * 3600)
        timed_out = False
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, err = p.communicate()
        timed_out = True
    res = [x for x in out.splitlines() if x.startswith("== RESULT")]
    ok = bool(res) and p.returncode == 0 and not timed_out
    why = "TIMEOUT" if timed_out else ((err.strip().splitlines() or [f"exit {p.returncode}"])[-1][:300])
    return ok, (res[-1][:160] if ok else why), out, err, (time.time() - t0) / 60


def main():
    take_lock()
    log("runner started")
    me = os.path.abspath(__file__)
    mtime = os.path.getmtime(me)
    while True:
        if os.path.getmtime(me) != mtime:  # code changed: restart between jobs, never mid-run
            log("queue_runner.py changed -> re-exec")
            os.remove(LOCK)
            os.execv(sys.executable, [sys.executable, "-u", me])
        done = set(lines(DONE))
        todo = [l for l in lines(Q) if l and not l.startswith("#") and l not in done]
        if not todo:
            time.sleep(30)
            continue
        l = todo[0]
        att = json.load(open(ATT)) if os.path.exists(ATT) else {}
        n = att.get(l, 0) + 1
        att[l] = n
        json.dump(att, open(ATT, "w"), indent=0)
        ok, msg, out, err, mins = run_line(l)
        obj, size, budget, seed, fid = l.split()[:5]
        log(f"{obj} {size} {budget} s{seed} {fid} ({mins:.1f}m)" +
            (f": {msg}" if ok else f" [attempt {n}/{MAX_TRIES}]: FAILED {msg}"))
        if not ok:
            with open(os.path.join(ROOT, "logs", "queue_failures.log"), "a") as f:
                f.write(f"\n### {time.strftime('%m-%d %H:%M')} attempt {n}: {l}\n{out[-2000:]}\n{err[-4000:]}\n")
            if n < MAX_TRIES:
                time.sleep(min(120 * 2 ** (n - 1), 1800))  # 2, 4, 8, 16 min: ride out transient GPU memory pressure
                continue
            with open(FAILED, "a") as f:
                f.write(l + "\n")
        with open(DONE, "a") as f:
            f.write(l + "\n")


if __name__ == "__main__":
    main()
