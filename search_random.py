"""Random objective search baseline at equal compute to the agent.

  python search_random.py --n 150 --size xs --budget 8M
Each trial samples a ComposedObjective (see autoresearch/objectives/random_search.py) and is
scored with the same `screen` fidelity the agent uses; logged to results/runs.tsv with
notes=random-search."""
import argparse, os, subprocess, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--size", default="xs")
ap.add_argument("--budget", default="8M")
a = ap.parse_args()
for k in range(a.start, a.start + a.n):
    cmd = [sys.executable, "-u", "run.py", "train", "--objective", f"random:{k}", "--size", a.size,
           "--budget", a.budget, "--fidelity", "screen", "--notes", "random-search"]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    res = [l for l in p.stdout.splitlines() if l.startswith("== RESULT")]
    print(f"random:{k}", res[-1] if res else "FAILED " + p.stderr[-800:], flush=True)
