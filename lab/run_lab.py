"""Run many limited containers of lab/service.py and save each run's real logs + readings.
    python lab/run_lab.py [runs_per_kind] [first_seed]   -> data/lab/<kind>_<seed>.log, added to data/lab/runs.json
    env: LAB_DIR (another output folder), LAB_PARALLEL (containers at once), LAB_PROFILE (orders | catalog)
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / os.environ.get("LAB_DIR", "lab")
OUT.mkdir(parents=True, exist_ok=True)
KINDS = ["healthy", "spike", "memory_leak", "cpu_overload", "slow_dependency", "crash"]
SECONDS, PARALLEL = 130, int(os.environ.get("LAB_PARALLEL", "8"))
PROFILE = os.environ.get("LAB_PROFILE", "orders")


def docker(*args, check=True):
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check)


def one(job):
    kind, seed = job
    name = f"lp-lab-{kind}-{seed}"
    docker("rm", "-f", name, check=False)
    docker("run", "-d", "--name", name, "--memory", "200m", "--memory-swap", "200m", "--cpus", "0.5", "--network", "none",
           "-e", "CPU_LIMIT=0.5", "-e", f"PROFILE={PROFILE}", "-v", f"{ROOT / 'lab' / 'service.py'}:/service.py:ro", "python:3.12-slim",
           "python", "-u", "/service.py", kind, str(seed), str(SECONDS))
    try:
        docker("wait", name)
        logs = docker("logs", name).stdout
        state = json.loads(docker("inspect", "-f", "{{json .State}}", name).stdout)
    finally:
        docker("rm", "-f", name, check=False)
    (OUT / f"{kind}_{seed}.log").write_text(logs, encoding="utf-8")
    return dict(kind=kind, seed=seed, file=f"{kind}_{seed}.log", exit_code=state["ExitCode"], oom_killed=state["OOMKilled"],
                service=2)                       # 2 = idle seconds carry no response time


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    first = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    jobs = [(k, s) for s in range(first, first + n) for k in KINDS]
    t0, runs = time.time(), []
    with ThreadPoolExecutor(PARALLEL) as pool:
        for r in pool.map(one, jobs):
            runs.append(r)
            if len(runs) % 12 == 0:
                print(f"{len(runs)}/{len(jobs)} runs, {time.time() - t0:.0f}s", flush=True)
    old = json.load(open(OUT / "runs.json")) if (OUT / "runs.json").exists() else []
    done = {r["file"] for r in runs}
    json.dump([r for r in old if r["file"] not in done] + runs, open(OUT / "runs.json", "w"), indent=1)
    print("done", len(runs), "runs")
