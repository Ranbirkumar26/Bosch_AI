"""A tiny "orders" service run inside a memory- and CPU-limited container. It prints its own application logs (L lines) and,
once a second, REAL kernel readings of its container's memory and CPU (M lines, from cgroup files).
    python service.py <kind> <seed> <seconds>
kind: healthy | spike (harmless burst) | memory_leak | cpu_overload | slow_dependency | crash
Faults are started on purpose at a random time; what happens afterwards (queueing, OOM kill) is the real system behaviour.
"""
import os
import queue
import random
import subprocess
import sys
import threading
import time

KIND, SEED, SECONDS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rng = random.Random(SEED)
START = time.monotonic()
now = lambda: time.monotonic() - START
fault_at = rng.uniform(25, 55)
jobs, done, hold = queue.Queue(), [], []
busy = []                                       # arrival time of the request being worked on
# a second workload shape, never used for training: more, cheaper requests on a bigger memory footprint
PROFILE = os.environ.get("PROFILE", "orders")
RATE, COST_MS, BASE_MB = (14, 0.005, 60) if PROFILE == "catalog" else (6, 0.012, 0)
baseline = bytearray(os.urandom(1024)) * (BASE_MB * 1024)


def log(level, msg):
    print(f"L t={now():.1f} {level} orders-api {msg}", flush=True)


def work(n):
    x = 0
    for i in range(n):
        x += i * i
    return x


t0 = time.perf_counter()
work(300_000)
ITER = max(int(300_000 * COST_MS / (time.perf_counter() - t0)), 10_000)     # about COST_MS of CPU per request on this machine


def cg(name):
    with open(f"/sys/fs/cgroup/{name}") as f:
        return f.read()


def sampler():
    limit = int(cg("memory.max"))
    cpus = float(os.environ.get("CPU_LIMIT", "0.5"))
    usage = lambda: int(cg("cpu.stat").split()[1])
    last_u, last_t = usage(), now()
    while True:
        time.sleep(1)
        u, t = usage(), now()
        n = len(done)
        batch, done[:n] = done[:n], []
        # nothing finished: either the service is stuck (report how long the oldest request has waited) or it was simply
        # idle (no request arrived), which says nothing about response time
        waiting = busy[:1] or list(jobs.queue)[:1]
        lat = sum(batch) / len(batch) if batch else (t - waiting[0]) * 1000 if waiting else None
        print(f"M t={t:.1f} mem={100 * int(cg('memory.current')) / limit:.1f} cpu={100 * (u - last_u) / 1e6 / max(t - last_t, .1) / cpus:.1f}", flush=True)
        if lat is None:
            log("INFO", "handled 0 requests")
        else:
            log("INFO" if lat < 500 else "ERROR", f"handled {len(batch)} requests avg {lat:.0f} ms")
        last_u, last_t = u, t


def arrivals():
    while True:
        jobs.put(now())
        time.sleep(rng.expovariate(RATE))


def dependency_ms():
    base = rng.uniform(10, 30)
    if KIND == "slow_dependency" and now() > fault_at:
        base += (now() - fault_at) * ramp
    return base


def worker():
    while True:
        arrived = jobs.get()
        busy[:] = [arrived]
        work(ITER)
        d = dependency_ms()
        time.sleep(d / 1000)
        if d > 150 and rng.random() < .3:
            log("WARN", f"inventory dependency slow: {d:.0f} ms")
        if d > 400 and rng.random() < .3:
            log("ERROR", "inventory dependency timeout, retrying")
        done.append((now() - arrived) * 1000)
        busy.clear()


ramp = rng.uniform(8, 25)                       # slow_dependency: extra ms per second
leak = rng.uniform(4.0, 9.0)                    # memory_leak: MB per second
hog_ramp = rng.uniform(20, 45)                  # cpu_overload: seconds to reach full burn
HOG = ("import time,sys\nstart=time.time()\nwhile True:\n    duty=min((time.time()-start)/float(sys.argv[1]),1.0)\n"
       "    t=time.time()\n    while time.time()-t < 0.05*duty: pass\n    time.sleep(0.05*(1-duty))\n")

for f in (sampler, arrivals, worker):
    threading.Thread(target=f, daemon=True).start()
log("INFO", "service started")
hogs, spike_until, leaked = False, 0, 0
while now() < SECONDS:
    time.sleep(1)
    if KIND == "memory_leak" and now() > fault_at:
        hold.append(bytearray(os.urandom(1024)) * int(leak * 1024))
    if KIND == "cpu_overload" and now() > fault_at and not hogs:
        hogs = [subprocess.Popen([sys.executable, "-c", HOG, str(hog_ramp)]) for _ in range(7)]
    if KIND == "crash" and now() > fault_at:
        os._exit(3)
    if KIND == "spike":                          # harmless: memory taken and given back, a short CPU burst
        if rng.random() < .04 and now() > spike_until:
            spike_until = now() + rng.uniform(3, 6)
            hold.append(bytearray(os.urandom(1024)) * int(rng.uniform(40, 80) * 1024))
            log("INFO", "nightly report job started")
            work(ITER * 40)
        elif hold and now() > spike_until:
            hold.clear()
            log("INFO", "nightly report job finished")
log("INFO", "service stopping normally")
