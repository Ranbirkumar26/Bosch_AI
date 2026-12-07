"""Test each LLM provider with one real call, then show the failover. Never prints keys.
    python agents/check_keys.py
"""
import os
import time
import urllib.error

import llm_client as L

SAMPLE = {"dataset": "openstack", "level": "window", "unit": "key-check", "score": .9, "agents": ["B"], "text": "RULES",
          "lines": [{"file": "a.log", "line": 1, "text": "ERROR Unexpected exception in API method: DBConnectionError timeout"}],
          "evidence": []}
ORDER = ["gemini", "openrouter", "groq", "ollama"]

L.load_env()
secrets = [v for k, v in os.environ.items() if k.endswith("_API_KEY") and v]
clean = lambda s: __import__("functools").reduce(lambda t, k: t.replace(k, "***"), secrets, s)
available = L.providers()
system, user, ids, _ = L.build_prompt(SAMPLE)
working = []
for name in ORDER:
    if name not in available:
        print(f"{name:10} NO KEY in .env")
        continue
    p, c, t0 = available[name], L.Client(chain=[name]), time.time()
    try:
        raw = c._post(p, system, user)
        ok = L.validate(raw, ids) is not None
        print(f"{name:10} {'OK' if ok else 'REPLIED but output rejected by validation'} {time.time() - t0:.1f}s")
        if ok:
            working.append(name)
        else:
            print("           ", clean(raw)[:200].replace("\n", " "))
    except urllib.error.HTTPError as e:
        print(f"{name:10} HTTP {e.code}: {clean(e.read().decode(errors='replace'))[:220]}".replace("\n", " "))
    except L.Transient as e:
        print(f"{name:10} transient failure (429/5xx/timeout/no network), retry-after={e.args[0]}")
    except Exception as e:
        print(f"{name:10} {type(e).__name__}: {clean(str(e))[:200]}")

print("\nfailover demo: break providers one by one (point them at a dead port)")
for k in range(len(ORDER) + 1):
    c = L.Client(base=0.2, deadline=8)
    for p in c.chain:
        if p.name in ORDER[:k]:
            p.url = "http://127.0.0.1:9/dead"
    r = c.explain({**SAMPLE, "unit": f"failover-{k}"})
    print(f"  broken: {ORDER[:k] or 'none'} -> answered by {r['source']}")
