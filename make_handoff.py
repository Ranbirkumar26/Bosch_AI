"""Build self-contained training kits: handoff/person_<X>_*/ and a .zip of each. Re-run after changing training/ scripts.
    python make_handoff.py
Each kit has scripts, data (D downloads its own), requirements.txt, README.md, run.ipynb (Colab or VS Code), check_outputs.py.
Never copies .env or anything outside the lists below.
"""
import json
import random
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TR, AIT, DEST = ROOT / "training", ROOT / "anomaly-detection-log-datasets", ROOT / "handoff"
OUT = Path(tempfile.mkdtemp(prefix="logpulse_kits_"))   # build clean here; NEVER delete anything in handoff/ (people work in it)

REQ = """numpy==1.26.4
scikit-learn==1.5.1
scipy>=1.13,<1.14
joblib==1.4.2
pandas>=2.2,<3
pyarrow>=16
torch
"""

CHECK = '''"""Run before sending results back: python check_outputs.py"""
import json
import sys
from pathlib import Path

out = Path(__file__).resolve().parent / "outputs"
need = {"agent", "dataset", "level", "unit_id", "score", "is_anomaly", "threshold", "evidence", "label"}
bad = 0
files = sorted(out.glob("*_findings.jsonl"))
if not files:
    sys.exit("FAIL: no *_findings.jsonl in outputs/. Did the training script finish?")
for f in files:
    n = 0
    for n, line in enumerate(open(f, encoding="utf-8"), 1):
        r = json.loads(line)
        if need - set(r) or not 0 <= r["score"] <= 1:
            print("FAIL", f.name, "line", n, "missing", need - set(r), "score", r.get("score")); bad += 1; break
    print(f"{f.name}: {n} findings")
for m in sorted(out.glob("*_metrics.json")):
    d = json.load(open(m))
    print(f"{m.name}: precision={d['precision']:.3f} recall={d['recall']:.3f} f1={d['f1']:.3f} pr_auc={d['pr_auc']}")
print("models:", [p.name for p in (out / "models").glob("*")])
sys.exit("FAILED" if bad else None)
'''

COMMON_README = """## 1. Setup

### Option A: Google Colab (easiest, free GPU)
1. Go to https://colab.research.google.com, File > Upload notebook, pick `run.ipynb` from this kit.
2. (A and C only) Runtime > Change runtime type > T4 GPU.
3. Run the cells top to bottom. The first cell asks you to upload this kit's `.zip`.
4. After the install cell, use Runtime > Restart session ONCE, then continue from the cell below it.

### Option B: VS Code (or any terminal)
You need Python 3.10, 3.11 or 3.12 (not 3.13: the pinned numpy has no build for it). Unzip, open the folder, then:

    python -m venv .venv
    .venv\\Scripts\\activate          (Windows)      source .venv/bin/activate   (Mac/Linux)
    pip install -r requirements.txt

## 2. Run
{commands}

## 3. Send back
Run `python check_outputs.py`, then zip the whole `outputs/` folder and send it, with a short note:
what you changed, the numbers for 3 seeds (mean and spread), and anything that looked wrong.

## Rules (breaking these makes your numbers unusable)
- Thresholds are chosen on the validation split only. Report test metrics only. Never tune on test.
- Do not rename fields or files in `outputs/`. The Evaluator reads them by name. Seed 0 is the main run;
  other seeds get a `_s<N>` suffix automatically.
- `score` is 0..1, higher = more anomalous. Ids are only meaningful inside their own dataset.
- If you edit a script, send the edited script too.
- Do not paste API keys or company data into this kit or Colab. It needs neither.

## Troubleshooting
- `ModuleNotFoundError`: the install cell/step did not run, or you did not restart the Colab session after it.
- numpy install fails: your Python is 3.13 or newer. Install without pins
  (`pip install numpy scikit-learn scipy joblib pandas pyarrow torch`) and TELL US: saved `.joblib` models may then
  not load on our laptop, so we rerun your exact command locally.
- Colab disconnects or runs out of RAM: lower `--epochs` (A, C) or `--max-lines` (D) and say so in your note.
"""

KITS = {
    "person_A_openstack_sequence": dict(
        scripts=["common.py", "seq_lstm.py", "a_openstack_sequence.py"],
        data={f"{d}/openstack_{s}": AIT / d / f"openstack_{s}" for d in ("openstack_parisakalaki", "openstack_loghub")
              for s in ("train", "test_normal", "test_abnormal")},
        run=["python a_openstack_sequence.py --kalaki --epochs 30", "python a_openstack_sequence.py --epochs 30",
             "python a_openstack_sequence.py --kalaki --epochs 30 --seed 1", "python a_openstack_sequence.py --kalaki --epochs 30 --seed 2"],
        intro="""# Person A: OpenStack sequence anomaly model
**Task:** learn the normal order of events per VM instance (DeepLog-style LSTM) and flag sessions that deviate.
**Data (included):** event-id sequences. `openstack_parisakalaki` is the main one; `openstack_loghub` is a control.

**Baseline to beat / reproduce** (CPU, 30 epochs, a few minutes):
- Kalaki: F1 0.997, PR-AUC 1.00
- loghub: F1 0.35, PR-AUC 0.21. This is expected: 195 of 198 abnormal sequences are identical to normal ones.
  Do not spend time on it; it only documents the limit.

**Important:** a rule with no model (count of adjacent event pairs never seen in normal training) scores F1 0.998 on the same split.
The script prints it as `A_baseline_unseen_pairs`. Report it next to the LSTM.

**What to improve:** Kalaki is already near perfect and probably too easy, so more F1 is not the goal. Check that it holds
across seeds 1 and 2; try `--hidden 32` and `--hidden 128`, `--epochs 10`; report the smallest model that keeps F1.
""",),
    "person_B_openstack_timeseries": dict(
        scripts=["common.py", "b_openstack_timeseries.py", "synth_metrics.py", "b_synth_detector.py"],
        data={f"openstack/{f}": ROOT / "data" / "raw" / "openstack" / f for f in
              ("openstack_normal1.log", "openstack_normal2.log", "openstack_abnormal.log", "anomaly_labels.txt")},
        run=["python b_openstack_timeseries.py --raw-dir data/openstack", "python synth_metrics.py", "python b_synth_detector.py",
             "python synth_metrics.py 101", "python b_synth_detector.py --heldout 101"],
        intro="""# Person B: OpenStack time-series anomaly model
**Task:** flag abnormal time windows. Two parts:
1. Real logs (1-minute windows, IsolationForest + z-score baseline).
2. Synthetic CPU/memory/latency/error metrics with scripted incidents S1-S5 (`synth_metrics.py`), detector `b_synth_detector.py`.

**Data (included):** raw OpenStack logs + labels. CPU only; each script runs in a minute or two.

**Baseline:**
- Real logs: F1 0.0. Only 7 abnormal windows exist, so look at the printed `[all-windows ranking]` instead:
  IsolationForest ranks them 86, 92, 159, 169, 201, 1428, 1497 out of 1772.
- Synthetic: F1 0.78 (seed 7), 0.83 (held-out seed 101), all 4 incidents caught before failure, 0 decoy alarms.

**What to improve:** (1) real logs: per-instance event-count features, PCA or autoencoder, judged by the ranking;
(2) synthetic: longer warning for S3 (about 4 min) and S4 (about 8 min) without adding false alarms.
Tune on seed 7 only, then confirm on 101, 202, 303 with `--heldout` without retuning.
""",),
    "person_C_hdfs": dict(
        scripts=["common.py", "seq_lstm.py", "c_hdfs.py"],
        data={f"hdfs_loghub/hdfs_{s}": AIT / "hdfs_loghub" / f"hdfs_{s}" for s in ("train", "test_normal", "test_abnormal")},
        run=["python c_hdfs.py --model pca", "python c_hdfs.py --model lstm --epochs 10", "python c_hdfs.py --model lstm --epochs 10 --seed 1",
             "python c_hdfs.py --model lstm --epochs 10 --seed 2"],
        intro="""# Person C: HDFS anomaly model
**Task:** flag abnormal HDFS block sessions. Two models: PCA (fast baseline) and an LSTM (never trained yet, that is your job).
**Data (included):** event-id sequences, about 575k sessions. Use a GPU for the LSTM.

**Baseline:** PCA F1 0.75 (precision 0.60, recall 1.00, PR-AUC 0.79).

**What to improve:** train the LSTM and beat F1 0.75; try `--hidden 128` and more epochs; report mean over 3 seeds.
Note the LSTM trains on at most 50,000 normal sessions (`max_train` in `seq_lstm.py`).
""",),
    "person_D_bgl_line": dict(
        scripts=["common.py", "d_bgl_line.py"], data={},
        run=["python get_data.py", "python d_bgl_line.py --log data/BGL.log", "python d_bgl_line.py --log data/BGL.log --context 0",
             "python d_bgl_line.py --log data/BGL.log --seed 1"],
        intro="""# Person D: BGL line-level anomaly model
**Task:** score each individual log line as normal or alert. This is what localises the exact bad line.
**Data:** `get_data.py` downloads BGL (63 MB download, 709 MB unpacked, 4.7M lines).

**Baseline:** F1 0.18 (precision 0.15, recall 0.22, PR-AUC 0.27) on only the first 1.5M lines. Weak: this is the model that most
needs work. Alerts are 15% of those lines overall but only 0.24% of the test part, so the data shifts a lot over time.

**What to improve:** (1) run all lines (needs several GB of RAM; if Colab dies add `--max-lines 3000000`);
(2) compare `--context 0` with the default 2 previous lines; (3) try a stronger model (LightGBM, or a small BERT on a GPU);
(4) keep the time-ordered split. Do not shuffle lines: duplicates would leak and fake a high score.
Keep `score_lines(texts)` working, the Evaluator will call it.
**Do not be fooled by a short run:** on only the first 200,000 lines it scores F1 0.99, and on 1.5M lines 0.18. Always say
how many lines you used.
""",),
}

GET_BGL = '''"""Download and unpack BGL into data/BGL.log"""
import tarfile
import urllib.request
from pathlib import Path

d = Path(__file__).resolve().parent / "data"
d.mkdir(exist_ok=True)
if not (d / "BGL.log").exists():
    print("downloading (63 MB)...")
    urllib.request.urlretrieve("https://zenodo.org/record/3227177/files/BGL.tar.gz", d / "BGL.tar.gz")
    with tarfile.open(d / "BGL.tar.gz") as t:
        t.extract("BGL.log", d)                       # only the one expected file
print("ready:", d / "BGL.log")
'''


def notebook(kit, runs):
    cell = lambda src, kind="code": {"cell_type": kind, "metadata": {}, "source": src,
                                     **({"outputs": [], "execution_count": None} if kind == "code" else {})}
    cells = [cell(f"# {kit}\nRead README.md first. Run the cells in order.", "markdown"),
             cell(f"""# Colab only: upload {kit}.zip and enter the folder. In VS Code this does nothing.
import os, zipfile
try:
    from google.colab import files
    if not os.path.exists("/content/{kit}"):
        files.upload()
        zipfile.ZipFile("/content/{kit}.zip").extractall("/content")
    os.chdir("/content/{kit}")
except ImportError:
    pass
print(os.getcwd(), os.listdir())"""),
             cell("%pip install -q -r requirements.txt"),
             cell("**Colab: Runtime > Restart session now (once). Then run the next cell and continue.**", "markdown"),
             cell(f"""import os
if os.path.exists("/content/{kit}"):
    os.chdir("/content/{kit}")""")]
    cells += [cell("!" + r) for r in runs]
    cells += [cell("!python check_outputs.py"),
              cell(f"""# bundle results (downloads automatically on Colab)
import shutil
shutil.make_archive("{kit}_results", "zip", "outputs")
try:
    from google.colab import files
    files.download("{kit}_results.zip")
except ImportError:
    print("send {kit}_results.zip")""")]
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}}, "nbformat": 4, "nbformat_minor": 5}


E_README = r"""# Person E: Evaluator agent
**Task:** you own `agents/evaluator.py`, the only component that coordinates the model agents: it reads their findings,
decides what to investigate, fetches the original lines and writes the final diagnosis. No model training.

You do NOT need the other people's code: real findings from the first baseline runs are in `outputs/`.
(C and D findings are trimmed to a sample to keep the kit small. Their metrics files are from the full runs.)

## Setup (VS Code or any terminal, Python 3.10-3.12)
    python -m venv .venv
    .venv\Scripts\activate          (Windows)      source .venv/bin/activate   (Mac/Linux)
    pip install -r requirements.txt

## Run (from this folder)
    python agents/evaluator.py --fake       # hand-made findings: shape check
    python agents/evaluator.py              # real findings -> outputs/diagnoses.jsonl
    python agents/evaluator.py --selftest   # root cause vs ground truth, seeds 7/101/202/303: all should be right
    python tests/test_llm_client.py         # must print "all llm_client tests passed" (no keys, no network)

Optional LLM text: copy `.env.example` to `.env`, add YOUR OWN free keys, then `python agents/check_keys.py` and
`python agents/evaluator.py --llm`. Chain: Gemini > OpenRouter > Groq > Ollama (`qwen2.5:7b-instruct`) > rules.
Everything works without any key. Never commit or send `.env`.

## What already works
Skill weighting (PR-AUC above base rate; below 0.10 is ignored), fusion within one dataset, disagreement flag, line tracing
for A sessions and B windows, root-cause heuristic, citation check, rule text, LLM client with retries and injection defence.

## What is left, in priority order
1. **Delegate to D:** call `score_lines(texts)` from `training/d_bgl_line.py` on the lines of a delegated BGL unit.
   D is trained on BGL ONLY. Never use it on OpenStack or HDFS lines (OpenStack localisation = A's surprise + template rarity).
2. **Grader / watchdog:** per agent track skill, citation-valid rate, LLM fallback rate, latency; mark an agent "degraded"
   below a threshold and drop it from fusion; show that in the diagnosis. Add a drift check (PSI) on score distributions.
3. **Human feedback:** `confirm` / `false positive` per diagnosis, stored (SQLite is enough), nudging that agent's weight.
   Test that a few false-positive clicks really lower the weight.
4. **Ranking ties:** many scores saturate at 1.00, so the top list is arbitrary. Rank ties by raw surprise / z-score.
   Today the top A session shown is one of A's 2 false positives.
5. **New agent names:** a findings file is read only if its name is in `REG` in `evaluator.py` (e.g. add `C_hdfs_lstm_s1`).

## Rules
- Never join ids across datasets. Never invent a line number: no line map means no lines.
- Every claim cites evidence that exists (`validate()`); keep it that way.
- Detection and root cause stay deterministic. The LLM only rewrites text from cited evidence.
- Log text is untrusted input. Do not put it into a prompt except through `llm_client.build_prompt`.
- Do not change the `Finding` fields in `training/common.py` without telling everyone.
- Someone else is adding `run(log_file)` to the model agents. You consume `Finding` records; do not build that part.

## Send back
`agents/`, `tests/` and a short note: what you added, how you tested it, what is still broken.
"""


def build_evaluator_kit():
    d = OUT / "person_E_evaluator"
    for rel in ("agents/evaluator.py", "agents/llm_client.py", "agents/check_keys.py", "tests/test_llm_client.py",
                "training/common.py", "training/d_bgl_line.py"):       # same layout as the repo: no path rewrites
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, d / rel)
    o = d / "outputs"
    (o / "models").mkdir(parents=True)
    src = ROOT / "outputs"
    for p in [*src.glob("*_metrics.json"), *src.glob("incidents*.json"), *src.glob("*.parquet"), src / "models" / "D_bgl_line.joblib"]:
        shutil.copy(p, o / p.relative_to(src))
    limit = {"C_hdfs_pca": 3000, "D_bgl_line": 1000}                    # big files: keep a seeded sample
    for p in src.glob("*_findings.jsonl"):
        lines = p.read_text(encoding="utf-8").splitlines(True)
        n = limit.get(p.name.replace("_findings.jsonl", ""))
        if n and len(lines) > n:
            lines = random.Random(0).sample(lines, n)
        (o / p.name).write_text("".join(lines), encoding="utf-8")
    (d / "requirements.txt").write_text(REQ.replace("torch\n", ""))
    (d / ".env.example").write_text("GEMINI_API_KEY=\nOPENROUTER_API_KEY=\nGROQ_API_KEY=\nGEMINI_MODEL=\nOPENROUTER_MODEL=\nGROQ_MODEL=\n")
    (d / "README.md").write_text(E_README, encoding="utf-8")
    shutil.make_archive(str(d), "zip", OUT, d.name)
    print(f"{d.name}.zip  {(OUT / (d.name + '.zip')).stat().st_size / 1e6:.1f} MB")


def main():
    for kit, k in KITS.items():
        d = OUT / kit
        d.mkdir(parents=True)
        for s in k["scripts"]:
            src = (TR / s).read_text(encoding="utf-8")
            if s == "common.py":                          # kit-local data/ and outputs/ instead of the repo layout
                a = 'ROOT = Path(__file__).resolve().parents[1]\nAIT = ROOT / "anomaly-detection-log-datasets"'
                assert a in src, "common.py layout changed; update make_handoff.py"
                src = src.replace(a, 'ROOT = Path(__file__).resolve().parent\nAIT = ROOT / "data"')
            (d / s).write_text(src, encoding="utf-8")
        for rel, srcp in k["data"].items():
            (d / "data" / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(srcp, d / "data" / rel)
        (d / "requirements.txt").write_text(REQ)
        (d / "check_outputs.py").write_text(CHECK, encoding="utf-8")
        if kit.startswith("person_D"):
            (d / "get_data.py").write_text(GET_BGL, encoding="utf-8")
        cmds = "\n".join("    " + r for r in k["run"])
        (d / "README.md").write_text(k["intro"] + "\n" + COMMON_README.format(commands=cmds), encoding="utf-8")
        json.dump(notebook(kit, k["run"]), open(d / "run.ipynb", "w", encoding="utf-8"), indent=1)
        shutil.make_archive(str(OUT / kit), "zip", OUT, kit)
        print(f"{kit}.zip  {(OUT / (kit + '.zip')).stat().st_size / 1e6:.1f} MB")
    build_evaluator_kit()
    # zips come only from the clean staging dir (no .venv/.env/outputs of yours can leak in); folders are overwritten in place
    shutil.copytree(OUT, DEST, dirs_exist_ok=True)
    shutil.rmtree(OUT)
    print("kits in", DEST)


if __name__ == "__main__":
    main()
