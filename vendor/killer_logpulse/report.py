import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from .signals import PHASE_LABEL

RUN_COLOR = {"healthy_A": "#257de0", "healthy_B": "#00b894", "failure_run": "#f47230"}
RUN_NAME = {"healthy_A": "Healthy run A (train)", "healthy_B": "Healthy run B (unseen)", "failure_run": "Failure run (test)"}
CRIT = "#ec4647"
GREY = "#9aa3ad"
INK, INK2 = "#191919", "#5f6670"
FONT = "Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif"


def _style(fig, h=340, legend=True):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(family=FONT, size=13, color=INK), showlegend=legend,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=12)),
                      hoverlabel=dict(font=dict(family=FONT)))
    fig.update_xaxes(showgrid=False, linecolor="#d9dde2", tickfont=dict(color=INK2))
    fig.update_yaxes(gridcolor="#eef0f3", zeroline=False, tickfont=dict(color=INK2))
    return fig


def _div(fig):
    return pio.to_html(fig, include_plotlyjs=False, full_html=False, config={"displayModeBar": False, "responsive": True})


def fig_errors(st):
    df = st["df"]
    runs = ["healthy_A", "healthy_B", "failure_run"]
    e = df[df.level.isin(["ERROR", "CRITICAL"])].groupby("run").size().reindex(runs, fill_value=0)
    fig = go.Figure(go.Bar(x=[RUN_NAME[r] for r in runs], y=e.values, marker_color=[RUN_COLOR[r] for r in runs],
                           text=[f"{v} lines" for v in e.values], textposition="outside", width=0.5,
                           hovertemplate="%{x}<br>%{y} ERROR/CRITICAL lines<extra></extra>"))
    fig.update_yaxes(title_text="ERROR + CRITICAL lines")
    return _style(fig, 300, legend=False)


def fig_warnings(st):
    df, cat = st["df"], st["catalog"].set_index("template_id")
    w = df[df.level == "WARNING"].template_id.value_counts().head(4)
    short = [("Unknown base file", "Image cache: unknown base file"), ("synchronizing instance power", "Power state sync mismatch"),
             ("vcpu count", "vCPU count unavailable"), ("Identity response", "Keystone identity response"),
             ("token", "Token validation")]

    def nice(t):
        full = cat.at[t, "template"]
        return next((s for k, s in short if k in full), full[:40])
    labels = [nice(t) for t in w.index]
    fig = go.Figure(go.Bar(y=labels[::-1], x=w.values[::-1], orientation="h", marker_color="#257de0",
                           text=[f"{v:,}" for v in w.values[::-1]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}<br>%{x:,} warnings<extra></extra>"))
    fig.update_xaxes(title_text="warning lines, all runs (log scale)", type="log", range=[0, np.log10(w.max()) + 0.5])
    return _style(fig, 260, legend=False)


def fig_api(st):
    q = st["api_q"]
    role_run = {"train": "healthy_A", "holdout": "healthy_B", "test": "failure_run"}
    fig = go.Figure()
    for role in ["train", "holdout", "test"]:
        run = role_run[role]
        fig.add_trace(go.Bar(name=RUN_NAME[run], x=["p50", "p95", "p99"], y=[q.loc[role, k] for k in (0.5, 0.95, 0.99)],
                             marker_color=RUN_COLOR[run], hovertemplate=RUN_NAME[run] + "<br>%{x}: %{y:.3f} s<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    fig.update_yaxes(title_text="nova-api response time (s)")
    return _style(fig, 300)


def fig_phases(st):
    L, base = st["L"], st["base"]
    cols = ["claim_to_image", "image_to_boot", "boot_to_ready", "destroy", "stop_confirm"]
    healthy = L[L.role.isin(["train", "holdout"])][cols].median()
    failed = L[L.labeled_failure][cols].median()
    names = [PHASE_LABEL[c] for c in cols]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Healthy VMs (median of 1,868)", y=names[::-1], x=healthy.values[::-1], orientation="h",
                         marker_color="#257de0", hovertemplate="%{y}<br>healthy median %{x:.2f} s<extra></extra>"))
    fig.add_trace(go.Bar(name="Failed VMs (median of 4)", y=names[::-1], x=failed.values[::-1], orientation="h",
                         marker_color=CRIT, hovertemplate="%{y}<br>failed VMs median %{x:.2f} s<extra></extra>",
                         text=[f"{v:.1f} s" for v in failed.values[::-1]], textposition="outside", cliponaxis=False))
    fig.update_layout(barmode="group", bargap=0.3)
    fig.update_xaxes(title_text="seconds", range=[0, max(failed.max(), healthy.max()) * 1.22])
    return _style(fig, 330)


def fig_boot_scatter(st):
    L, limit, base = st["L"], st["limit"], st["base"]
    runs = ["healthy_A", "healthy_B", "failure_run"]
    fig = make_subplots(rows=3, cols=1, shared_yaxes=True, vertical_spacing=0.09,
                        subplot_titles=[RUN_NAME[r] for r in runs])
    for i, run in enumerate(runs, 1):
        x = L[L.run == run]
        norm = x[~x.labeled_failure]
        fig.add_trace(go.Scatter(x=norm["image"], y=norm["image_to_boot"], mode="markers", name=RUN_NAME[run],
                                 marker=dict(size=6, color=RUN_COLOR[run], opacity=0.75),
                                 customdata=np.stack([norm.index.str[:8]], axis=-1),
                                 hovertemplate="VM %{customdata[0]}<br>%{x|%H:%M:%S}<br>boot phase %{y:.1f} s<extra></extra>"), row=i, col=1)
        bad = x[x.labeled_failure]
        if len(bad):
            fig.add_trace(go.Scatter(x=bad["image"], y=bad["image_to_boot"], mode="markers+text", name="Labelled failure",
                                     marker=dict(size=12, color=CRIT, symbol="diamond", line=dict(color="white", width=2)),
                                     text=[f"{i[:8]}  {v:.0f} s" for i, v in zip(bad.index, bad["image_to_boot"])],
                                     textposition="middle right", textfont=dict(size=11, color=INK),
                                     hovertemplate="LABELLED FAILURE<br>%{x|%H:%M:%S}<br>boot phase %{y:.1f} s<extra></extra>"), row=i, col=1)
        fig.add_hline(y=limit, line=dict(color=CRIT, width=1.5, dash="dash"), row=i, col=1)
        fig.add_hline(y=base["image_to_boot"]["median"], line=dict(color=GREY, width=1, dash="dot"), row=i, col=1)
    fig.add_annotation(text=f"alert limit {limit:.1f} s", xref="paper", yref="y", x=1, y=limit, xanchor="right", yanchor="bottom",
                       showarrow=False, font=dict(size=11, color=CRIT))
    fig.update_yaxes(title_text="boot phase (s)", range=[10, 48])
    fig.update_annotations(font=dict(size=12, color=INK2))
    _style(fig, 660)
    fig.update_layout(margin=dict(t=60), legend=dict(y=1.06))
    return fig


def fig_watchdog(st):
    L, limit = st["L"], st["limit"]
    t = L[L.role == "test"].sort_values("image")
    windows = [("21:05", "21:11"), ("21:41", "21:49")]
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Burst 1 (21:05 to 21:11)", "Burst 2 (21:41 to 21:49)"], horizontal_spacing=0.08)
    day = t["image"].dt.normalize().iloc[0]
    for c, (a, b) in enumerate(windows, 1):
        w = t[(t.image >= day + pd.Timedelta(a + ":00")) & (t.image <= day + pd.Timedelta(b + ":00"))]
        for k, (inst, r) in enumerate(w.iterrows()):
            slow = r["image_to_boot"] > limit
            color = CRIT if slow else "#b9c2cc"
            lbl = ("FAILED " if r["labeled_failure"] else ("slow " if slow else "")) + inst[:8]
            fig.add_trace(go.Scatter(x=[r["image"], r["vm_started"]], y=[lbl, lbl], mode="lines",
                                     line=dict(color=color, width=9), showlegend=False,
                                     hovertemplate=f"VM {inst[:8]}<br>boot phase {r['image_to_boot']:.1f} s<extra></extra>"), row=1, col=c)
            if slow:
                at = r["image"] + pd.Timedelta(seconds=limit)
                fig.add_trace(go.Scatter(x=[at], y=[lbl], mode="markers", showlegend=False,
                                         marker=dict(symbol="triangle-down", size=13, color=INK, line=dict(color="white", width=1)),
                                         hovertemplate=f"watchdog alert at %{{x|%H:%M:%S}}<br>{(r['vm_started'] - at).total_seconds():.0f} s before boot finished<extra></extra>"),
                              row=1, col=c)
        fig.update_yaxes(autorange="reversed", row=1, col=c, tickfont=dict(size=10))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Watchdog alert", marker=dict(symbol="triangle-down", size=12, color=INK)))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="Slow boot phase", line=dict(color=CRIT, width=9)))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="Normal boot phase", line=dict(color="#b9c2cc", width=9)))
    fig.update_xaxes(tickformat="%H:%M")
    fig.update_annotations(font=dict(size=12, color=INK2))
    _style(fig, 430)
    fig.update_layout(margin=dict(t=70), legend=dict(y=1.12))
    return fig


def fig_discovery(st):
    R = st["discovery"].head(8).iloc[::-1]
    names = [f"{PHASE_LABEL.get(s, s)} ({lvl})" for s, lvl in zip(R.signal, R.level)]
    fig = go.Figure(go.Bar(y=names, x=R["surprise"], orientation="h",
                           marker_color=[CRIT if v > 2 else "#b9c2cc" for v in R["surprise"]],
                           text=[f"{v:.1f}x" for v in R["surprise"]], textposition="outside", cliponaxis=False,
                           customdata=np.stack([R.test_max_z, R.holdout_max_z], axis=-1),
                           hovertemplate="%{y}<br>failure run max %{customdata[0]} robust dev.<br>worst healthy %{customdata[1]}<extra></extra>"))
    fig.add_vline(x=1, line=dict(color=GREY, dash="dot"))
    fig.update_xaxes(title_text="failure run max / unseen healthy max (log scale)", type="log",
                     range=[np.log10(0.5), np.log10(R["surprise"].max() * 2.2)])
    return _style(fig, 330, legend=False)


def fig_hdfs_spikes(st):
    multi = st.get("multi")
    if not multi:
        return None
    hdfs_f = next((f for f in multi["frames"] if f["dataset"].iloc[0] == "HDFS"), None)
    if hdfs_f is None:
        return None
    h = hdfs_f.copy()
    h["hour"] = h["ts"].dt.floor("h")
    g = h.groupby("hour").agg(
        warns=("level", lambda s: int((s == "WARN").sum())),
        served=("content", lambda s: int(s.str.contains("Served block", regex=False).sum())),
        deletes=("content", lambda s: int(s.str.contains(r"Deleting block|invalidSet", regex=True).sum())),
    ).reset_index()
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Served block (INFO)", x=g["hour"], y=g["served"], marker_color="#b9c2cc"))
    fig.add_trace(go.Bar(name="Serving exception (WARN)", x=g["hour"], y=g["warns"], marker_color=CRIT))
    fig.add_trace(go.Scatter(name="Block delete / invalidSet", x=g["hour"], y=g["deletes"], mode="lines+markers",
                             line=dict(color="#257de0", width=2), yaxis="y2"))
    fig.update_layout(barmode="stack", yaxis=dict(title="Serving ops / hr"),
                      yaxis2=dict(title="Delete ops / hr", overlaying="y", side="right", showgrid=False))
    return _style(fig, 320)


def fig_bgl_alerts(st):
    multi = st.get("multi")
    if not multi:
        return None
    bgl_p = next((p for p in multi["profiles"] if p["dataset"] == "BGL"), None)
    if not bgl_p or "alerts_by_level" not in bgl_p:
        return None
    lv = sorted(bgl_p["alerts_by_level"].items(), key=lambda kv: -kv[1]["lines"])
    names = [k for k, _ in lv]
    alerts = [v["alerts"] for _, v in lv]
    other = [v["lines"] - v["alerts"] for _, v in lv]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Not an alert", x=names, y=other, marker_color="#b9c2cc"))
    fig.add_trace(go.Bar(name="Labelled RAS alert", x=names, y=alerts, marker_color=CRIT))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text="BGL log lines")
    return _style(fig, 320)


CSS = """
:root{--ink:#191919;--ink2:#5f6670;--line:#e4e7eb;--bg:#f6f7f9;--card:#fff;--crit:#ec4647;--blue:#257de0;--good:#008a17}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;line-height:1.5}
.wrap{max-width:1180px;margin:0 auto;padding:28px 22px 60px}
header{display:flex;justify-content:space-between;align-items:flex-end;gap:20px;border-bottom:1px solid var(--line);padding-bottom:18px;margin-bottom:22px}
h1{font-size:30px;margin:0;letter-spacing:-.02em}h1 span{color:var(--crit)}
.sub{color:var(--ink2);margin-top:4px}.tag{font-size:12px;color:var(--ink2);text-align:right}
h2{font-size:20px;margin:34px 0 6px;letter-spacing:-.01em}h2 small{color:var(--ink2);font-weight:500;font-size:13px;margin-left:8px}
.lede{color:var(--ink2);margin:0 0 14px;max-width:900px}
.kpis{display:grid;grid-template-columns:repeat(6,1fr);gap:12px}.kpi{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}
.kpi b{display:block;font-size:26px;letter-spacing:-.02em}.kpi span{font-size:12.5px;color:var(--ink2)}.kpi.good b{color:var(--good)}.kpi.crit b{color:var(--crit)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.grid2>*,.grid3>*{min-width:0}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px}
.card h3{margin:0 0 4px;font-size:15.5px}.card p{margin:4px 0 8px;color:var(--ink2);font-size:14px}
.find{border-left:4px solid var(--blue)}.find.anom{border-left-color:var(--crit)}.find.warn{border-left-color:#f2a600}.find.val{border-left-color:var(--good)}
.fid{font-size:11.5px;font-weight:700;color:var(--ink2);letter-spacing:.06em;text-transform:uppercase}
.ev{display:inline-block;font-size:11.5px;font-family:ui-monospace,Menlo,Consolas,monospace;background:#eef3fb;color:#1d5fae;border-radius:6px;padding:1px 6px;margin:0 3px 3px 0}
table{width:100%;border-collapse:collapse;font-size:13.5px}th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;color:var(--ink2);font-weight:600;text-transform:uppercase;letter-spacing:.04em}
tr.ours td{background:#f2fbf4}td.num{font-variant-numeric:tabular-nums;text-align:right}th.num{text-align:right}
.log{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:11.8px;background:#0f1720;color:#d7dde4;border-radius:8px;padding:10px 12px;overflow-x:auto;white-space:pre;line-height:1.55}
.log .ref{color:#7fb2ff}.log .hl{color:#ffb4a8}
ul.sum{margin:6px 0 0;padding-left:20px}ul.sum li{margin:6px 0}
.pill{display:inline-block;font-size:12px;border-radius:999px;padding:2px 9px;background:#eef0f3;color:var(--ink2);margin-right:6px}
.trace td:nth-child(1){width:34px;color:var(--ink2)}.trace td:nth-child(2){font-family:ui-monospace,Menlo,monospace;font-size:12px;width:190px}
.dec{color:#1d5fae;font-size:12.5px}
footer{margin-top:40px;color:var(--ink2);font-size:12.5px;border-top:1px solid var(--line);padding-top:14px}
@media(max-width:900px){.kpis{grid-template-columns:repeat(3,1fr)}.grid2,.grid3{grid-template-columns:1fr}}
"""


def _ev_chips(ids):
    return "".join(f'<span class="ev">{html.escape(i)}</span>' for i in ids)


def _loglines(lines, hl=("Creating image", "VM Started")):
    import re
    out = []
    for ln in lines:
        msg = re.sub(r"\[instance: [0-9a-f-]{36}\] ", "", ln["text"])
        txt = html.escape(f"{ln['ts'][11:23]} {ln['service']:<13} {ln['level']:<5} {msg}")
        if any(h in ln["text"] for h in hl):
            txt = f'<span class="hl">{txt}</span>'
        out.append(f'<span class="ref">{html.escape(ln["ref"]):<34}</span> {txt}')
    return "\n".join(out)


EXTRA_CSS = """details{margin-top:12px}details summary{cursor:pointer;font-weight:600;padding:6px 0}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}.raw{white-space:pre-wrap;word-break:break-all}"""


def _table(head, rows, num=()):
    h = "".join(f"<th class='num'>{html.escape(c)}</th>" if c in num else f"<th>{html.escape(c)}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td class='num'>{html.escape(str(v))}</td>" if c in num else f"<td>{html.escape(str(v))}</td>"
                                 for c, v in zip(head, r)) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{b}</table>"


def _raw_line(raw_dir, ref):
    import itertools
    fname, n = ref.rsplit(":", 1)
    with open(Path(raw_dir) / fname, errors="replace") as fh:
        return next(itertools.islice(fh, int(n) - 1, None)).rstrip("\n")


def build_report(agent, path, plotly_cdn=False, profiles=None, model_board=None):
    import re
    from .ingest import LINE_RE, RUNS
    from .signals import MILESTONES, PHASES
    st, F, E = agent.state, {f["id"]: f for f in agent.findings}, agent.evidence
    df, L, board, prof = st["df"], st["L"], st["board"], st["profile"]
    W, B = st["watchdog"], st["bursts"]
    wt = W[(W.role == "test") & W.labeled_failure]
    warn_s = [w for ws in B[B.role == "test"].warning_before_next_s for w in ws]
    ours = board.iloc[-1]
    n_lines = len(df)
    m = re.search(r"(\d+) unparsable", agent.trace[0]["observation"])
    n_bad = int(m.group(1)) if m else 0
    order = ["healthy_A", "healthy_B", "failure_run"]
    name = {"healthy_A": "healthy A", "healthy_B": "healthy B", "failure_run": "failure run"}
    esc = html.escape

    kpis = [("", f"{n_lines:,}", f"log lines parsed ({100 * n_lines / (n_lines + n_bad):.3f}%)"),
            ("", f"{len(st['catalog'])}", "event templates"),
            ("", f"{len(L):,}", "VM lifecycles rebuilt"),
            ("good", f"{int(ours.tp)}/4", "labelled failures caught"),
            ("good", f"{int(ours.holdout_false_alarms)}", f"false alarms on {prof['hours_by_run']['healthy_B']:.1f} h of unseen healthy logs"),
            ("crit", f"{max(warn_s) / 60:.1f} min", "warning before the next failing VM")]
    kpi_html = "".join(f'<div class="kpi {c}"><b>{v}</b><span>{t}</span></div>' for c, v, t in kpis)

    files = {run: f for f, (run, _) in RUNS.items()}
    use = {"healthy_A": "train: learn normal", "healthy_B": "holdout: count false alarms", "failure_run": "test: scoring only"}
    runs_tbl = _table(["Run", "File", "Lines", "Hours", "VMs", "Used for"],
                      [[name[r], files[r], f"{(df.run == r).sum():,}", f"{prof['hours_by_run'][r]:.1f}", f"{(L.run == r).sum():,}", use[r]] for r in order],
                      num=("Lines", "Hours", "VMs"))
    ex = df[(df.run == "healthy_A") & df.content.str.contains("Creating image", regex=False)].iloc[0]
    raw = _raw_line(agent.raw_dir, ex.ref)
    g = LINE_RE.match(raw).groupdict()
    fields_tbl = _table(["Field", "In this line", "What we take from it"], [
        ["Logrecord", g["logrecord"], "service name"],
        ["Date, Time", f"{g['date']} {g['time']}", "timestamp, to the millisecond"],
        ["Pid, Level, Component", f"{g['pid']}, {g['level']}, {g['component']}", "process, severity, module"],
        ["ADDR", f"[{(g['addr'] or '')[:44]}...]", f"request ID, on {prof['pct_with_request_id']}% of lines"],
        ["Content", g["content"][-60:], f"message, with the instance ID on {prof['pct_with_instance_id']}% of lines"]])

    svc = df.groupby("service").agg(lines=("ref", "size"), comps=("component", "nunique"), pids=("pid", "nunique"),
                                    req=("request_id", lambda s: 100 * s.notna().mean()),
                                    inst=("instance_id", lambda s: 100 * s.notna().mean())).sort_values("lines", ascending=False)
    role = {"nova-compute": "builds, boots and deletes VMs; reports host resources",
            "nova-api": "REST API, and metadata for booting VMs", "nova-scheduler": "periodic host sync only"}
    svc_tbl = _table(["Service", "Lines", "Share", "Components", "Processes", "Request ID", "Instance ID", "Role"],
                     [[r.Index, f"{int(r.lines):,}", f"{100 * r.lines / n_lines:.1f}%", int(r.comps), int(r.pids), f"{r.req:.1f}%", f"{r.inst:.1f}%",
                       role.get(r.Index, "")] for r in svc.itertuples()], num=("Lines", "Share", "Components", "Processes", "Request ID", "Instance ID"))
    lv = df.pivot_table(index="level", columns="run", values="ref", aggfunc="size", fill_value=0)
    lv_tbl = _table(["Level"] + [name[r] for r in order],
                    [[lvl] + [f"{lv.loc[lvl, r]:,}" for r in order] for lvl in ["INFO", "WARNING", "ERROR", "CRITICAL"] if lvl in lv.index],
                    num=[name[r] for r in order])
    cat = st["catalog"]
    top5 = 100 * cat["count"].head(5).sum() / n_lines
    tpl_tbl = _table(["ID", "Lines", "Service", "Level", "Template"],
                     [[r.template_id, f"{r.count:,}", r.services, r.levels, r.template[:95]] for r in cat.head(8).itertuples()], num=("Lines",))

    api, res = st["api"], st["res"]
    a_rt = api[api.run == "healthy_A"].rt
    took_n = int(df.content.str.contains(r"Took [\d.]+ seconds to", regex=True).sum())
    tr = L[L.role == "train"]
    met_tbl = _table(["Metric", "Parsed from", "Count", "Normal (healthy A)"], [
        ["API response time", "status: N len: N time: <seconds>", f"{len(api):,} requests", f"p50 {a_rt.median():.3f} s, p99 {a_rt.quantile(.99):.3f} s"],
        ["Host RAM and vCPU", "Final resource view: used_ram=... used_vcpus=...", f"{len(res):,} snapshots",
         f"RAM at most {res.ram_pct.max():.2f}%, vCPU at most {res.vcpu_pct.max():.2f}%, in every run"],
        ["VM spawn, build and destroy times", "Took N seconds to spawn / build / destroy", f"{took_n:,} lines",
         f"spawn median {tr.took_spawn.median():.2f} s, p99 {tr.took_spawn.quantile(.99):.2f} s"],
        ["VM phase timings", "lines stitched by instance ID", f"{len(L):,} VMs", "phase table below"]])
    ms = dict(MILESTONES)
    ph_tbl = _table(["Phase", "From", "To", "Median", "p99"],
                    [[lab + (" (client decides, not used)" if col == "ready_to_delete" else ""), ms[a], ms[b],
                      f"{tr[col].median():.2f} s", f"{tr[col].quantile(.99):.2f} s"] for a, b, col, lab in PHASES], num=("Median", "p99"))

    def finding(fid):
        f = F[fid]
        return (f'<div class="card find"><div class="fid">{fid}</div><h3>{esc(f["title"])}</h3>'
                f'<p>{esc(f["statement"])}</p>{_ev_chips(f["evidence"])}</div>')

    cards = []
    for eid in F["F5"]["evidence"]:
        e = E[eid]
        cards.append(f'<div class="card"><div class="fid">{eid}</div><h3>{esc(e["title"])}</h3>'
                     f'<p>{e["slower_x"]}x slower than healthy ({e["robust_z"]} robust deviations). Other phases normal: '
                     f'{", ".join(f"{k} {v} s" for k, v in e["other_phases_s"].items())}.</p>'
                     f'<div class="log">{_loglines(e["lines"])}</div></div>')

    rows = []
    for r in board.itertuples():
        rows.append(f'<tr class="{"ours" if r.detector.startswith("LogPulse") else ""}"><td><b>{esc(r.detector)}</b><br>'
                    f'<span style="color:#5f6670;font-size:12.5px">{esc(r.how)}</span></td>'
                    f'<td class="num">{r.tp}/4</td><td class="num">{r.fp}</td><td class="num">{r.precision:.2f}</td><td class="num">{r.recall:.2f}</td>'
                    f'<td class="num">{r.holdout_false_alarms}</td><td class="num">{r.false_alarms_per_day}</td></tr>')
    board_html = ("<table><tr><th>Detector</th><th class='num'>Caught</th><th class='num'>Wrong flags</th><th class='num'>Precision</th>"
                  "<th class='num'>Recall</th><th class='num'>False alarms, unseen healthy run</th><th class='num'>Per day</th></tr>" + "".join(rows) + "</table>")

    trace_rows = "".join(
        f'<tr><td>{t["step"]}</td><td>{esc(t["tool"])}</td><td><b>{esc(t["why"])}</b><br>{esc(t["observation"])}'
        + (f'<br><span class="dec">{esc(t["decision"])}</span>' if t.get("decision") else "") + "</td></tr>" for t in agent.trace)
    lead_rows = "".join(
        f"<tr><td>{r.instance_id[:8]}</td><td>{pd.Timestamp(r.alert_ts):%H:%M:%S}</td><td class='num'>{r.phase_seconds:.1f} s</td>"
        f"<td class='num'>{r.lead_vs_boot_s:.0f} s</td><td class='num'>{r.lead_vs_spawn_report_s:.0f} s</td></tr>" for r in wt.itertuples())
    summary = "".join(f"<li>{esc(s)}</li>" for s in agent.summary)
    burst_rows = "".join(
        f"<tr><td>{r.instance_id[:8]}</td><td>{pd.Timestamp(r.alert_ts):%H:%M:%S}</td><td class='num'>{r.followed_by}</td>"
        f"<td>{', '.join(f'{w:.0f} s' for w in r.warning_before_next_s) or 'none'}</td></tr>" for r in B[B.role == "test"].itertuples())

    unl = L[(L.role == "test") & (L.image_to_boot > st["limit"]) & ~L.labeled_failure]
    unl_note = ""
    if len(unl):
        u = unl.iloc[0]
        unl_note = (f"One extra VM ({unl.index[0][:8]}, boot phase {u.image_to_boot:.1f} s) is not in the label file. It booted at "
                    f"{u.image:%H:%M:%S}, inside the same burst as two labelled failures. We still count it as a false positive.")

    more = ""
    if profiles:
        def lv_txt(d):
            return ", ".join(f"{k} {v:,}" for k, v in d.items())
        os_levels = df.level.value_counts().to_dict()
        side = [["OpenStack", f"{n_lines:,} of {n_lines + n_bad:,}", len(cat), lv_txt(os_levels),
                 f"instance ID ({prof['pct_with_instance_id']}%) / host", "4 failed VMs"]]
        for p in profiles:
            side.append([p["dataset"], f"{p['parsed']:,} of {p['lines']:,}", p["templates"], lv_txt(p["levels"]),
                         f"{p['entity_key']} ({p['entity_coverage_pct']:.0f}%) / {p.get('group_entity_key', '')}",
                         f"{p['alerts']} alert lines" if "alerts" in p else "unlabelled (80 WARN exceptions)"])

        mrows = [[b["dataset"], b["entity"], f"{b['learned_on']} / {b['scored_on']}", b["flagged"], b["caught"],
                  "" if b["false_alarms"] is None else b["false_alarms"],
                  "" if b.get("holdout_false_alarms") is None or b["holdout_false_alarms"] != b["holdout_false_alarms"] else int(b["holdout_false_alarms"]),
                  b.get("precision") or "", b.get("signal_driver", "")] for b in (model_board or [])]
        mtab = (f"<h3>Unified LogPulseModel across all 3 datasets</h3>"
                f"<p>One label-free model learns per-entity step timing gates, 5-token structural event families, and windowed elevated-event spike limits "
                f"from baseline data, then scores unseen data across OpenStack, BGL, and HDFS.</p>"
                + _table(["Dataset", "Entity / Group", "Learn / score", "Flagged", "Caught / Detected", "False alarms", "False alarms (healthy B)", "Precision", "Primary signal"],
                         mrows, num=("Flagged", "False alarms", "Precision"))) if model_board else ""

        multi = st.get("multi", {})
        dm_rows = [[m["dataset"], m["metric"], f"{m['count']:,}", m["summary"]] for m in multi.get("all_metrics_rows", [])]
        dm_tbl = _table(["Dataset", "Hidden Metric", "Count", "Observed Distribution / Finding"], dm_rows, num=("Count",)) if dm_rows else ""

        ew_rows = [[e["dataset"], e["signal"], e["events"], f"{e['followed_count']} ({e['followed_pct']}%)",
                    e["multi_event_bursts"], f"{e['lead_min_s']} / {e['lead_median_s']} / {e['lead_max_s']} s"]
                   for e in multi.get("all_early_warnings", [])]
        ew_tbl = _table(["Dataset", "Early Warning Signal", "Events", "Followed <= 10 min", "Bursts", "Lead time (min/med/max)"],
                        ew_rows, num=("Events", "Bursts")) if ew_rows else ""

        corr_rows = [[c["dataset"], f"{c['template_a']} <-> {c['template_b']}", f"{c['pearson_r']:+.3f}",
                      "Yes" if c["involves_error_or_warn"] else "No", c["desc_a"], c["desc_b"]]
                     for c in multi.get("all_corrs", [])[:12]]
        corr_tbl = _table(["Dataset", "Template Pair", "Pearson r", "Err/Warn", "Event A", "Event B"],
                          corr_rows, num=("Pearson r",)) if corr_rows else ""

        cas_rows = [[c["dataset"], f"{c['from_template']} -> {c['to_template']}", c["occurrences"],
                     c["same_group_count"], f"{c['median_gap_s']} s", c["sample_ref"]]
                    for c in multi.get("all_cascades", [])[:8]]
        cas_tbl = _table(["Dataset", "Sequential Cascade", "Count", "Same Group", "Median Gap", "Sample Ref"],
                         cas_rows, num=("Count", "Same Group")) if cas_rows else ""

        special_items = []
        os_sp = multi.get("openstack_correlations", {}).get("special_patterns", [])
        for sp in os_sp:
            special_items.append(f"<li><b>OpenStack — {esc(sp['pattern'])}:</b> {esc(sp['detail'])}</li>")
        for p in profiles:
            for sp in p.get("correlations", {}).get("special_patterns", []):
                special_items.append(f"<li><b>{esc(p['dataset'])} — {esc(sp['pattern'])}:</b> {esc(sp['detail'])}</li>")

        f_hdfs = fig_hdfs_spikes(st)
        f_bgl = fig_bgl_alerts(st)
        charts_html = ""
        if f_bgl and f_hdfs:
            charts_html = (f"<div class='grid2' style='margin-top:14px'>"
                           f"<div class='card'><div class='fid'>BGL: severity level vs labelled RAS alerts (F9)</div>{_div(f_bgl)}</div>"
                           f"<div class='card'><div class='fid'>HDFS: read-serving WARN bursts vs GC deletion waves (F10)</div>{_div(f_hdfs)}</div>"
                           f"</div>")

        more = (
            f"<h2>7. Unified analysis across OpenStack, BGL and HDFS</h2>"
            f"<div class='card'>{_table(['Dataset', 'Lines parsed', 'Templates', 'Levels', 'Join keys (coverage)', 'Labels'], side, num=('Templates',))}"
            f"{mtab}</div>"
            f"{charts_html}"
            f"<div class='card' style='margin-top:14px'><h3>Hidden metrics extracted from BGL &amp; HDFS messages</h3>{dm_tbl}"
            f"<h3 style='margin-top:16px'>Early warning burst follow-through (BGL &amp; HDFS)</h3>{ew_tbl}</div>"
            f"<h2>8. Error patterns &amp; correlations across all three datasets</h2>"
            f"<div class='card'>{finding('F8') if 'F8' in F else ''}"
            f"<h3>Root-cause error patterns discovered</h3><ul>{''.join(special_items)}</ul>"
            f"<h3>Top cross-template correlations (hourly Pearson r)</h3>{corr_tbl}"
            f"<h3 style='margin-top:16px'>Sequential elevated-event cascades</h3>{cas_tbl}"
            f"<p style='margin-top:10px'>All tables are queryable via SQL in <code>out/logpulse.duckdb</code>: "
            f"<code>more_logs</code>, <code>model_board</code>, <code>model_alerts</code>, <code>dataset_metrics</code>, "
            f"<code>error_correlations</code>, <code>error_cascades</code>, <code>early_warnings</code>.</p></div>"
        )

    body = f"""
<div class="wrap">
<header><div><h1>LogPulse: Day 1 log analysis</h1>
<div class="sub">loghub OpenStack: {n_lines:,} lines, {df.service.nunique()} services, 3 runs, {len(L):,} VMs, 4 labelled failures. Built by <code>python run_day1.py</code>.</div></div></header>
<div class="kpis">{kpi_html}</div>

<h2>1. Data and log format</h2>
<div class="card">{runs_tbl}
<p>Labels are read only when scoring. Nothing is fitted or tuned on the failure run.</p>
<p>Line format: <code>&lt;Logrecord&gt; &lt;Date&gt; &lt;Time&gt; &lt;Pid&gt; &lt;Level&gt; &lt;Component&gt; [&lt;ADDR&gt;] &lt;Content&gt;</code>. Example, <code>{esc(ex.ref)}</code>:</p>
<div class="log raw">{esc(raw)}</div>
{fields_tbl}
<p>{n_bad} lines do not parse: each is the empty last line of an error traceback. Every parsed row keeps its <code>file:line</code>,
so every number on this page can be traced to raw lines. One VM's lines carry several request IDs but one instance ID, so VMs are rebuilt by instance ID.</p></div>

<h2>2. Services, events and metrics</h2>
<div class="card"><h3>Services</h3>{svc_tbl}<p>One compute host, one VM size (2,048 MB, 20 GB, 1 vCPU), a new VM about every 42 s.</p></div>
<div class="card" style="margin-top:12px"><h3>Log levels by run</h3>{lv_tbl}</div>
<div class="card" style="margin-top:12px"><h3>Event templates (Drain3): {len(cat)} in total, the top 5 cover {top5:.0f}% of lines</h3>{tpl_tbl}</div>
<div class="card" style="margin-top:12px"><h3>Metrics found inside the messages</h3>{met_tbl}</div>
<div class="card" style="margin-top:12px"><h3>VM lifecycle phases, healthy A ({len(tr)} VMs)</h3>{ph_tbl}</div>

<h2>3. What the data shows</h2>
<div class="grid2">
<div>{finding("F1")}<div class="card" style="margin-top:12px"><div class="fid">ERROR and CRITICAL lines per run</div>{_div(fig_errors(st))}</div></div>
<div>{finding("F2")}<div class="card" style="margin-top:12px"><div class="fid">Top warning templates (log scale)</div>{_div(fig_warnings(st))}</div></div>
<div>{finding("F3")}<div class="card" style="margin-top:12px"><div class="fid">nova-api response time by run</div>{_div(fig_api(st))}</div></div>
<div>{finding("F4")}<div class="card" style="margin-top:12px"><div class="fid">Phase timings, healthy and failed VMs</div>{_div(fig_phases(st))}</div></div>
</div>

<h2>4. The failure</h2>
<p class="lede">{esc(F["F5"]["statement"])}</p>
<div class="card"><div class="fid">Boot phase (Creating image to VM Started) for every VM. Dashed: alert limit. Dotted: healthy median.</div>{_div(fig_boot_scatter(st))}</div>
<p class="lede" style="margin-top:12px">{esc(unl_note)}</p>
<div class="grid2">{"".join(cards)}</div>

<h2>5. Early warning</h2>
<p class="lede">{esc(F["F6"]["statement"])}</p>
<div class="card"><div class="fid">Replay of the failure run. Bars: boot phase per VM. Triangles: watchdog alerts.</div>{_div(fig_watchdog(st))}</div>
<div class="grid2" style="margin-top:14px">
<div class="card"><h3>Per VM: alert on the missing "VM Started" line</h3>
<table><tr><th>VM</th><th>Alert at</th><th class="num">Boot took</th><th class="num">Before boot done</th><th class="num">Before nova logged it</th></tr>{lead_rows}</table></div>
<div class="card"><h3>Per host: one slow boot predicts the next</h3>
<table><tr><th>Slow VM</th><th>Alert at</th><th class="num">Slow boots in next 5 min</th><th>Warning before next failing VM</th></tr>{burst_rows}</table>
<p>{_ev_chips(F["F6"]["evidence"])}</p>
<p>Not useful as risk signals here: ERROR lines, warning volume, API latency, host RAM and vCPU. {_ev_chips(["E01", "E02", "E03"])}</p></div>
</div>

<h2>6. Detectors compared</h2>
<p class="lede">{esc(F["F7"]["statement"])} {_ev_chips(F["F7"]["evidence"])}</p>
<div class="card">{board_html}</div>
<div class="card" style="margin-top:14px"><div class="fid">Signal ranking: failure run maximum divided by unseen healthy maximum</div>{_div(fig_discovery(st))}</div>

{more}

<details><summary>Agent steps ({len(agent.trace)})</summary><div class="card"><table class="trace">{trace_rows}</table></div></details>
<details><summary>Summary of findings ({esc(agent.summary_note)})</summary><div class="card"><ul class="sum">{summary}</ul></div></details>

<footer>Reproduce: <code>python run_day1.py</code>. Data in <code>out/structured/*.parquet</code> and <code>out/logpulse.duckdb</code>
(<code>python query.py</code>), findings with evidence in <code>out/findings.json</code>, agent steps in <code>out/agent_trace.json</code>.
Data: loghub (Zhu et al., ISSRE 2023); OpenStack full logs from DeepLog (Du et al., CCS 2017).</footer>
</div>"""
    if plotly_cdn:
        from plotly.offline import get_plotlyjs_version
        js = f"<script src='https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js'></script>"
    else:
        js = f"<script>{get_plotlyjs()}</script>"
    page = (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>LogPulse Day 1</title><style>{CSS}{EXTRA_CSS}</style>{js}</head><body>{body}</body></html>")
    Path(path).write_text(page, encoding="utf-8")
    return path
