import { type ReactNode, useEffect, useState, useSyncExternalStore } from "react";
import { CartesianGrid, Line as Curve, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { DatasetId } from "../lib/api";

// Milestone 2 sections: anomaly detection, questions over the logs, model results, live pipeline status.
// All log text is rendered through React, which escapes it (logs are untrusted input).

type Cite = { file: string; lineStart: number; lineEnd: number; text: string; severity?: string };
type Driver = { EventId: string; template: string; count: number; share: number; category: string };
type Meaning = {
  cause: string; category: string; checks: string[]; confidence: string;
  also?: { category: string; cause: string; share: number }[]; highlight?: string[];
};
type Xai = {
  observed: number; normal: number; threshold: number | null; method?: string; drivers: Driver[]; history?: number[];
  counterfactual?: { remove: string[]; removed_templates: number; remaining: number; threshold: number };
};
type Trend = { server: string; records: number; trend: string; reason: string; series: number[]; drivers: Driver[]; points_to: Meaning; evidence: Cite[] };
type Finding = {
  story: { what: string; why_error: string; how: string; when: string; rated: string };
  reason: string; xai: Xai; points_to: Meaning; server: string; servers_affected: number;
  id: string; type: string; severity: "High" | "Medium" | "Info"; window_start: string; service: string; why: string;
  file: string; evidence: Cite[]; early_signal_minutes_before?: number;
};
type Analysis = {
  findings: Finding[];
  findings_by_type: Record<string, number>;
  early_warning: { spikes: number; spikes_with_earlier_signal: number; median_lead_min: number | null };
  evaluation?: { labelled_alert_bursts: number; bursts_flagged: number; precision: number; share_of_all_windows_with_alerts: number };
  lines: number; bucket: string; server_trends: Trend[];
};
type Tool = { name: string; status: string; documents?: number | null };
type Model = { owner: string; model: string; data: string; task: string; precision: number; recall: number; f1: number; note: string };
type Answer = { answer: string; source: string; written_by?: string; dataset: string; dataset_reason: string; parts: { title: string; text: string }[]; citations: Cite[]; path?: string[]; matches?: (Cite & { marks: string[] })[]; searched?: { words: string[]; available: boolean } };

const names: Record<DatasetId, string> = { hdfs: "HDFS", openstack: "OpenStack", bgl: "BGL" };
const color = { High: "var(--danger)", Medium: "var(--warn)", Info: "var(--muted)" };
const box = "rounded-lg border border-[var(--line)] bg-[var(--surface)] p-4 shadow-sm";
const inner = "rounded-lg border border-[var(--line)] bg-[var(--panel)] p-3";

function useApi<T>(url: string): T | null {
  const [data, setData] = useState<T | null>(null);
  useEffect(() => {
    let live = true;
    setData(null);
    fetch(url).then((r) => (r.ok ? r.json() : null)).then((d) => live && setData(d)).catch(() => {});
    return () => { live = false; };
  }, [url]);
  return data;
}

function Section({ title, hint, children }: { title: string; hint?: string; children: ReactNode }) {
  return (
    <section className={box}>
      <div className="mb-3 flex flex-col gap-1 md:flex-row md:items-baseline md:justify-between">
        <h2 className="text-lg font-black">{title}</h2>
        {hint ? <span className="text-xs text-[var(--muted)]">{hint}</span> : null}
      </div>
      {children}
    </section>
  );
}

function marked(text: string, words: string[]) {
  if (!words.length) return text;
  const safe = words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  return text.split(new RegExp(`(${safe.join("|")})`, "gi")).map((part, i) =>
    i % 2 ? <mark key={i} style={{ background: "var(--warn-soft)", color: "var(--warn)", fontWeight: 800 }}>{part}</mark> : part);
}

function Drivers({ drivers }: { drivers: Driver[] }) {
  return (
    <div className="grid gap-1">
      {drivers.map((d) => (
        <div className="grid grid-cols-[110px_minmax(0,1fr)] items-center gap-2 text-xs" key={d.EventId}>
          <div className="h-3 rounded bg-[var(--panel-strong)]"><div className="h-3 rounded bg-[var(--accent)]" style={{ width: `${Math.max(d.share * 100, 3)}%` }} /></div>
          <div className="break-all font-mono"><b>{Math.round(d.share * 100)}%</b> ({d.count.toLocaleString("en-US")}) {d.template}</div>
        </div>
      ))}
    </div>
  );
}

function Meaningful({ m }: { m: Meaning }) {
  const sure = m.confidence === "known pattern" || m.confidence.startsWith("rule");
  return (
    <div className="rounded-md border border-[var(--line)] bg-[var(--surface)] p-3 text-sm">
      <div className="text-xs font-bold uppercase text-[var(--accent)]">What it could point to</div>
      <div className="mt-1"><b>{m.category}</b>: {m.cause}</div>
      {m.also?.map((a) => <div className="mt-1 text-xs text-[var(--muted)]" key={a.category + a.share}>Also present ({Math.round(a.share * 100)}%): {a.category}. {a.cause}</div>)}
      <div className="mt-2 text-xs"><b>Check next:</b> {m.checks.join(" · ")}</div>
      <div className="mt-1 text-xs" style={{ color: sure ? "var(--muted)" : "var(--warn)" }}>Confidence: {m.confidence}. A pointer for investigation, not a proven cause.</div>
    </div>
  );
}

function Why({ x }: { x: Xai }) {
  const c = x.counterfactual;
  return (
    <div className="rounded-md border border-[var(--line)] bg-[var(--surface)] p-3 text-sm">
      <div className="text-xs font-bold uppercase text-[var(--accent)]">Why it was flagged (explainable AI)</div>
      <div className="my-1">Seen <b>{x.observed.toLocaleString("en-US")}</b> · usual <b>{x.normal.toLocaleString("en-US")}</b>{x.threshold !== null ? <> · alarm level <b>{x.threshold.toLocaleString("en-US")}</b></> : null}{x.history ? <> · last windows {x.history.join(" → ")}</> : null}</div>
      <div className="mb-2 text-xs text-[var(--muted)]">Method: {x.method}</div>
      <Drivers drivers={x.drivers} />
      {c ? <div className="mt-2 text-xs"><b>Counterfactual:</b> without {c.removed_templates === 1 ? `event ${c.remove[0]}` : `${c.removed_templates} event types`}, only {c.remaining.toLocaleString("en-US")} would remain, below the alarm level of {c.threshold}.</div> : null}
    </div>
  );
}

function Line({ c, words = [] }: { c: Cite; words?: string[] }) {
  return (
    <div className="break-all font-mono text-xs leading-5">
      <span className="font-bold text-[var(--accent)]">{c.file}:{c.lineStart}{c.lineEnd > c.lineStart ? `-${c.lineEnd}` : ""}</span>{" "}
      {c.severity ? `[${c.severity}] ` : ""}{marked(c.text, words)}
    </div>
  );
}

export function PipelineStatus() {
  const s = useApi<{ productionToolchain: Tool[] }>("/api/summary");
  if (!s) return null;
  return (
    <div className={`${box} flex flex-wrap gap-x-6 gap-y-2 text-sm`}>
      <span className="font-black">Live pipeline status</span>
      {s.productionToolchain.map((t) => (
        <span key={t.name}>
          <span style={{ color: t.status.startsWith("not") ? "var(--danger)" : "var(--accent)" }}>● </span>
          <b>{t.name}</b> {t.status}{t.documents ? ` · ${t.documents.toLocaleString("en-US")} lines indexed` : ""}
        </span>
      ))}
    </div>
  );
}

export function AnomalyDetection({ dataset }: { dataset: DatasetId }) {
  const a = useApi<Analysis>(`/api/dataset/${names[dataset]}`);
  if (!a) return <Section title="Anomaly Detection">Loading Log Analysis Agent results…</Section>;
  const order = ["error_spike", "warning_spike", "early_warning", "new_error_pattern", "normal_spike"];
  const shown = order.flatMap((t) => a.findings.filter((f) => f.type === t).slice(0, t === "normal_spike" ? 1 : 3));
  const w = a.early_warning;
  return (
    <Section title="Anomaly Detection: Log Analysis Agent" hint={`${a.lines.toLocaleString("en-US")} lines · ${a.bucket} windows · full data, not the 2k sample above`}>
      <div className="mb-3 grid gap-3 md:grid-cols-3">
        <div className={inner}><div className="text-xs text-[var(--muted)]">Findings</div>
          <div className="text-sm font-bold">{Object.entries(a.findings_by_type).map(([k, v]) => `${v} ${k.replaceAll("_", " ")}`).join(", ") || "none"}</div></div>
        <div className={inner}><div className="text-xs text-[var(--muted)]">Early warning before a spike</div>
          <div className="text-sm font-bold">{w.spikes_with_earlier_signal} of {w.spikes} spikes{w.median_lead_min ? ` · median ${w.median_lead_min} min earlier` : ""}</div></div>
        <div className={inner}><div className="text-xs text-[var(--muted)]">Checked against labels</div>
          <div className="text-sm font-bold">{a.evaluation
            ? `${a.evaluation.bursts_flagged} of ${a.evaluation.labelled_alert_bursts} alert bursts flagged · ${Math.round(a.evaluation.precision * 100)}% of flagged windows have real alerts (all windows: ${Math.round(a.evaluation.share_of_all_windows_with_alerts * 100)}%)`
            : "no window labels for this dataset"}</div></div>
      </div>
      <div className="grid gap-2">
        {shown.map((f, i) => (
          <details className={inner} key={f.id} open={i === 0}>
            <summary className="cursor-pointer text-sm">
              <b style={{ color: color[f.severity] }}>{f.severity === "Info" ? "NOT ALARMED" : f.severity.toUpperCase()}</b>{" "}
              <b>{f.type.replaceAll("_", " ")}</b> · {f.service} · {f.window_start} · <b>{f.story.what}</b>
              {f.early_signal_minutes_before ? <b> · earlier signal {f.early_signal_minutes_before} min before</b> : null}
            </summary>
            <dl className="mt-3 grid gap-x-3 gap-y-2 rounded-md border border-[var(--line)] bg-[var(--surface)] p-3 text-sm md:grid-cols-[170px_minmax(0,1fr)]">
              {([["What is the issue", f.story.what], ["Why is it an error", f.story.why_error], ["How it happened", f.story.how],
                ["When it happened", f.story.when], [`Why rated ${f.severity}`, f.story.rated]] as const).map(([k, v]) => (
                <div className="contents" key={k}><dt className="font-bold text-[var(--accent)]">{k}</dt><dd className="break-words">{v}</dd></div>))}
            </dl>
            <div className="mt-2 grid gap-2 xl:grid-cols-2"><Why x={f.xai} /><Meaningful m={f.points_to} /></div>
            <div className="mt-2 text-xs font-bold uppercase text-[var(--muted)]">Log lines behind it</div>
            <div>{f.evidence.map((c) => <Line c={c} words={f.points_to.highlight} key={`${c.file}:${c.lineStart}`} />)}</div>
          </details>
        ))}
      </div>
    </Section>
  );
}

function Spark({ values }: { values: number[] }) {
  const max = Math.log1p(Math.max(...values, 1));
  const pts = values.map((v, i) => `${(i / Math.max(values.length - 1, 1)) * 200},${34 - (Math.log1p(v) / max) * 30}`).join(" ");
  return <svg viewBox="0 0 200 36" className="h-9 w-full" preserveAspectRatio="none" role="img" aria-label="warning and error trend"><polyline fill="none" stroke="var(--danger)" strokeWidth="1.5" points={pts} /></svg>;
}

export function ServerTrends({ dataset }: { dataset: DatasetId }) {
  const a = useApi<Analysis>(`/api/dataset/${names[dataset]}`);
  if (!a?.server_trends) return null;
  return (
    <Section title="Server Trends" hint={dataset === "bgl" ? "server = BGL node · log scale" : "server = service or component · log scale"}>
      <div className="grid gap-2">
        {a.server_trends.map((t, i) => (
          <details className={inner} key={t.server} open={i === 0}>
            <summary className="cursor-pointer text-sm">
              <b>{t.server}</b> · <b style={{ color: t.trend === "spike" || t.trend === "rising" ? "var(--danger)" : "var(--accent)" }}>{t.trend}</b> · {t.points_to.category}
              <Spark values={t.series} />
            </summary>
            <div className="mt-2 text-sm">{t.reason}</div>
            <div className="mt-2 grid gap-2 xl:grid-cols-2">
              <div className="rounded-md border border-[var(--line)] bg-[var(--surface)] p-3"><div className="mb-1 text-xs font-bold uppercase text-[var(--accent)]">What drives it</div><Drivers drivers={t.drivers} /></div>
              <Meaningful m={t.points_to} />
            </div>
            <div className="mt-2">{t.evidence.map((c) => <Line c={c} words={t.points_to.highlight} key={`${c.file}:${c.lineStart}`} />)}</div>
          </details>
        ))}
      </div>
    </Section>
  );
}

const examples = ["What's wrong with my logs?", "What will fail next?", "Why did error spikes happen?", "Which services caused most warnings?", "Show recurring OpenStack nova failures", "Explain the BGL kernel anomaly with cited lines"];

export function AskLogs({ dataset }: { dataset: DatasetId }) {
  const [q, setQ] = useState("");
  const [r, setR] = useState<Answer | null>(null);
  const [busy, setBusy] = useState(false);
  const ask = async (question: string) => {
    if (question.trim().length < 3) return;
    setQ(question); setBusy(true); setR(null);
    try {
      const res = await fetch("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question, dataset: names[dataset] }) });
      setR(res.ok ? await res.json() : null);
    } finally { setBusy(false); }
  };
  return (
    <Section title="Ask the Logs (RAG)" hint="answers from agent results and logs; counts and full-text search run in Elasticsearch, not the LLM">
      <form className="flex gap-2" onSubmit={(e) => { e.preventDefault(); void ask(q); }}>
        <input className="flex-1 rounded-md border border-[var(--line)] bg-[var(--panel)] px-3 py-2" value={q} maxLength={300}
          onChange={(e) => setQ(e.target.value)} placeholder="Why did error spikes happen?" aria-label="Question about the logs" />
        <button className="rounded-md bg-[var(--accent)] px-4 py-2 font-bold text-white" type="submit" disabled={busy}>{busy ? "…" : "Ask"}</button>
      </form>
      <div className="mt-2 flex flex-wrap gap-2">
        {examples.map((x) => <button className="rounded-md border border-[var(--line)] bg-[var(--panel)] px-3 py-1 text-xs" key={x} onClick={() => void ask(x)} type="button">{x}</button>)}
      </div>
      {r ? (
        <div className={`${inner} mt-3`}>
          <div className="text-base font-bold">{r.answer}</div>
          <dl className="my-2 grid gap-x-3 gap-y-2 text-sm md:grid-cols-[170px_minmax(0,1fr)]">
            {r.parts.map((p) => <div className="contents" key={p.title}><dt className="font-bold text-[var(--accent)]">{p.title}</dt><dd className="break-words">{p.text}</dd></div>)}
          </dl>
          <div className="my-1 text-xs text-[var(--muted)]">dataset {r.dataset} ({r.dataset_reason}) · facts: {r.source} · short answer worded by {r.written_by}{r.path ? ` · steps: ${r.path.join(" → ")}` : ""}</div>
          {r.citations.length ? <div className="text-xs font-bold uppercase text-[var(--muted)]">Evidence lines (from our agent results and parsed logs)</div> : null}
          {r.citations.map((c) => <Line c={c} key={`${c.file}:${c.lineStart}`} />)}
          {r.searched ? (
            <div className="mt-2">
              <div className="text-xs font-bold uppercase text-[var(--accent)]">Found by Elasticsearch full-text search{r.searched.words.length ? `: ${r.searched.words.join(", ")}` : ""}</div>
              {!r.searched.available ? <div className="text-xs" style={{ color: "var(--warn)" }}>Elasticsearch is not reachable, so no search was done.</div>
                : r.matches?.length ? r.matches.map((c) => <Line c={c} words={c.marks} key={`${c.file}:${c.lineStart}`} />) : <div className="text-xs">no matching lines</div>}
            </div>
          ) : null}
        </div>
      ) : null}
    </Section>
  );
}

type Diag = {
  dataset: string; level: string; unit: string; score: number; agents: string[]; silent: string[]; disagreement: boolean;
  why?: string[]; points_to?: Meaning | null;
  root_cause: string | null; text: string; text_source?: string; citations_valid: boolean;
  lines: { file: string; line: number; text: string }[];
};
type Trust = { agent: string; skill: number; used: boolean };
const groups: Record<DatasetId, string[]> = { hdfs: ["hdfs"], openstack: ["openstack", "openstack_synth"], bgl: ["bgl"] };

type Card = {
  ran_at?: string; scores?: { name: string; score: number; baseline: number | null; dropped: boolean }[];
  human?: Record<string, { confirmed: number; false_alarm: number }>; drift?: { data: string; drifted: boolean; reasons: string[] } | null;
};

function Scorecard() {
  const c = useApi<Card>("/api/scorecard");
  if (!c?.scores) return null;
  const down = c.scores.filter((s) => s.dropped);
  return (
    <div className={`${inner} mb-3 text-sm`}>
      <b>Grader ({c.ran_at}):</b> {c.scores.length} scores checked, <b style={{ color: down.length ? "var(--danger)" : "var(--accent)" }}>{down.length} below baseline</b>
      {down.length ? `: ${down.map((s) => `${s.name} ${s.score} (was ${s.baseline})`).join(", ")}` : ""}.
      <div className="mt-1"><b>Drift:</b> {c.drift ? (c.drift.drifted ? <span style={{ color: "var(--warn)" }}>{c.drift.reasons.join("; ")}. A person should consider retraining.</span> : "none seen") : "not checked"} <span className="text-xs text-[var(--muted)]">({c.drift?.data})</span></div>
      <div className="mt-1 text-xs">Human reviews: {Object.entries(c.human ?? {}).map(([k, v]) => `${k} ${v.confirmed} confirmed, ${v.false_alarm} false alarm`).join(" · ") || "none yet"}. The grader flags; it does not retrain.</div>
    </div>
  );
}

type Coverage = {
  scenarios: { name: string; status: string; number: string; data: string; section: string }[];
  datasets: { name: string; kind: string; metrics: string; known_failures: string; lines?: number; period?: string[]; components?: number; warnings?: number; errors?: number }[];
  scope: { item: string; what: string }[];
};

function BriefCoverage() {
  const c = useApi<Coverage>("/api/coverage");
  if (!c?.scenarios) return null;
  return (
    <div className={`${inner} mb-3 text-sm`}>
      <b>Brief coverage: the five scenarios</b>
      <ul className="mt-1 grid gap-1">
        {c.scenarios.map((s) => (
          <li key={s.name}>
            <button type="button" className="text-left" onClick={() => document.getElementById(s.section)?.scrollIntoView({ behavior: "smooth" })}>
              <span aria-hidden="true" style={{ color: s.status === "covered" ? "var(--accent)" : "var(--warn)" }}>● </span>
              <b>{s.name}</b> ({s.status}): {s.number} <span className="text-xs text-[var(--muted)]">[{s.data}]</span>
            </button>
          </li>
        ))}
      </ul>
      <details className="mt-2">
        <summary className="cursor-pointer">Datasets and what was kept out of scope</summary>
        <ul className="mt-1 grid gap-1 text-xs">
          {c.datasets.map((d) => (
            <li key={d.name}>
              <b>{d.name}</b>: {d.kind}.
              {d.period ? ` ${d.lines?.toLocaleString()} lines, ${d.period[0]} to ${d.period[1]}, ${d.components} components, ${d.warnings?.toLocaleString()} warnings, ${d.errors?.toLocaleString()} errors.` : ""}
              {" "}CPU/memory: {d.metrics}. Known failures: {d.known_failures}.
            </li>
          ))}
          {c.scope.map((s) => (
            <li key={s.item}><b>Out of scope: {s.item}:</b> {s.what}.</li>
          ))}
        </ul>
      </details>
    </div>
  );
}

export function Evaluator({ dataset }: { dataset: DatasetId }) {
  const data = useApi<{ trust: Trust[]; diagnoses: Diag[] }>("/api/diagnoses");
  if (!data) return null;
  const shown = groups[dataset].flatMap((g) => data.diagnoses.filter((d) => d.dataset === g).slice(0, g === "openstack_synth" ? 3 : 4));
  return (
    <Section title="Evaluator Agent: diagnoses" hint="first version: weighs agents by test results, never mixes datasets, cites lines">
      <Scorecard />
      <BriefCoverage />
      <div className="mb-3 flex flex-wrap gap-2 text-xs">
        {data.trust.map((t) => (
          <span className={inner} key={t.agent} style={{ opacity: t.used ? 1 : 0.55 }}>
            <b>{t.agent}</b> · skill {t.skill.toFixed(2)} · {t.used ? "trusted" : "ignored (too weak)"}
          </span>
        ))}
      </div>
      <div className="grid gap-2">
        {shown.map((d, i) => (
          <details className={inner} key={d.dataset + d.unit} open={i === 0}>
            <summary className="cursor-pointer text-sm">
              {d.dataset === "openstack_synth" ? <b style={{ color: "var(--warn)" }}>SYNTHETIC · </b> : null}
              <b>{d.level} {d.unit}</b> · score {d.score.toFixed(2)} · {d.agents.join(" + ")}
              {d.disagreement ? <b style={{ color: "var(--danger)" }}> · agents disagree</b> : null}
              {d.root_cause ? <> · root cause candidate <b>{d.root_cause}</b></> : null}
            </summary>
            <div className="mt-2 text-sm">{d.text}</div>
            {d.why?.length ? <div className="my-2 text-sm"><b>Why the model flagged it:</b> {d.why.join(" ")}</div> : null}
            {d.points_to ? <Meaningful m={d.points_to} /> : null}
            <div className="my-1 text-xs text-[var(--muted)]">
              text by {d.text_source ?? "rules"} · {d.lines.length ? (d.citations_valid ? "cited lines verified" : "citation check FAILED") : "no line map for this unit"}
            </div>
            {d.lines.map((l) => <Line c={{ file: l.file, lineStart: l.line, lineEnd: l.line, text: l.text }} key={`${l.file}:${l.line}`} />)}
          </details>
        ))}
        {!shown.length ? <div className={inner}>No diagnoses for this dataset.</div> : null}
      </div>
    </Section>
  );
}

type Action = { type: string; action: string; why: string; urgency: string; expected_effect: string; confidence: string; unknown: string };
type Forecast = {
  server: string; at: string; probability: number | null; tier: "High" | "Medium" | "Low"; horizon: string; time_to_threshold: string | null;
  why: { text: string }[]; evidence: Cite[]; actions: Action[]; happened: boolean | null; happened_after_hours?: number | null; happened_after_minutes?: number | null;
  happened_after_seconds?: number | null; what_happened?: string | null; series?: number[]; cpu_series?: number[];
};
type LabScore = {
  precision: number; recall: number; warned_before: number; failures: number; median_lead_s: number | null; healthy_runs_with_false_alarm: string;
  by_fault: Record<string, { failures: number; warned: number; median_lead_s: number | null }>; alarmed_before_fault_began: number;
};
type Extra = { name: string; runs: number; logs_only: LabScore; logs_plus_metrics: LabScore };

function LabCompare({ a, b, eta, extra = [] }: { a: LabScore; b: LabScore; eta?: number | null; extra?: Extra[] }) {
  const row = (name: string, m: LabScore) => (
    <tr className="border-t border-[var(--line)]" key={name}>
      <td className="px-2 py-1 font-bold">{name}</td><td className="px-2">{m.warned_before} of {m.failures}</td><td className="px-2">{m.median_lead_s ?? "-"} s</td>
      <td className="px-2">{Math.round(m.precision * 100)}%</td><td className="px-2">{Math.round(m.recall * 100)}%</td><td className="px-2">{m.healthy_runs_with_false_alarm}</td><td className="px-2">{m.alarmed_before_fault_began} of {m.failures}</td>
    </tr>
  );
  return (
    <div className="mt-2 overflow-x-auto text-sm">
      <table className="w-full border-collapse text-left">
        <thead className="text-xs uppercase text-[var(--muted)]"><tr>{["Same runs", "Warned before failure", "Typical warning time", "Precision", "Recall", "False alarms in healthy runs", "Alarmed before the fault began (false)"].map((h) => <th className="px-2" key={h}>{h}</th>)}</tr></thead>
        <tbody>{row("Logs only", a)}{row("Logs + CPU and memory", b)}{extra.map((x) => row(`Same model: ${x.name}, ${x.runs} runs`, x.logs_plus_metrics))}</tbody>
      </table>
      <div className="mt-2 text-xs">By fault (logs only → with CPU/memory): {Object.keys(b.by_fault).map((k) => `${k.replaceAll("_", " ")} ${a.by_fault[k]?.warned ?? 0}/${a.by_fault[k]?.failures ?? 0} → ${b.by_fault[k].warned}/${b.by_fault[k].failures}`).join(" · ")}{eta != null ? ` · memory-full time estimate off by about ${Math.round(eta)} s` : ""}</div>
    </div>
  );
}

type Risk = {
  dataset: string; validated: boolean; note: string; forecasts: Forecast[];
  metrics: null | {
    model: { precision: number; recall: number; pr_auc: number }; base_rate: number | null; came_true_by_tier?: Record<string, string>;
    lead_time: { bursts_started?: number; failures?: number; warned_before: number; median_hours?: number; median_minutes?: number; median_seconds?: number; warned_while_quiet?: number };
    logs_only?: LabScore; logs_plus_metrics?: LabScore; memory_eta_median_error_s?: number | null; extra_tests?: Extra[]; eta_errors?: Record<string, { alarms: number; median_error_s: number | null }>;
  };
};
type Incident = {
  id: string; summary: string; severity: "High" | "Medium"; category: string; meaning: string; root_cause: string; root_cause_note: string;
  agents: string[]; graph?: Graph; chain: { server: string; after_minutes: number }[]; edges: { source: string; target: string; minutes: number; why: string[] }[];
  timeline: { at: string; server: string; what: string; severity: string }[]; evidence: Cite[]; actions: Action[];
};

function Actions({ actions }: { actions: Action[] }) {
  return (
    <div className="rounded-md border border-[var(--line)] bg-[var(--surface)] p-3 text-sm">
      <div className="text-xs font-bold uppercase text-[var(--accent)]">Recommended preventive actions (a person decides)</div>
      {actions.map((a) => (
        <div className="mt-2" key={a.action}>
          <b className="uppercase" style={{ color: a.urgency === "now" ? "var(--danger)" : "var(--warn)" }}>{a.urgency}</b>{" "}
          <span className="rounded bg-[var(--accent-soft)] px-2 text-xs font-bold text-[var(--accent)]">{a.type}</span> <b>{a.action}</b>
          <div className="text-xs text-[var(--muted)]">Why: {a.why} Effect: {a.expected_effect}. Confidence: {a.confidence}. Not known: {a.unknown}</div>
        </div>
      ))}
    </div>
  );
}

function Pick({ value, options, onPick }: { value: string; options: string[]; onPick: (v: string) => void }) {
  return (
    <div className="mb-3 flex gap-2">
      {options.map((o) => (
        <button className={`rounded-md border border-[var(--line)] px-3 py-1 text-xs font-bold ${o === value ? "bg-[var(--accent)] text-white" : "bg-[var(--panel)]"}`}
          key={o} onClick={() => onPick(o)} type="button">{o === "Synthetic" ? "Synthetic scenarios" : o === "Lab" ? "Live lab (real CPU/memory)" : o}</button>
      ))}
    </div>
  );
}

const tierColor = { High: "var(--danger)", Medium: "var(--warn)", Low: "var(--muted)" };

type Review = { dataset: string; server: string; at: string; verdict: "confirmed" | "false_alarm" };

// one shared copy, so the Risk section and the story card always agree
let reviews: Review[] = [];
const watchers = new Set<() => void>();
async function loadReviews() {
  const r = await fetch("/api/feedback").catch(() => null);
  if (!r?.ok) return;
  reviews = await r.json();
  watchers.forEach((w) => w());
}
function useReviews() {
  useEffect(() => { void loadReviews(); }, []);
  return useSyncExternalStore((w) => { watchers.add(w); return () => { watchers.delete(w); }; }, () => reviews);
}
const verdictOf = (all: Review[], dataset: string, f: Forecast) => all.find((r) => r.dataset === dataset && r.server === f.server && r.at === f.at)?.verdict;

function Verdict({ dataset, f }: { dataset: string; f: Forecast }) {
  const mine = verdictOf(useReviews(), dataset, f);
  const [failed, setFailed] = useState(false);
  const give = async (verdict: Review["verdict"]) => {
    const r = await fetch("/api/feedback", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ dataset, server: f.server, at: f.at, verdict }) }).catch(() => null);
    setFailed(!r?.ok);
    await loadReviews();
  };
  return (
    <div className="mt-2 flex flex-wrap items-center gap-2 text-xs">
      <b>Your review:</b>
      {([["confirmed", "Confirm"], ["false_alarm", "False alarm"]] as const).map(([v, label]) => (
        <button className="rounded-md border border-[var(--line)] px-3 py-1 font-bold" key={v} type="button" aria-pressed={mine === v} onClick={() => void give(v)}
          style={mine === v ? { background: v === "confirmed" ? "var(--accent)" : "var(--danger)", color: "white" } : { background: "var(--surface)" }}>{label}</button>
      ))}
      <span className="text-[var(--muted)]">{failed ? "not saved: is the backend running?" : mine ? "saved" : "not reviewed yet"} · kept for review, not used to retrain</span>
    </div>
  );
}

export function RiskForecast({ dataset }: { dataset: DatasetId }) {
  const [src, setSrc] = useState("");
  useEffect(() => setSrc(""), [dataset]);
  const name = src || names[dataset];
  const r = useApi<Risk>(`/api/risk/${name}`);
  const m = r?.metrics;
  const all = useReviews();
  const mine = all.filter((x) => x.dataset === name);
  return (
    <Section title="Risk Forecast: Prediction Agent" hint="which server may fail next, why, and what to do first">
      <Pick value={name} options={[names[dataset], "Synthetic", "Lab"]} onPick={setSrc} />
      {r ? (
        <>
          {m?.eta_errors ? <div className="mb-2 text-xs">Time-to-failure guess, typical error at the moment of the alarm: {Object.entries(m.eta_errors).map(([k, v]) => `${k.replaceAll("_", " ")} ${v.median_error_s ?? "-"} s (${v.alarms} alarms)`).join(" · ")}. Only the memory guess is shown on forecasts: the response-time one is too inaccurate to use. The injected leak grows evenly; real ones may not.</div> : null}
          <div className={`${inner} mb-2 text-sm`} style={{ borderColor: r.validated ? undefined : "var(--warn)" }}>
            {r.note}
            {m?.logs_only && m.logs_plus_metrics ? <LabCompare a={m.logs_only} b={m.logs_plus_metrics} eta={m.memory_eta_median_error_s} extra={m.extra_tests} /> : m ? (
              <div className="mt-1 text-xs text-[var(--muted)]">
                Unseen-data score: precision {Math.round(m.model.precision * 100)}%, recall {Math.round(m.model.recall * 100)}%{m.base_rate != null ? ` (failures are ${(m.base_rate * 100).toFixed(2)}% of cases)` : ""}.
                Warned before {m.lead_time.warned_before} of {m.lead_time.bursts_started ?? m.lead_time.failures} failures
                {m.lead_time.median_hours ? `, typically ${m.lead_time.median_hours} h ahead` : ""}{m.lead_time.median_minutes ? `, typically ${m.lead_time.median_minutes} min ahead` : ""}.
                {m.came_true_by_tier ? ` Came true: High ${m.came_true_by_tier.High}, Medium ${m.came_true_by_tier.Medium}.` : ""}
                {m.lead_time.warned_while_quiet === 0 ? " It never warned while a server was still silent." : ""}
              </div>
            ) : null}
          </div>
          {mine.length ? <div className="mb-2 text-xs font-bold">Reviewed by a person: {mine.length} · {mine.filter((x) => x.verdict === "confirmed").length} confirmed · {mine.filter((x) => x.verdict === "false_alarm").length} false alarms</div> : null}
          <div className="grid gap-2">
            {r.forecasts.slice(0, 10).map((f, i) => (
              <details className={inner} key={f.server + f.at} open={i === 0} style={{ opacity: verdictOf(all, name, f) === "false_alarm" ? 0.6 : 1 }}>
                <summary className="cursor-pointer text-sm">
                  <b style={{ color: tierColor[f.tier] }}>{f.tier.toUpperCase()} RISK</b> · <b>{f.server}</b> · as of {f.at.startsWith("20") ? f.at.slice(0, 16) : f.at}
                  {f.probability !== null ? ` · chance ${Math.round(f.probability * 100)}%` : ""} · {f.horizon}
                  {f.happened === true ? <b style={{ color: "var(--danger)" }}> · it did fail {f.happened_after_seconds ?? f.happened_after_minutes ?? f.happened_after_hours} {f.happened_after_seconds != null ? "s" : f.happened_after_minutes ? "min" : "h"} later{f.what_happened ? `: ${f.what_happened}` : ""}</b> : null}
                  {f.happened === false ? <span className="text-[var(--muted)]"> · no failure followed (false alarm)</span> : null}
                </summary>
                <div className="mt-2 text-sm"><b>Why this risk:</b> {f.why.map((w) => w.text).join("; ") || "no single driver"}.{f.time_to_threshold ? ` Time to failure level: ${f.time_to_threshold}.` : ""}</div>
                {f.series ? (
                  <div className="mt-2 grid gap-2 md:grid-cols-2">
                    <div className="text-xs font-bold">Memory (real reading)<Spark values={f.series} /></div>
                    <div className="text-xs font-bold">CPU (real reading)<Spark values={f.cpu_series ?? []} /></div>
                  </div>
                ) : null}
                <div className="mt-2"><Actions actions={f.actions} /></div>
                <Verdict dataset={name} f={f} />
                {f.evidence.length ? <div className="mt-2">{f.evidence.map((c) => <Line c={c} key={`${c.file}:${c.lineStart}`} />)}</div> : null}
              </details>
            ))}
          </div>
        </>
      ) : <div className={inner}>Loading forecast…</div>}
    </Section>
  );
}

type Graph = {
  nodes: { id: string; type: "signal" | "line"; label: string; text?: string; server: string; agent?: string; at?: string; severity?: string; root?: boolean }[];
  edges: { source: string; target: string; why: string; minutes: number }[]; signals_shown: number; signals_total: number;
};

// time runs left to right; each server has its own row; the log line behind a signal sits under it
function EvidenceGraph({ g }: { g?: Graph }) {
  if (!g?.nodes.length) return null;
  const signals = g.nodes.filter((n) => n.type === "signal");
  const servers = [...new Set(signals.map((n) => n.server))];
  const W = 190, H = 96, left = 130;
  const at: Record<string, { x: number; y: number }> = {};
  signals.forEach((n, i) => { at[n.id] = { x: left + i * W, y: 20 + servers.indexOf(n.server) * H }; });
  g.nodes.filter((n) => n.type === "line").forEach((n) => { const s = at[`s${n.id.slice(1)}`]; at[n.id] = { x: s.x, y: s.y + 54 }; });
  const width = left + signals.length * W;
  const height = 20 + servers.length * H;
  const cut = (t: string, n: number) => (t.length > n ? `${t.slice(0, n - 1)}…` : t);
  return (
    <div className="rounded-md border border-[var(--line)] bg-[var(--surface)] p-3">
      <div className="text-xs font-bold uppercase text-[var(--accent)]">Evidence graph: why this root-cause candidate</div>
      <div className="overflow-x-auto">
        <svg width={width} height={height} role="img" aria-label="evidence graph of the incident">
          {servers.map((s, i) => <text key={s} x={4} y={44 + i * H} fontSize={10} fill="var(--muted)">{cut(s, 20)}</text>)}
          {g.edges.map((e, i) => {
            const a = at[e.source], b = at[e.target];
            const cited = e.why === "cited by";
            const x1 = cited ? a.x + 80 : a.x + 168, y1 = cited ? a.y : a.y + 20, x2 = cited ? b.x + 80 : b.x, y2 = cited ? b.y + 40 : b.y + 20;
            return (
              <g key={i}>
                <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={cited ? "var(--line)" : "var(--accent)"} strokeWidth={cited ? 1 : 2} strokeDasharray={cited ? "3 3" : undefined} />
                {cited ? null : <><circle cx={x2} cy={y2} r={3} fill="var(--accent)" />
                  <text x={(x1 + x2) / 2} y={(y1 + y2) / 2 - 4} fontSize={9} textAnchor="middle" fill="var(--muted)">+{e.minutes}m</text></>}
                <title>{`${e.why}${cited ? "" : `, ${e.minutes} min later`}`}</title>
              </g>
            );
          })}
          {g.nodes.map((n) => n.type === "signal" ? (
            <g key={n.id}>
              <rect x={at[n.id].x} y={at[n.id].y} width={168} height={40} rx={6} fill="var(--panel)" stroke={n.root ? "var(--danger)" : "var(--line)"} strokeWidth={n.root ? 2.5 : 1} />
              <text x={at[n.id].x + 6} y={at[n.id].y + 15} fontSize={10} fontWeight={700} fill={n.root ? "var(--danger)" : "var(--ink)"}>{n.root ? "ROOT? " : ""}{cut(n.agent ?? "", n.root ? 20 : 26)}</text>
              <text x={at[n.id].x + 6} y={at[n.id].y + 30} fontSize={10} fill="var(--ink)">{cut(n.label, 28)}</text>
              <title>{`${n.at?.slice(0, 16)} · ${n.server}\n${n.label}`}</title>
            </g>
          ) : (
            <g key={n.id}>
              <text x={at[n.id].x + 80} y={at[n.id].y + 10} fontSize={9} textAnchor="middle" fill="var(--accent)" fontFamily="monospace">{cut(n.label, 30)}</text>
              <title>{n.text}</title>
            </g>
          ))}
        </svg>
      </div>
      <div className="text-xs text-[var(--muted)]">{g.signals_shown} of {g.signals_total} signals shown. Hover for details. Lines mean "linked and close in time", not proof of cause.</div>
    </div>
  );
}

function Flow({ chain, edges }: { chain: Incident["chain"]; edges: Incident["edges"] }) {
  return (
    <div className="flex flex-wrap items-center gap-2 text-xs">
      {chain.slice(0, 6).map((c, i) => (
        <div className="flex items-center gap-2" key={c.server}>
          {i > 0 ? <span className="text-[var(--muted)]" title={edges[i - 1]?.why.join(", ")}>→ +{edges[i - 1]?.minutes} min · {edges[i - 1]?.why[0]} →</span> : null}
          <span className="rounded-md border px-2 py-1 font-bold" style={{ borderColor: i === 0 ? "var(--danger)" : "var(--line)", background: "var(--surface)" }}>
            {c.server}{i === 0 ? " (started here)" : ""}
          </span>
        </div>
      ))}
    </div>
  );
}

export function Incidents({ dataset }: { dataset: DatasetId }) {
  const [src, setSrc] = useState("");
  useEffect(() => setSrc(""), [dataset]);
  const name = src || names[dataset];
  const d = useApi<{ incidents: Incident[]; check: { incidents: number; root_cause_correct: number; grouped_into_one: number; dependencies?: { learned: { link: string; requests: number }[]; declared_not_in_logs: string[]; learned_only: { incidents: number; root_cause_correct: number; grouped_into_one: number } } } | null }>(`/api/incidents/${name}`);
  return (
    <Section title="Incidents: Correlation Agent" hint="related alarms grouped; arrows show what followed what, not proven cause">
      <Pick value={name} options={[names[dataset], "Synthetic"]} onPick={setSrc} />
      {d?.check && name === "Synthetic" ? <div className="mb-2 text-xs text-[var(--muted)]">Checked on scripted failures: {d.check.grouped_into_one} of {d.check.incidents} grouped correctly, root cause right {d.check.root_cause_correct} of {d.check.incidents}.{d.check.dependencies ? ` Service links found in real logs: ${d.check.dependencies.learned.map((l) => `${l.link} (${l.requests.toLocaleString("en-US")} requests)`).join(", ")}; declared by us, not seen: ${d.check.dependencies.declared_not_in_logs.join(", ")}. With found links only: root cause right ${d.check.dependencies.learned_only.root_cause_correct} of ${d.check.dependencies.learned_only.incidents}, grouped ${d.check.dependencies.learned_only.grouped_into_one}.` : ""}</div> : null}
      <div className="grid gap-2">
        {(d?.incidents ?? []).slice(0, 5).map((x, i) => (
          <details className={inner} key={x.id} open={i === 0}>
            <summary className="cursor-pointer text-sm"><b style={{ color: tierColor[x.severity] }}>{x.severity.toUpperCase()}</b> · <b>{x.category}</b> · {x.summary}
              <span className="ml-2 rounded bg-[var(--accent-soft)] px-2 text-xs font-bold text-[var(--accent)]">found by: {x.agents.join(" + ")}</span></summary>
            <div className="mt-2"><Flow chain={x.chain} edges={x.edges} /></div>
            <div className="mt-2"><EvidenceGraph g={x.graph} /></div>
            <div className="mt-2 text-sm"><b>Root-cause candidate:</b> {x.root_cause} ({x.root_cause_note}). <b>Could mean:</b> {x.meaning}</div>
            <div className="mt-2 text-xs">{x.timeline.map((t, j) => <div key={j}><span className="font-mono">{t.at.slice(5, 16)}</span> · <b>{t.server}</b> · {t.what}</div>)}</div>
            <div className="mt-2"><Actions actions={x.actions} /></div>
            {x.evidence.length ? <div className="mt-2">{x.evidence.map((c, j) => <Line c={c} key={j} />)}</div> : null}
          </details>
        ))}
      </div>
    </Section>
  );
}

export function TeamModels() {
  const models = useApi<Model[]>("/api/models");
  const lines = useApi<(Cite & { confirmed_by_label: boolean })[]>("/api/bgl_lines");
  return (
    <Section title="Model Agents: test results" hint="different tasks and data: do not rank rows against each other">
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left text-sm">
          <thead className="text-xs uppercase text-[var(--muted)]"><tr>{["Agent", "Model", "Data", "Unit", "Precision", "Recall", "F1", "Read with care"].map((h) => <th className="px-2 py-2" key={h}>{h}</th>)}</tr></thead>
          <tbody>{(models ?? []).map((m) => (
            <tr className="border-t border-[var(--line)]" key={m.owner + m.model}>
              <td className="px-2 py-2 font-black">{m.owner}</td><td className="px-2">{m.model}</td><td className="px-2">{m.data}</td><td className="px-2">{m.task}</td>
              <td className="px-2">{m.precision.toFixed(2)}</td><td className="px-2">{m.recall.toFixed(2)}</td><td className="px-2 font-black">{m.f1.toFixed(2)}</td>
              <td className="px-2 text-xs text-[var(--muted)]">{m.note}</td>
            </tr>))}</tbody>
        </table>
      </div>
      {lines?.length ? (
        <div className={`${inner} mt-3`}>
          <div className="mb-1 text-sm font-black">Line tier: exact BGL lines flagged by agent D</div>
          {lines.map((c) => <Line c={c} key={c.lineStart} />)}
        </div>
      ) : null}
    </Section>
  );
}

type Step = { agent: string; does: string; section: string; output: string; seconds: number | null; ok: boolean; ran_at: string; skipped?: boolean };
type Replay = {
  kind: string; seed: number; file: string; threshold: number; fault_started: number | null; failed_at: number | null; what_happened: string | null;
  alarm_at: number | null; false_alarm_at: number | null; first_bad_log: number | null; why: string[]; actions: Action[];
  lines: { s: number; line: number; level: string; text: string }[]; points: { s: number; mem: number; cpu: number; risk: number; eta?: string | null }[];
};
type Story = {
  server: string; as_of: string; note: string;
  selection: { came_true: number; shown: number; came_true_by_tier: Record<string, string> };
  logs: { agent: string; read: number; from_line: number; to_line: number; on_server: number; event_types: number; lines: Cite[] };
  anomalies: { agent: string; total: number; scope: string; items: Finding[]; missing: string | null };
  incident: { agent: string; total: number; item: Incident | null; missing: string | null; agreed: string[] };
  prediction: { agent: string; item: Forecast; metrics: { precision: number; came_true_by_tier: Record<string, string> } };
  outcome: { agent: string; failed: boolean; alerts: number; first_after_minutes: number | null; lines: Cite[] };
};

const kinds: Record<string, string> = { memory_leak: "Memory leak", cpu_overload: "CPU overload", slow_dependency: "Slow dependency", crash: "Sudden crash", spike: "Harmless spike", healthy: "Healthy" };

function Workflow() {
  const steps = useApi<Step[]>("/api/workflow");
  if (!steps?.length) return <div className={inner}>Run <code>python agents/run_demo.py</code> to record the workflow.</div>;
  return (
    <div>
      <div className="flex flex-wrap items-stretch gap-2">
        {steps.map((s, i) => (
          <a className={`${inner} block w-44 text-xs no-underline`} href={`#${s.section}`} key={s.agent} style={{ borderColor: s.ok ? undefined : "var(--danger)", opacity: s.skipped ? 0.55 : 1 }}>
            <div className="font-black" style={{ color: s.ok ? "var(--accent)" : "var(--danger)" }}>{i + 1}. {s.agent}</div>
            <div className="text-[var(--muted)]">{s.does}</div>
            <div className="mt-1 font-bold text-[var(--ink)]">{s.output}</div>
            {s.seconds !== null ? <div className="text-[var(--muted)]">{s.seconds} s</div> : null}
          </a>
        ))}
      </div>
      <div className="mt-1 text-xs text-[var(--muted)]">Last full run: {steps[0].ran_at}. Orchestrated as a LangGraph graph: one node per agent; faded = skipped by the graph.</div>
    </div>
  );
}

function LiveReplay() {
  const lab = useApi<{ replay?: Replay[]; metrics?: { test_runs?: number; model: LabScore } }>("/api/risk/Lab");
  const [kind, setKind] = useState("memory_leak");
  const [now, setNow] = useState(0);
  const [playing, setPlaying] = useState(false);
  const r = lab?.replay?.find((x) => x.kind === kind);
  const end = r ? r.points[r.points.length - 1].s : 0;
  // replay stops a little after the failure: nothing new happens afterwards
  const stop = r?.failed_at != null ? Math.min(r.failed_at + 3, Math.max(end, r.failed_at)) : end;
  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => setNow((n) => Math.min(n + 1, stop)), 150);
    return () => clearInterval(t);
  }, [playing, stop]);
  useEffect(() => { if (now >= stop) setPlaying(false); }, [now, stop]);
  if (!r) return <div className={inner}>No replay yet: run <code>python agents/prediction_lab.py</code>.</div>;

  const seen = (at: number | null): at is number => at !== null && now >= at;
  const data = r.points.filter((p) => p.s <= now);
  const lines = r.lines.filter((l) => l.s <= now).slice(-6);
  const alarm = r.alarm_at ?? r.false_alarm_at;
  const done = now >= stop;
  const marks = [
    { at: r.fault_started, label: "fault started", color: "var(--muted)" },
    { at: r.first_bad_log, label: "first bad log", color: "var(--warn)" },
    { at: alarm, label: "ALARM", color: "var(--accent)" },
    { at: r.failed_at, label: "FAILED", color: "var(--danger)" },
  ];
  let verdict = "No failure happened and no alarm was raised.";
  if (r.failed_at !== null) verdict = r.alarm_at !== null ? `Warned ${r.failed_at - r.alarm_at} s before the failure (${r.what_happened}).` : `Failed (${r.what_happened}) with no warning: this fault gives no earlier sign.`;
  else if (r.false_alarm_at !== null) verdict = "False alarm: nothing failed.";

  return (
    <div>
      <div className="mb-2 flex flex-wrap items-center gap-2">
        {(lab?.replay ?? []).map((x) => (
          <button className={`rounded-md border border-[var(--line)] px-3 py-1 text-xs font-bold ${x.kind === kind ? "bg-[var(--accent)] text-white" : "bg-[var(--panel)]"}`}
            key={x.kind} onClick={() => { setKind(x.kind); setNow(0); setPlaying(false); }} type="button">{kinds[x.kind] ?? x.kind}</button>
        ))}
        <button className="rounded-md bg-[var(--ink)] px-4 py-1 text-sm font-bold text-white" type="button"
          onClick={() => { if (done) setNow(0); setPlaying((p) => !p || done); }}>{playing ? "Pause" : done ? "Replay" : "▶ Play"}</button>
        <button className="rounded-md border border-[var(--line)] px-3 py-1 text-xs" type="button" onClick={() => { setPlaying(false); setNow(stop); }}>Skip to end</button>
        <span className="text-sm font-bold">second {now} of {stop}</span>
      </div>
      <div className="grid gap-2 xl:grid-cols-2">
        <div className={inner}>
          <div className="text-xs font-bold uppercase text-[var(--muted)]">Readings and risk (percent)</div>
          <ResponsiveContainer width="100%" height={230}>
            <LineChart data={data} margin={{ top: 16, right: 28, bottom: 0, left: -20 }}>
              <CartesianGrid stroke="var(--line)" strokeDasharray="3 3" />
              <XAxis dataKey="s" type="number" domain={[0, stop]} fontSize={11} />
              <YAxis domain={[0, 100]} allowDataOverflow fontSize={11} />
              <Tooltip />
              <Curve dataKey="mem" name="memory" stroke="#0b6f68" dot={false} isAnimationActive={false} />
              <Curve dataKey="cpu" name="CPU" stroke="#9a8c73" dot={false} isAnimationActive={false} />
              <Curve dataKey="risk" name="failure risk" stroke="#b42318" strokeWidth={2} dot={false} isAnimationActive={false} />
              {marks.map((m) => (seen(m.at === null ? null : Math.floor(m.at))
                ? <ReferenceLine key={m.label} x={Math.floor(m.at as number)} stroke={m.color} label={{ value: m.label, fontSize: 10, position: "top", fill: m.color }} /> : null))}
            </LineChart>
          </ResponsiveContainer>
          <div className="text-xs text-[var(--muted)]">green memory · tan CPU · red failure risk · alarm when risk stays at or above {Math.round(r.threshold * 100)}% for 3 s</div>
        </div>
        <div className={inner}>
          <div className="text-xs font-bold uppercase text-[var(--muted)]">1. Logs arriving</div>
          <div className="min-h-[120px]">{lines.map((l) => <div className="font-mono text-xs" key={l.line} style={{ color: l.level === "INFO" ? undefined : "var(--danger)" }}>t={l.s}s [{l.level}] {l.text}</div>)}</div>
          <div className="mt-2 text-sm"><b>2. Anomaly in logs:</b> {seen(r.first_bad_log) ? `first warning/error at second ${r.first_bad_log}` : "none so far"}</div>
          <div className="mt-1 text-sm"><b>3. Prediction:</b> {seen(alarm) ? <b style={{ color: "var(--danger)" }}>failure expected soon: alarm raised at second {alarm}</b> : "no alarm"}</div>
          {seen(alarm) && r.why.length ? <div className="mt-1 text-sm"><b>Why:</b> {r.why.join("; ")}.</div> : null}
          {!done && data[data.length - 1]?.eta ? <div className="mt-1 text-sm font-bold" style={{ color: "var(--warn)" }}>Time to failure: {data[data.length - 1].eta}</div> : null}
          {done ? <div className="mt-2 rounded-md border-2 p-2 text-sm font-black" style={{ borderColor: r.alarm_at !== null || r.failed_at === null ? "var(--accent)" : "var(--danger)" }}>{verdict}</div> : null}
        </div>
      </div>
      {seen(alarm) ? <div className="mt-2"><div className="mb-1 text-sm font-bold">4. Recommendation</div><Actions actions={r.actions} /></div> : null}
      <div className="mt-2 text-xs text-[var(--muted)]">Recorded run replayed at about 7x speed, not live. Real container readings from a toy service; the fault was triggered on purpose. The model never saw this run (first test run of each kind, not hand-picked).{lab?.metrics ? ` Across all ${lab.metrics.test_runs} test runs: ${lab.metrics.model.warned_before} of ${lab.metrics.model.failures} failures warned, and ${lab.metrics.model.healthy_runs_with_false_alarm} healthy runs had a false alarm.` : ""}</div>
    </div>
  );
}

function StoryCard({ n, title, agent, children }: { n: number; title: string; agent: string; children: ReactNode }) {
  return (
    <div className={inner}>
      <div className="mb-1 flex flex-wrap items-baseline justify-between gap-2">
        <b>{n}. {title}</b><span className="text-xs text-[var(--muted)]">{agent}</span>
      </div>
      {children}
    </div>
  );
}

function RealStory() {
  const s = useApi<Story>("/api/story");
  if (!s) return <div className={inner}>No story yet: run <code>python agents/run_demo.py</code>.</div>;
  const f = s.prediction.item;
  const i = s.incident.item;
  return (
    <div className="grid gap-2">
      <div className="text-sm">{s.note} Server <b>{s.server}</b>, as of <b>{s.as_of.slice(0, 16)}</b>.</div>
      <div className="rounded-md border-2 p-2 text-sm" style={{ borderColor: "var(--warn)" }}>
        <b>This case was picked because it came true.</b> Of the {s.selection.shown} strongest BGL forecasts, {s.selection.came_true} came true. Across all High-risk forecasts: {s.selection.came_true_by_tier.High}; Medium: {s.selection.came_true_by_tier.Medium}.
      </div>
      <StoryCard n={1} title="Raw logs" agent={s.logs.agent}>
        <div className="mb-1 text-sm">{s.logs.read.toLocaleString("en-US")} lines (BGL.log {s.logs.from_line}-{s.logs.to_line}), {s.logs.on_server.toLocaleString("en-US")} from this server.</div>
        {s.logs.lines.map((c) => <Line c={c} key={c.lineStart} />)}
      </StoryCard>
      <StoryCard n={2} title="Anomaly detected" agent={s.anomalies.agent}>
        {s.anomalies.missing ? <div className="text-sm">{s.anomalies.missing}</div> : s.anomalies.items.map((a) => (
          <div className="text-sm" key={a.window_start + a.type}>
            <b style={{ color: color[a.severity] }}>{a.severity.toUpperCase()}</b> · <b>{a.story.what}</b> · {a.why} · {a.story.when}
            {a.evidence.slice(0, 3).map((c) => <Line c={c} key={c.lineStart} />)}
          </div>
        ))}
      </StoryCard>
      <StoryCard n={3} title="Incident" agent={s.incident.agent}>
        {i ? <div className="text-sm">{i.summary} <b>Could mean:</b> {i.meaning} <b>Root-cause candidate:</b> {i.root_cause} ({i.root_cause_note}). <b>Found by:</b> {i.agents.join(" + ")}.</div> : <div className="text-sm">{s.incident.missing}</div>}
        {i ? <div className="mt-2"><EvidenceGraph g={i.graph} /></div> : null}
        {s.incident.agreed.length ? <div className="mt-1 text-xs"><b>Elsewhere this week, {s.incident.agreed.length} incidents were seen by both the Log Analysis Agent and model D</b>, for example: {s.incident.agreed[0]}</div> : null}
      </StoryCard>
      <Cascade />
      <StoryCard n={4} title="Risk prediction" agent={s.prediction.agent}>
        <div className="text-sm"><b style={{ color: tierColor[f.tier] }}>{f.tier.toUpperCase()} RISK</b> · chance {Math.round((f.probability ?? 0) * 100)}% of another failure in the {f.horizon}. <b>Why:</b> {f.why.map((w) => w.text).join("; ")}.</div>
        <div className="mt-1 text-xs" style={{ color: "var(--warn)" }}>Be careful: errors were already loud when this was raised, so it predicts that trouble continues. On BGL, precision is only {(s.prediction.metrics.precision * 100).toFixed(1)}% and High-risk forecasts came true {s.prediction.metrics.came_true_by_tier.High}.</div>
        <Verdict dataset="BGL" f={f} />
      </StoryCard>
      <StoryCard n={5} title="Recommended action" agent="Recommendation Agent"><Actions actions={f.actions} /></StoryCard>
      <StoryCard n={6} title="What really happened" agent={s.outcome.agent}>
        <div className="text-sm font-bold" style={{ color: s.outcome.failed ? "var(--danger)" : "var(--muted)" }}>
          {s.outcome.failed ? `${s.outcome.alerts} labelled alerts on ${s.server}, the first ${s.outcome.first_after_minutes} min after the forecast.` : "No labelled alert followed."}
        </div>
        {s.outcome.lines.map((c) => <Line c={c} key={c.lineStart} />)}
      </StoryCard>
    </div>
  );
}

type LiveState = {
  run: number; kafka: boolean; kind?: string; lines?: string[]; finished?: boolean; oom_killed?: boolean; exit_code?: number;
  findings?: { s: number; what: string }[]; risk?: { s: number; risk: number; mem: number; cpu: number; threshold: number; alarm: boolean; why?: string[]; eta?: string | null }[];
  incident?: { alarms: number; agents: string[]; first: string } | null; actions?: Action[];
};

function LiveKafka() {
  const [d, setD] = useState<LiveState | null>(null);
  useEffect(() => {
    let on = true;
    const load = () => fetch("/api/live").then((r) => (r.ok ? r.json() : null)).then((x) => on && x && setD(x)).catch(() => {});
    void load();
    const t = setInterval(load, 1000);
    return () => { on = false; clearInterval(t); };
  }, []);
  const how = <div className="text-sm">Start a run in a terminal: <code>python agents/live.py memory_leak</code></div>;
  if (!d) return <div className={inner}>Connecting…</div>;
  if (!d.kafka) return <div className={inner}>Kafka is not running. Start it: <code>cd pipeline; docker compose --env-file ../.env up -d kafka</code></div>;
  if (!d.run) return <div className={inner}>{how}</div>;
  const risk = d.risk ?? [];
  const alarm = risk.find((r) => r.alarm);
  const last = risk[risk.length - 1];
  const agent = (n: number, name: string, topic: string, children: ReactNode) => (
    <div className={inner}><div className="mb-1 flex justify-between gap-2"><b className="text-sm">{n}. {name}</b><code className="text-xs text-[var(--muted)]">{topic}</code></div>{children}</div>
  );
  return (
    <div>
      <div className="mb-2 flex flex-wrap items-center gap-3 text-sm">
        <b style={{ color: d.finished ? "var(--muted)" : "var(--danger)" }}>{d.finished ? "FINISHED" : "● LIVE"}</b>
        <span>{kinds[d.kind ?? ""] ?? d.kind} · second {last?.s ?? 0}{last ? ` · memory ${last.mem}% · CPU ${last.cpu}% · failure risk ${last.risk}%` : ""}</span>
        {!d.finished && last?.eta ? <b style={{ color: "var(--warn)" }}>Time to failure: {last.eta}</b> : null}
        {d.finished ? <b>{d.oom_killed ? "container killed: out of memory" : d.exit_code ? "service crashed" : "service stopped normally"}</b> : null}
      </div>
      <div className={`${inner} mb-2`}>
        <ResponsiveContainer width="100%" height={200}>
          <LineChart data={risk} margin={{ top: 16, right: 28, bottom: 0, left: -20 }}>
            <CartesianGrid stroke="var(--line)" strokeDasharray="3 3" />
            <XAxis dataKey="s" type="number" domain={[0, "dataMax"]} fontSize={11} />
            <YAxis domain={[0, 100]} allowDataOverflow fontSize={11} />
            <Tooltip />
            <Curve dataKey="mem" name="memory" stroke="#0b6f68" dot={false} isAnimationActive={false} />
            <Curve dataKey="cpu" name="CPU" stroke="#9a8c73" dot={false} isAnimationActive={false} />
            <Curve dataKey="risk" name="failure risk" stroke="#b42318" strokeWidth={2} dot={false} isAnimationActive={false} />
            {alarm ? <ReferenceLine x={alarm.s} stroke="var(--accent)" label={{ value: "ALARM", fontSize: 10, position: "top" }} /> : null}
          </LineChart>
        </ResponsiveContainer>
      </div>
      <div className="grid gap-2 xl:grid-cols-2">
        {agent(1, "Collector: log lines", "lab.raw", <div>{d.lines?.map((l) => <div className="font-mono text-xs" key={l}>{l}</div>)}</div>)}
        {agent(2, "Detector agent", "lab.findings", d.findings?.length ? <div>{d.findings.map((f, i) => <div className="text-xs" key={i}>second {f.s}: {f.what}</div>)}</div> : <div className="text-xs">nothing unusual yet</div>)}
        {agent(3, "Predictor agent", "lab.risk", alarm ? <div className="text-sm"><b style={{ color: "var(--danger)" }}>failure expected soon: alarm raised at second {alarm.s}</b><div>Why: {alarm.why?.join("; ")}</div></div> : <div className="text-xs">no alarm</div>)}
        {agent(4, "Correlation agent", "lab.incidents", d.incident ? <div className="text-sm">{d.incident.alarms} signal(s) from {d.incident.agents.join(" + ")}, first: {d.incident.first}</div> : <div className="text-xs">no incident</div>)}
      </div>
      {d.actions?.length ? <div className="mt-2"><div className="mb-1 text-sm font-bold">5. Recommendation agent <code className="text-xs text-[var(--muted)]">lab.actions</code></div><Actions actions={d.actions} /></div> : null}
      <div className="mt-2 text-xs text-[var(--muted)]">Each agent is its own process; they exchange messages only through Kafka. Live for the lab service only. The fault is triggered on purpose.</div>
    </div>
  );
}

function Cascade() {
  const d = useApi<{ incidents: Incident[] }>("/api/incidents/Synthetic");
  const x = d?.incidents.find((i) => i.chain.length > 1);
  if (!x) return null;
  return (
    <details className={inner}>
      <summary className="cursor-pointer text-sm"><b style={{ color: "var(--warn)" }}>SYNTHETIC example:</b> one root cause, several services (the real case above involves one server)</summary>
      <div className="mt-2 text-sm">{x.summary}</div>
      <div className="mt-2"><Flow chain={x.chain} edges={x.edges} /></div>
      <div className="mt-2"><EvidenceGraph g={x.graph} /></div>
      <div className="mt-2"><Actions actions={x.actions} /></div>
    </details>
  );
}

type Health = { items: { name: string; status: string; reason: string; as_of: string; section: string }[]; hidden: number; counts: Record<string, number>; note: string };
const healthColor: Record<string, string> = { Incident: "var(--danger)", "At risk": "var(--warn)", Watch: "var(--muted)", Healthy: "var(--accent)" };

export function ServiceHealth({ dataset }: { dataset: DatasetId }) {
  const [src, setSrc] = useState("");
  useEffect(() => setSrc(""), [dataset]);
  const name = src || names[dataset];
  const h = useApi<Health>(`/api/health/${name}`);
  return (
    <Section title="Service health and risk" hint="click a tile to see the evidence">
      <Pick value={name} options={["BGL", "OpenStack", "HDFS"]} onPick={setSrc} />
      {h ? (
        <>
          <div className="mb-2 flex flex-wrap gap-3 text-sm">{Object.entries(h.counts).map(([k, v]) => <span key={k}><span style={{ color: healthColor[k] }}>● </span><b>{v}</b> {k.toLowerCase()}</span>)}</div>
          <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
            {h.items.map((x) => (
              <a className={`${inner} block text-xs no-underline`} href={`#${x.section}`} key={x.name} style={{ borderLeft: `6px solid ${healthColor[x.status]}` }}>
                <div className="flex justify-between gap-2"><b className="text-sm text-[var(--ink)]">{x.name}</b><b style={{ color: healthColor[x.status] }}>{x.status}</b></div>
                <div className="mt-1 text-[var(--ink)]">{x.reason}</div>
                <div className="mt-1 text-[var(--muted)]">as of {x.as_of}</div>
              </a>
            ))}
          </div>
          <div className="mt-2 text-xs text-[var(--muted)]">{h.hidden ? `${h.hidden} more not shown (worst first). ` : ""}{h.note}</div>
        </>
      ) : <div className={inner}>Loading…</div>}
    </Section>
  );
}

export function EndToEnd() {
  const [tab, setTab] = useState<"replay" | "live" | "story">("replay");
  const label = { replay: "Replay: warning before failure", live: "Live (Kafka)", story: "Real logs (BGL): one case, step by step" };
  return (
    <div id="end-to-end">
      <Section title="End to end: logs → anomalies → prediction → recommendation" hint="click an agent to see its details below">
        <Workflow />
        <div className="my-3 flex flex-wrap gap-2">
          {(["replay", "live", "story"] as const).map((t) => (
            <button className={`rounded-md border border-[var(--line)] px-4 py-2 text-sm font-black ${t === tab ? "bg-[var(--accent)] text-white" : "bg-[var(--panel)]"}`} key={t} onClick={() => setTab(t)} type="button">{label[t]}</button>
          ))}
        </div>
        {tab === "replay" ? <LiveReplay /> : tab === "live" ? <LiveKafka /> : <RealStory />}
      </Section>
    </div>
  );
}
