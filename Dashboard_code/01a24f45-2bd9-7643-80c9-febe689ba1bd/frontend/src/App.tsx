import {
  Activity,
  AlertTriangle,
  BarChart3,
  BookOpen,
  Database,
  FileCode2,
  GitBranch,
  Layers3,
  RefreshCw,
  Table2
} from "lucide-react";
import { type ReactNode, useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";
import { AnomalyDetection, EndToEnd, ServiceHealth, AskLogs, Evaluator, Incidents, PipelineStatus, RiskForecast, ServerTrends, TeamModels } from "./components/Analysis";
import { Brand } from "./components/Brand";
import {
  type ArchitectureTier,
  type DatasetId,
  getMilestoneDashboard,
  type MilestoneDashboard,
  type ParserSample
} from "./lib/api";

const datasets: Array<{ id: DatasetId; label: string; detail: string }> = [
  { id: "hdfs", label: "HDFS", detail: "HDFS_2k.log" },
  { id: "openstack", label: "OpenStack", detail: "OpenStack_2k.log" },
  { id: "bgl", label: "BGL", detail: "BGL_2k.log" }
];

const requiredProductionToolchain: MilestoneDashboard["productionToolchain"] = [
  {
    name: "Vector",
    stage: "Collection and transforms",
    role: "Parses raw logs, masks sensitive fields, enriches records, and ships structured events into Kafka.",
    output: "Parsed and masked log events ready for streaming"
  },
  {
    name: "Kafka",
    stage: "Streaming backbone",
    role: "Handles high-volume log firehose, replay, partitioning, and decoupled consumers for ingestion and analytics.",
    output: "Durable log stream with replay and consumer groups"
  },
  {
    name: "Elasticsearch",
    stage: "Search and storage",
    role: "Indexes structured logs for filtering, aggregations, dashboards, and retrieval over historical incidents.",
    output: "Searchable logs and retrieval-ready incident documents"
  },
  {
    name: "RAG",
    stage: "Natural language analysis",
    role: "Answers from agent findings, adds Elasticsearch full-text matches and counts, and cites source log lines.",
    output: "Evidence-cited answers, incident summaries, and analyst queries"
  }
];

type LoadState = "loading" | "ready" | "error";

export function App() {
  const [selectedDataset, setSelectedDataset] = useState<DatasetId>("bgl");
  const [dashboard, setDashboard] = useState<MilestoneDashboard | null>(null);
  const [status, setStatus] = useState<LoadState>("loading");
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;
    setStatus("loading");
    setError("");

    getMilestoneDashboard(selectedDataset)
      .then((payload) => {
        if (cancelled) return;
        setDashboard(payload);
        setStatus("ready");
      })
      .catch((caught) => {
        if (cancelled) return;
        setStatus("error");
        setError(caught instanceof Error ? caught.message : "Dashboard load failed.");
      });

    return () => {
      cancelled = true;
    };
  }, [selectedDataset]);

  const selectedMeta = useMemo(
    () => datasets.find((dataset) => dataset.id === selectedDataset) ?? datasets[0],
    [selectedDataset]
  );

  return (
    <main className="min-h-screen bg-[var(--bg)] px-4 py-4 text-[var(--ink)] md:px-6 lg:px-8">
      <header className="mb-5 flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
        <div className="flex flex-col gap-3">
          <Brand />
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.18em] text-[var(--accent)]">
              Detect, correlate, predict, recommend
            </p>
            <h1 className="mt-1 text-3xl font-black tracking-normal text-[var(--ink)] md:text-4xl">
              LogPulse incident intelligence
            </h1>
          </div>
        </div>

        <div className="rounded-lg border border-[var(--line)] bg-[var(--surface)] p-2 shadow-sm">
          <div className="grid grid-cols-3 gap-2">
            {datasets.map((dataset) => (
              <button
                className={`rounded-md px-4 py-3 text-left transition ${
                  selectedDataset === dataset.id
                    ? "bg-[var(--accent)] text-white"
                    : "bg-[var(--panel)] text-[var(--ink)] hover:bg-[var(--panel-strong)]"
                }`}
                key={dataset.id}
                onClick={() => setSelectedDataset(dataset.id)}
                type="button"
              >
                <span className="block text-sm font-extrabold">{dataset.label}</span>
                <span className={`block text-xs ${selectedDataset === dataset.id ? "text-white/80" : "text-[var(--muted)]"}`}>
                  {dataset.detail}
                </span>
              </button>
            ))}
          </div>
        </div>
      </header>

      {status === "error" ? (
        <div className="mb-5 flex items-start gap-3 rounded-lg border border-[var(--danger-soft)] bg-[var(--danger-bg)] p-4 text-[var(--danger)]">
          <AlertTriangle size={18} />
          <span>{error}</span>
        </div>
      ) : null}

      {status === "loading" ? (
        <div className="grid min-h-[420px] place-items-center rounded-lg border border-dashed border-[var(--line)] bg-[var(--surface)] text-[var(--muted)]">
          <div className="flex items-center gap-3">
            <RefreshCw className="animate-spin" size={18} />
            Loading {selectedMeta.label} exploration data
          </div>
        </div>
      ) : null}

      {dashboard && status === "ready" ? <DashboardView dashboard={dashboard} /> : null}
    </main>
  );
}

function DashboardView({ dashboard }: { dashboard: MilestoneDashboard }) {
  return (
    <div className="grid gap-5">
      <div className="flex flex-col gap-2 rounded-lg border border-[var(--line)] bg-[var(--surface)] p-4 shadow-sm md:flex-row md:items-center md:justify-between">
        <div>
          <p className="text-xs font-bold uppercase tracking-[0.18em] text-[var(--accent)]">Source files</p>
          <h2 className="mt-1 text-xl font-black">{dashboard.dataset.name}</h2>
        </div>
        <div className="grid gap-1 text-sm text-[var(--muted)] md:text-right">
          <span>{dashboard.dataset.rawFilename}</span>
          <span>{dashboard.dataset.structuredFilename}</span>
        </div>
      </div>

      <EndToEnd />
      <ServiceHealth dataset={dashboard.dataset.id} />
      <div id="pipeline"><PipelineStatus /></div>
      <details className="rounded-lg border border-[var(--line)] bg-[var(--surface)] p-4 shadow-sm">
        <summary className="cursor-pointer font-black">Data and pipeline details (parsing, services, trends, architecture)</summary>
        <div className="mt-4 grid gap-5">
          <DatasetSummaryCards dashboard={dashboard} />
          <RawStructuredView samples={dashboard.rawStructuredSamples} />
          <ServicesAndEvents dashboard={dashboard} />
          <TrendAndArchitecture dashboard={dashboard} />
          <ProductionToolchain dashboard={dashboard} />
        </div>
      </details>
      <div id="anomalies"><AnomalyDetection dataset={dashboard.dataset.id} /></div>
      <div id="risk"><RiskForecast dataset={dashboard.dataset.id} /></div>
      <div id="incidents"><Incidents dataset={dashboard.dataset.id} /></div>
      <ServerTrends dataset={dashboard.dataset.id} />
      <div id="evaluator"><Evaluator dataset={dashboard.dataset.id} /></div>
      <AskLogs dataset={dashboard.dataset.id} />
      <TeamModels />
    </div>
  );
}

function SectionShell({
  icon,
  title,
  children,
  action
}: {
  icon: ReactNode;
  title: string;
  children: ReactNode;
  action?: ReactNode;
}) {
  return (
    <section className="rounded-lg border border-[var(--line)] bg-[var(--surface)] p-4 shadow-sm">
      <div className="mb-4 flex flex-col gap-2 md:flex-row md:items-center md:justify-between">
        <div className="flex items-center gap-2">
          <div className="grid h-9 w-9 place-items-center rounded-md border border-[var(--line)] bg-[var(--panel)] text-[var(--accent)]">
            {icon}
          </div>
          <h2 className="text-lg font-black">{title}</h2>
        </div>
        {action}
      </div>
      {children}
    </section>
  );
}

function DatasetSummaryCards({ dashboard }: { dashboard: MilestoneDashboard }) {
  const cards = [
    {
      label: "Total log lines",
      value: formatNumber(dashboard.summary.totalLogLines),
      detail: dashboard.dataset.rawFilename,
      icon: <Database size={18} />
    },
    {
      label: "Time range covered",
      value: dashboard.summary.timeRangeCovered,
      detail: [dashboard.summary.startTime, dashboard.summary.endTime].filter(Boolean).join(" to "),
      icon: <Activity size={18} />
    },
    {
      label: "Unique services/components",
      value: formatNumber(dashboard.summary.uniqueServicesComponents),
      detail: "Derived from structured component fields",
      icon: <Layers3 size={18} />
    },
    {
      label: "Ratio of Info vs. Warning/Error events",
      value: dashboard.summary.infoWarningErrorRatio,
      detail: `${formatNumber(dashboard.summary.infoCount)} info, ${formatNumber(
        dashboard.summary.warningErrorCount
      )} warning/error`,
      icon: <AlertTriangle size={18} />
    }
  ];

  return (
    <SectionShell icon={<Database size={18} />} title="Dataset Summary Cards">
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
        {cards.map((card) => (
          <div className="rounded-lg border border-[var(--line)] bg-[var(--panel)] p-4" key={card.label}>
            <div className="mb-4 flex items-center justify-between gap-3">
              <span className="text-sm font-bold text-[var(--muted)]">{card.label}</span>
              <span className="grid h-8 w-8 place-items-center rounded-md bg-[var(--surface)] text-[var(--accent)]">
                {card.icon}
              </span>
            </div>
            <div className="text-2xl font-black tracking-normal">{card.value}</div>
            <div className="mt-2 min-h-10 text-sm leading-5 text-[var(--muted)]">{card.detail}</div>
          </div>
        ))}
      </div>
    </SectionShell>
  );
}

function RawStructuredView({ samples }: { samples: ParserSample[] }) {
  return (
    <SectionShell icon={<FileCode2 size={18} />} title="Raw vs. Structured Parser View">
      <div className="grid gap-4 xl:grid-cols-[0.95fr_1.25fr]">
        <div className="rounded-lg border border-[var(--line)] bg-[var(--code)] p-3 text-[var(--code-text)]">
          <div className="mb-3 flex items-center justify-between text-xs font-bold uppercase tracking-[0.14em] text-[var(--code-muted)]">
            <span>Raw .log lines</span>
            <span>5 lines</span>
          </div>
          <div className="grid gap-2">
            {samples.map((sample) => (
              <div className="grid grid-cols-[44px_minmax(0,1fr)] gap-3 rounded-md bg-white/5 px-3 py-2" key={sample.lineId}>
                <span className="font-mono text-xs text-[var(--code-muted)]">{sample.lineId}</span>
                <code className="break-words font-mono text-xs leading-5">{sample.raw}</code>
              </div>
            ))}
          </div>
        </div>

        <div className="overflow-hidden rounded-lg border border-[var(--line)]">
          <table className="w-full border-collapse text-left text-sm">
            <thead className="bg-[var(--panel-strong)] text-xs uppercase tracking-[0.12em] text-[var(--muted)]">
              <tr>
                <th className="px-3 py-3">Timestamp</th>
                <th className="px-3 py-3">Component</th>
                <th className="px-3 py-3">EventId</th>
                <th className="px-3 py-3">Content</th>
              </tr>
            </thead>
            <tbody>
              {samples.map((sample) => (
                <tr className="border-t border-[var(--line)] align-top" key={sample.lineId}>
                  <td className="px-3 py-3 font-mono text-xs text-[var(--muted)]">{sample.timestamp}</td>
                  <td className="px-3 py-3 font-semibold">{sample.component}</td>
                  <td className="px-3 py-3">
                    <span className="rounded-md bg-[var(--accent-soft)] px-2 py-1 text-xs font-bold text-[var(--accent)]">
                      {sample.eventId}
                    </span>
                  </td>
                  <td className="px-3 py-3 leading-5">{sample.content}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </SectionShell>
  );
}

function ServicesAndEvents({ dashboard }: { dashboard: MilestoneDashboard }) {
  return (
    <SectionShell icon={<BarChart3 size={18} />} title="Key Services & Top Events Chart">
      <div className="grid gap-4 xl:grid-cols-[1.05fr_1fr]">
        <div className="rounded-lg border border-[var(--line)] bg-[var(--panel)] p-4">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-sm font-black">Most active services/components</h3>
            <span className="text-xs text-[var(--muted)]">Top {dashboard.keyServices.length}</span>
          </div>
          <div className="h-[320px]">
            <ResponsiveContainer height="100%" width="100%">
              <BarChart data={dashboard.keyServices} layout="vertical" margin={{ left: 12, right: 18, top: 10, bottom: 10 }}>
                <CartesianGrid horizontal={false} stroke="var(--line)" />
                <XAxis type="number" stroke="var(--muted)" tick={{ fontSize: 12 }} />
                <YAxis
                  dataKey="name"
                  stroke="var(--muted)"
                  tick={{ fontSize: 11 }}
                  type="category"
                  width={170}
                />
                <Tooltip cursor={{ fill: "rgba(11,111,104,0.08)" }} />
                <Bar dataKey="count" fill="var(--accent)" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-lg border border-[var(--line)] bg-[var(--panel)] p-4">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-sm font-black">Top 5 frequent warning/error event templates</h3>
            <span className="text-xs text-[var(--muted)]">{dashboard.dataset.name}</span>
          </div>
          <div className="overflow-hidden rounded-lg border border-[var(--line)] bg-[var(--surface)]">
            <table className="w-full border-collapse text-left text-sm">
              <thead className="bg-[var(--panel-strong)] text-xs uppercase tracking-[0.12em] text-[var(--muted)]">
                <tr>
                  <th className="px-3 py-3">EventId</th>
                  <th className="px-3 py-3">Template</th>
                  <th className="px-3 py-3 text-right">Count</th>
                </tr>
              </thead>
              <tbody>
                {dashboard.topWarningErrorEvents.map((event) => (
                  <tr className="border-t border-[var(--line)] align-top" key={`${event.eventId}-${event.eventTemplate}`}>
                    <td className="px-3 py-3">
                      <span className="rounded-md bg-[var(--warn-soft)] px-2 py-1 text-xs font-bold text-[var(--warn)]">
                        {event.eventId}
                      </span>
                      <div className="mt-2 text-xs text-[var(--muted)]">{event.levelMix}</div>
                    </td>
                    <td className="px-3 py-3 leading-5">{event.eventTemplate}</td>
                    <td className="px-3 py-3 text-right text-lg font-black">{formatNumber(event.count)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </SectionShell>
  );
}

function TrendAndArchitecture({ dashboard }: { dashboard: MilestoneDashboard }) {
  return (
    <SectionShell icon={<GitBranch size={18} />} title="Baseline Volume & Error Trend Chart">
      <div className="grid gap-4 xl:grid-cols-[1.25fr_0.85fr]">
        <div className="rounded-lg border border-[var(--line)] bg-[var(--panel)] p-4">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-sm font-black">Volume and early warning/error spikes over time</h3>
            <span className="text-xs text-[var(--muted)]">{dashboard.trends.length} buckets</span>
          </div>
          <div className="h-[340px]">
            <ResponsiveContainer height="100%" width="100%">
              <LineChart data={dashboard.trends} margin={{ left: 4, right: 16, top: 10, bottom: 6 }}>
                <CartesianGrid stroke="var(--line)" strokeDasharray="3 3" />
                <XAxis dataKey="label" minTickGap={22} stroke="var(--muted)" tick={{ fontSize: 11 }} />
                <YAxis stroke="var(--muted)" tick={{ fontSize: 12 }} yAxisId="volume" />
                <YAxis orientation="right" stroke="var(--danger)" tick={{ fontSize: 12 }} yAxisId="errors" />
                <Tooltip />
                <Legend />
                <Line
                  dataKey="volume"
                  dot={false}
                  name="Log volume"
                  stroke="var(--accent)"
                  strokeWidth={3}
                  type="monotone"
                  yAxisId="volume"
                />
                <Line
                  dataKey="warningError"
                  name="Warning/Error events"
                  stroke="var(--danger)"
                  strokeWidth={3}
                  type="monotone"
                  yAxisId="errors"
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <ArchitectureDiagram tiers={dashboard.architecture} />
      </div>
    </SectionShell>
  );
}

function ProductionToolchain({ dashboard }: { dashboard: MilestoneDashboard }) {
  const tools =
    dashboard.productionToolchain && dashboard.productionToolchain.length > 0
      ? dashboard.productionToolchain
      : requiredProductionToolchain;

  return (
    <SectionShell
      action={
        <span className="text-xs font-bold uppercase tracking-[0.14em] text-[var(--muted)]">
          Vector -&gt; Kafka -&gt; Elasticsearch -&gt; RAG
        </span>
      }
      icon={<Table2 size={18} />}
      title="Required Open-Source Production Stack"
    >
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
        {tools.map((tool, index) => (
          <div className="rounded-lg border border-[var(--line)] bg-[var(--panel)] p-4" key={tool.name}>
            <div className="flex items-start justify-between gap-3">
              <div className="min-w-0">
                <span className="text-xs font-bold uppercase tracking-[0.14em] text-[var(--accent)]">
                  {tool.stage}
                </span>
                <h3 className="mt-2 text-lg font-black">{tool.name}</h3>
              </div>
              <span className="grid h-8 w-8 shrink-0 place-items-center rounded-md bg-[var(--surface)] text-xs font-black text-[var(--accent)]">
                {index + 1}
              </span>
            </div>
            <p className="mt-3 text-sm leading-5 text-[var(--muted)]">{tool.role}</p>
            <div className="mt-4 rounded-md border border-[var(--line)] bg-[var(--surface)] p-3">
              <div className="text-xs font-bold uppercase tracking-[0.12em] text-[var(--muted)]">Output</div>
              <div className="mt-1 text-sm font-semibold leading-5">{tool.output}</div>
            </div>
          </div>
        ))}
      </div>
    </SectionShell>
  );
}

function ArchitectureDiagram({ tiers }: { tiers: ArchitectureTier[] }) {
  return (
    <div className="rounded-lg border border-[var(--line)] bg-[var(--panel)] p-4">
      <div className="mb-3 flex items-center gap-2">
        <BookOpen size={18} className="text-[var(--accent)]" />
        <h3 className="text-sm font-black">3-tier Book → Page → Line multi-agent architecture</h3>
      </div>

      <div className="grid gap-3">
        {tiers.map((tier, index) => (
          <div className="grid gap-3" key={tier.name}>
            <div className="rounded-lg border border-[var(--line)] bg-[var(--surface)] p-4">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <div className="text-xl font-black">{tier.name}</div>
                  <div className="mt-1 text-sm font-semibold text-[var(--accent)]">{tier.scope}</div>
                </div>
                <span className="rounded-full bg-[var(--accent-soft)] px-3 py-1 text-xs font-bold text-[var(--accent)]">
                  Tier {index + 1}
                </span>
              </div>
              <div className="mt-3 grid gap-2">
                <MetaRow label="Agents" value={tier.agents.join(", ")} />
                <MetaRow label="Output" value={tier.output} />
              </div>
            </div>
            {index < tiers.length - 1 ? (
              <div className="flex justify-center text-xs font-bold uppercase tracking-[0.18em] text-[var(--muted)]">
                ↓
              </div>
            ) : null}
          </div>
        ))}
      </div>
    </div>
  );
}

function MetaRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="grid grid-cols-[74px_minmax(0,1fr)] gap-3 text-sm">
      <span className="font-bold text-[var(--muted)]">{label}</span>
      <span className="leading-5">{value}</span>
    </div>
  );
}

function formatNumber(value: number) {
  return new Intl.NumberFormat("en-US").format(value);
}
