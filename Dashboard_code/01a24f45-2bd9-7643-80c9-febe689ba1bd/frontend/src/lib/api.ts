export type DatasetId = "hdfs" | "openstack" | "bgl";

export type MilestoneDashboard = {
  dataset: {
    id: DatasetId;
    name: string;
    rawFilename: string;
    structuredFilename: string;
  };
  summary: {
    totalLogLines: number;
    timeRangeCovered: string;
    startTime: string | null;
    endTime: string | null;
    uniqueServicesComponents: number;
    infoCount: number;
    warningErrorCount: number;
    infoWarningErrorRatio: string;
  };
  rawStructuredSamples: ParserSample[];
  keyServices: CountPoint[];
  topWarningErrorEvents: WarningEventTemplate[];
  trends: TrendBucket[];
  architecture: ArchitectureTier[];
  productionToolchain: PipelineTool[];
};

export type ParserSample = {
  lineId: number;
  raw: string;
  timestamp: string;
  component: string;
  eventId: string;
  content: string;
  level: string;
};

export type CountPoint = {
  name: string;
  count: number;
};

export type WarningEventTemplate = {
  eventId: string;
  eventTemplate: string;
  count: number;
  levelMix: string;
};

export type TrendBucket = {
  bucket: number;
  label: string;
  volume: number;
  warningError: number;
};

export type ArchitectureTier = {
  name: string;
  scope: string;
  agents: string[];
  output: string;
};

export type PipelineTool = {
  name: string;
  stage: string;
  role: string;
  output: string;
};

const apiBase = import.meta.env.VITE_API_URL ?? "";

async function parseJson<T>(response: Response): Promise<T> {
  const payload = await response.json();
  if (!response.ok) {
    const detail = payload.detail;
    const message = detail?.message ?? "Request failed.";
    throw new Error(message);
  }
  return payload as T;
}

export async function getMilestoneDashboard(datasetId: DatasetId): Promise<MilestoneDashboard> {
  const response = await fetch(`${apiBase}/api/milestone1/${datasetId}`);
  return parseJson<MilestoneDashboard>(response);
}
