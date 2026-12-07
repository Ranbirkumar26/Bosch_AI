from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXTERNAL = ROOT / "data" / "external"

SEARCH_PATTERNS = {
    "openstack_kalaki": [
        "OpenStack/**/*.log",
        "loghub/OpenStack/**/*.log",
        "openstack/**/*.log",
        "Kalaki/**/*.log",
        "**/*openstack*.log",
    ],
    "loghub_hdfs": ["loghub/HDFS/**/*.log", "HDFS/**/*.log", "**/*HDFS*.log"],
    "loghub_bgl": ["loghub/BGL/**/*.log", "BGL/**/*.log", "**/*BGL*.log"],
    "ait_openstack": [
        "anomaly-detection-log-datasets/**/*.log",
        "anomaly-detection-log-datasets/**/*.csv",
    ],
}


def import_external_dataset(source: str, max_lines: int) -> tuple[str, str]:
    for pattern in SEARCH_PATTERNS.get(source, []):
        for path in EXTERNAL.glob(pattern):
            if path.is_file() and _is_log_data_file(path) and path.stat().st_size > 0 and path.stat().st_size < 50_000_000:
                text = _read_limited(path, max_lines)
                if text.strip():
                    return path.name, text
    raise FileNotFoundError(
        f"No local {source} dataset found under data/external. Run scripts/fetch_datasets.sh or upload a file."
    )


def _read_limited(path: Path, max_lines: int) -> str:
    lines: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for idx, line in enumerate(handle, start=1):
            if idx > max_lines:
                break
            lines.append(line.rstrip("\n"))
    return "\n".join(lines)


def _is_log_data_file(path: Path) -> bool:
    return path.suffix.lower() in {".log", ".csv", ".json", ".jsonl", ".txt"}
