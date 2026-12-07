from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone


def generate_synthetic_log(scenario: str, line_count: int, seed: int) -> tuple[str, list[int]]:
    random.seed(seed)
    if scenario == "hdfs_session":
        return _generate_hdfs(line_count)
    if scenario == "bgl_line":
        return _generate_bgl(line_count)
    if scenario == "cpu_memory_latency":
        return _generate_metrics(line_count)
    if scenario == "normal_noise":
        return _generate_normal(line_count)
    return _generate_openstack(line_count)


def _base_time() -> datetime:
    return datetime(2026, 12, 7, 9, 0, tzinfo=timezone.utc)


def _generate_openstack(line_count: int) -> tuple[str, list[int]]:
    lines: list[str] = []
    anomaly_start = max(12, line_count // 2)
    anomaly_lines = list(range(anomaly_start, anomaly_start + 5))
    for idx in range(1, line_count + 1):
        ts = (_base_time() + timedelta(seconds=idx * 20)).isoformat().replace("+00:00", "Z")
        if idx == anomaly_start:
            line = f"{ts} compute-01 nova-api INFO req-77 request_received boot instance vm-944"
        elif idx == anomaly_start + 1:
            line = f"{ts} controller nova-scheduler WARNING req-77 scheduler_selected_host compute-01 retry=2"
        elif idx == anomaly_start + 2:
            line = f"{ts} compute-01 nova-compute ERROR req-77 libvirtError failed to spawn instance vm-944"
        elif idx == anomaly_start + 3:
            line = f"{ts} compute-01 rabbitmq ERROR req-77 rpc_timeout nova-compute did not respond"
        elif idx == anomaly_start + 4:
            line = f"{ts} compute-01 nova-compute CRITICAL req-77 instance_error vm-944 state=ERROR"
        else:
            host = f"compute-{(idx % 4) + 1:02d}"
            line = f"{ts} {host} nova-compute INFO req-{1000 + idx} heartbeat ok cpu={25 + idx % 9}"
        lines.append(line)
    return "\n".join(lines), anomaly_lines


def _generate_hdfs(line_count: int) -> tuple[str, list[int]]:
    lines: list[str] = []
    anomaly_start = max(14, line_count // 2)
    anomaly_lines = list(range(anomaly_start, anomaly_start + 4))
    for idx in range(1, line_count + 1):
        ts = (_base_time() + timedelta(seconds=idx * 15)).isoformat().replace("+00:00", "Z")
        block = "blk_-900001" if anomaly_start <= idx <= anomaly_start + 3 else f"blk_{100000 + (idx % 40)}"
        if idx == anomaly_start:
            line = f"{ts} DataNode INFO {block} Receiving block from client"
        elif idx == anomaly_start + 1:
            line = f"{ts} DataNode WARNING {block} PacketResponder slow ack detected"
        elif idx == anomaly_start + 2:
            line = f"{ts} DataNode ERROR {block} ChecksumException while writing replica"
        elif idx == anomaly_start + 3:
            line = f"{ts} NameNode CRITICAL {block} Marking block corrupt after replica failure"
        else:
            line = f"{ts} DataNode INFO {block} Verification succeeded"
        lines.append(line)
    return "\n".join(lines), anomaly_lines


def _generate_bgl(line_count: int) -> tuple[str, list[int]]:
    lines: list[str] = []
    anomaly_start = max(17, line_count // 2)
    anomaly_lines = [anomaly_start, anomaly_start + 1, anomaly_start + 2]
    for idx in range(1, line_count + 1):
        ts = f"2005-06-03-15.{(idx // 60) % 60:02d}.{idx % 60:02d}.363779"
        node = f"R02-M1-N{idx % 4}-C:J{10 + idx % 5}-U{10 + idx % 7}"
        if idx == anomaly_start:
            line = f"{ts} {node} FATAL kernel panic machine check exception bank 4"
        elif idx == anomaly_start + 1:
            line = f"{ts} {node} ERROR fatal data storage interrupt detected"
        elif idx == anomaly_start + 2:
            line = f"{ts} {node} CRITICAL node card disabled after repeated parity faults"
        else:
            line = f"{ts} {node} INFO torus link status normal heartbeat={idx}"
        lines.append(line)
    return "\n".join(lines), anomaly_lines


def _generate_metrics(line_count: int) -> tuple[str, list[int]]:
    lines: list[str] = []
    anomaly_start = max(20, line_count // 2)
    anomaly_lines = list(range(anomaly_start, anomaly_start + 6))
    for idx in range(1, line_count + 1):
        ts = (_base_time() + timedelta(seconds=idx * 30)).isoformat().replace("+00:00", "Z")
        if anomaly_start <= idx <= anomaly_start + 5:
            cpu = 93 + idx % 5
            mem = 91 + idx % 6
            latency = 1800 + idx * 3
            level = "ERROR" if idx % 2 == 0 else "WARNING"
            msg = "resource saturation before request failures"
        else:
            cpu = 30 + idx % 8
            mem = 42 + idx % 6
            latency = 120 + idx % 20
            level = "INFO"
            msg = "service metrics normal"
        lines.append(
            f"{ts} compute-02 nova-compute {level} req-metric-{idx} {msg} cpu={cpu} memory={mem} latency={latency}"
        )
    return "\n".join(lines), anomaly_lines


def _generate_normal(line_count: int) -> tuple[str, list[int]]:
    lines = []
    for idx in range(1, line_count + 1):
        ts = (_base_time() + timedelta(seconds=idx * 30)).isoformat().replace("+00:00", "Z")
        lines.append(f"{ts} compute-{idx % 4:02d} nova-compute INFO req-{idx} normal heartbeat ok")
    return "\n".join(lines), []
