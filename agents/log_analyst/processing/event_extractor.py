"""Event template extraction (Drain-style).

Pipeline for one message:
  1. collapse whitespace
  2. MASK variable parts (IPs, UUIDs, numbers, node names ...) with "<*>"
  3. group masked messages with Drain  -> template, e.g. "Receiving block blk_<*>"
  4. event_id = stable id of the final template string (E1, E2, ...) via a registry
  5. parameters = the text that filled each <*> slot of the template

Backends
  * Drain3 (pip install drain3) is used when available.
  * A small built-in Drain-style implementation (MiniDrain) is used otherwise, so the
    project runs anywhere and can be tested offline. Both expose learn()/match().

Efficiency: Drain only sees UNIQUE masked messages (millions of lines usually
collapse to a few thousand), which is what makes full-size files practical.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

from config.dataset_configs import COMMON_MASKS, DatasetConfig
from processing.cleaner import collapse_whitespace

log = logging.getLogger(__name__)

WILDCARD = "<*>"
EMPTY_TEMPLATE = "<EMPTY>"


# ----------------------------------------------------------------------------
class Masker:
    """Replace variable substrings by <*>. Results are cached per message."""

    def __init__(self, cfg: DatasetConfig, extra: Iterable[str] = ()):
        patterns = tuple(cfg.extra_masks) + tuple(extra) + COMMON_MASKS  # specific first
        self._rx = [re.compile(p) for p in patterns]
        self._cache: Dict[str, str] = {}

    def __call__(self, text: str) -> str:
        out = self._cache.get(text)
        if out is None:
            out = collapse_whitespace(text)
            for rx in self._rx:
                out = rx.sub(WILDCARD, out)
            if len(self._cache) < 3_000_000:
                self._cache[text] = out
        return out


# ----------------------------------------------------------------------------
def _has_digit(token: str) -> bool:
    return any(ch.isdigit() for ch in token)


class MiniDrain:
    """Minimal Drain: group by (token count, first token), then by token similarity."""

    name = "mini-drain"

    def __init__(self, sim_th: float = 0.5):
        self.sim_th = sim_th
        self._groups: Dict[tuple, List[int]] = {}
        self._tokens: Dict[int, List[str]] = {}
        self._size: Dict[int, int] = {}
        self._next = 1

    @staticmethod
    def _key(tokens: List[str]) -> tuple:
        first = tokens[0]
        return (len(tokens), WILDCARD if _has_digit(first) else first)

    def _best(self, tokens: List[str]) -> Optional[int]:
        best, best_sim, best_params = None, -1.0, -1
        n = len(tokens)
        for cid in self._groups.get(self._key(tokens), ()):
            same = params = 0
            for t, s in zip(self._tokens[cid], tokens):
                if t == WILDCARD:
                    params += 1
                elif t == s:
                    same += 1
            sim = same / n
            if sim > best_sim or (sim == best_sim and params > best_params):
                best, best_sim, best_params = cid, sim, params
        return best if best is not None and best_sim >= self.sim_th else None

    def learn(self, text: str) -> int:
        tokens = text.split()
        cid = self._best(tokens)
        if cid is None:
            cid = self._next
            self._next += 1
            self._tokens[cid] = list(tokens)
            self._size[cid] = 1
            self._groups.setdefault(self._key(tokens), []).append(cid)
        else:
            tpl = self._tokens[cid]
            for i, s in enumerate(tokens):
                if tpl[i] != s:
                    tpl[i] = WILDCARD
            self._size[cid] += 1
        return cid

    def match(self, text: str) -> Optional[Tuple[int, str]]:
        tokens = text.split()
        cid = self._best(tokens)
        return None if cid is None else (cid, " ".join(self._tokens[cid]))


class Drain3Backend:
    """Thin adapter around the drain3 package (imported lazily)."""

    name = "drain3"

    def __init__(self, sim_th: float = 0.5, depth: int = 4):
        from drain3 import TemplateMiner  # ImportError -> caller falls back
        from drain3.template_miner_config import TemplateMinerConfig

        cfg = TemplateMinerConfig()
        cfg.drain_sim_th = sim_th
        cfg.drain_depth = depth
        cfg.profiling_enabled = False
        self._tm = TemplateMiner(config=cfg)

    def learn(self, text: str) -> int:
        return self._tm.add_log_message(text)["cluster_id"]

    def match(self, text: str) -> Optional[Tuple[int, str]]:
        cluster = self._tm.match(text, full_search_strategy="fallback")
        return None if cluster is None else (cluster.cluster_id, cluster.get_template())


# ----------------------------------------------------------------------------
class TemplateRegistry:
    """template string -> stable event id. Persist it to keep ids across runs."""

    def __init__(self, mapping: Optional[Dict[str, str]] = None):
        self.mapping: Dict[str, str] = dict(mapping or {})
        nums = [int(v[1:]) for v in self.mapping.values() if v[1:].isdigit()]
        self._next = (max(nums) if nums else 0) + 1

    def id_for(self, template: str) -> str:
        eid = self.mapping.get(template)
        if eid is None:
            eid = f"E{self._next}"
            self._next += 1
            self.mapping[template] = eid
        return eid

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.mapping, indent=1, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "TemplateRegistry":
        p = Path(path)
        return cls(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else cls()


class TemplateExtractor:
    def __init__(self, backend: str = "auto", sim_th: float = 0.5, depth: int = 4,
                 registry: Optional[TemplateRegistry] = None):
        self.registry = registry or TemplateRegistry()
        self.backend = self._make_backend(backend, sim_th, depth)

    @staticmethod
    def _make_backend(backend: str, sim_th: float, depth: int):
        if backend in ("auto", "drain3"):
            try:
                return Drain3Backend(sim_th, depth)
            except ImportError:
                if backend == "drain3":
                    raise
                log.warning("drain3 is not installed -> using the built-in MiniDrain backend")
        return MiniDrain(sim_th)

    @property
    def backend_name(self) -> str:
        return self.backend.name

    def fit(self, masked_texts: Iterable[str]) -> None:
        for text in masked_texts:
            if text:
                self.backend.learn(text)

    def assign(self, masked_text: str) -> Tuple[str, str]:
        """(event_id, template) for a masked message, learning it if still unseen."""
        if not masked_text:
            return self.registry.id_for(EMPTY_TEMPLATE), EMPTY_TEMPLATE
        hit = self.backend.match(masked_text)
        if hit is None:
            self.backend.learn(masked_text)
            hit = self.backend.match(masked_text)
        template = hit[1] if hit else masked_text
        return self.registry.id_for(template), template


# ----------------------------------------------------------------------------
_regex_cache: Dict[str, re.Pattern] = {}


def extract_parameters(template: str, message: str) -> Dict[str, str]:
    """Values that filled the <*> slots: {"p1": ..., "p2": ...} (INFERRED, not parsed)."""
    if WILDCARD not in template:
        return {}
    rx = _regex_cache.get(template)
    if rx is None:
        rx = re.compile("^" + "(.*?)".join(re.escape(p) for p in template.split(WILDCARD)) + "$", re.DOTALL)
        _regex_cache[template] = rx
    m = rx.match(message)
    return {f"p{i}": v for i, v in enumerate(m.groups(), 1)} if m else {}


def annotate_events(df: pd.DataFrame, cfg: DatasetConfig, extractor: Optional[TemplateExtractor] = None,
                    masker: Optional[Masker] = None) -> Tuple[pd.DataFrame, TemplateExtractor]:
    """Fill event_id / event_template / parameters for every successfully parsed row."""
    masker = masker or Masker(cfg)
    extractor = extractor or TemplateExtractor()
    df = df.copy()
    ok = df["parse_status"] != "failed"
    messages = df.loc[ok, "message"].fillna("")

    masked = messages.map(masker)
    unique_masked = masked.drop_duplicates().tolist()  # first-seen order -> deterministic ids
    extractor.fit(unique_masked)
    assigned = {m: extractor.assign(m) for m in unique_masked}
    log.info("%d rows, %d unique masked messages, %d templates (backend=%s)",
             int(ok.sum()), len(unique_masked), len({t for _, t in assigned.values()}), extractor.backend_name)

    df["event_id"] = None
    df["event_template"] = None
    df.loc[ok, "event_id"] = masked.map(lambda m: assigned[m][0])
    df.loc[ok, "event_template"] = masked.map(lambda m: assigned[m][1])

    params_cache: Dict[str, dict] = {}
    out = []
    for msg, m in zip(messages.tolist(), masked.tolist()):
        p = params_cache.get(msg)
        if p is None:
            p = extract_parameters(assigned[m][1], collapse_whitespace(msg))
            params_cache[msg] = p
        out.append(p)
    df["parameters"] = [{} for _ in range(len(df))]
    df.loc[ok, "parameters"] = pd.Series(out, index=messages.index)
    return df, extractor


def build_template_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["event_id", "event_template", "count", "pct", "first_seen", "last_seen",
            "n_components", "top_severity", "example_line_no", "example_message"]
    ok = df[df["event_id"].notna()]
    if ok.empty:
        return pd.DataFrame(columns=cols)
    t = ok.groupby("event_id", sort=False).agg(
        event_template=("event_template", "first"),
        count=("line_no", "size"),
        first_seen=("timestamp", "min"),
        last_seen=("timestamp", "max"),
        n_components=("component", "nunique"),
        top_severity=("severity", lambda s: s.mode().iat[0]),
        example_line_no=("line_no", "first"),
        example_message=("raw_message", "first"),
    ).reset_index()
    t["pct"] = 100.0 * t["count"] / len(ok)
    return t.sort_values("count", ascending=False).reset_index(drop=True)[cols]
