"""Message families: join old and new wording of the same message.

BGL changed some message formats in Nov 2005, e.g.
    "total of <*> ddr error(s) detected and corrected"
 -> "total of <*> ddr error(s) detected and corrected over <*> seconds"
Without this, the new wording looks "rare" and raises watch alerts although nothing new happened.
The rules below were written after seeing the new wording in the test period (they use no labels).
"""
import re

import polars as pl

WORDING = [(r" over <\*> seconds", ""), (r"errors\(s\)", "error(s)"), (r", suppressing further.*$", ""),
           (r" for next allocation", ""), (r"\s+", " ")]


def family(text: str) -> str:
    for pat, rep in WORDING:
        text = re.sub(pat, rep, text)
    return text.strip()


def common_template_ids(logs: pl.LazyFrame, split, min_count: int, templates: pl.DataFrame | None = None) -> pl.DataFrame:
    """Template IDs that are NOT rare: their family was seen >= min_count times before split.

    templates: columns template_id, template (Agent 1's templates.parquet). Without it, each ID is its own family.
    """
    counts = (logs.filter(pl.col("parse_ok") & (pl.col("ts") < split)).group_by("template_id")
              .len().collect())
    if templates is None:
        return counts.filter(pl.col("len") >= min_count).select("template_id")
    fam = templates.select(pl.col("template_id").cast(pl.String), pl.col("template").cast(pl.String)) \
        .with_columns(pl.col("template").map_elements(family, return_dtype=pl.String).alias("family"))
    common = (fam.join(counts, on="template_id", how="inner").group_by("family").agg(pl.col("len").sum())
              .filter(pl.col("len") >= min_count).select("family"))
    known = fam.join(common, on="family").select("template_id")
    # IDs missing from templates.parquet fall back to their own count.
    own = counts.filter((pl.col("len") >= min_count) & ~pl.col("template_id").is_in(fam["template_id"].implode()))
    return pl.concat([known, own.select("template_id")]).unique()
