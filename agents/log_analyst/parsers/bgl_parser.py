"""BGL (Blue Gene/L) parser.

Raw line layout (verified on BGL_2k.log):
  <label> <epoch> <date> <node> <time-string> <node> <type> <component> <LEVEL> <content>
  -  1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected

* label "-"  -> dataset says NORMAL; anything else is an ALERT category tag.
* session_id = node (same choice as AIT-AECID's bgl_parse.py).
* rack / midplane are parsed out of the node name (R02-M1-N0-... -> R02-M1 -> R02).
"""
from __future__ import annotations

import re
from typing import Dict

from parsers.base_parser import BaseParser

_LOCATION_RE = re.compile(r"^(R[0-9A-Z]{2})(?:-(M\d))?")


class BGLParser(BaseParser):
    def enrich(self, record: Dict, g: Dict) -> None:
        node = g["node"]
        record["source"] = node
        record["session_id"] = node

        tag = g["label"]
        record["label"] = "normal" if tag == "-" else "abnormal"
        record["label_scope"] = "line"
        record["label_detail"] = tag  # original text, e.g. KERNDTLB

        fields = {"log_type": g["type"], "node_repeat": g["node_repeat"]}
        loc = _LOCATION_RE.match(node)
        if loc:
            fields["rack"] = loc.group(1)
            if loc.group(2):
                fields["midplane"] = f"{loc.group(1)}-{loc.group(2)}"
        record["fields"] = fields
