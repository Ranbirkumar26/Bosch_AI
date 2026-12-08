"""OpenStack parser.

Raw line layout (verified on OpenStack_2k.log):
  nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.osapi_compute.wsgi.server [req-... ids] <content>

Extra parsed fields (only when present in the line):
  service, request_id, http_* and response_time_s (from wsgi request lines:
  '... "GET /v2/... HTTP/1.1" status: 200 len: 1893 time: 0.2477829').
session_id = the `[instance: <uuid>]` found in the content (AIT-AECID's choice).
"""
from __future__ import annotations

import re
from typing import Dict

from parsers.base_parser import BaseParser

_INSTANCE_RE = re.compile(r"\[instance: ([0-9a-fA-F-]{36})\]")
_REQUEST_RE = re.compile(r"req-[0-9a-fA-F-]{36}")
_HTTP_RE = re.compile(
    r'^(?P<client_ip>\S+) "(?P<method>[A-Z]+) (?P<url>\S+) HTTP/(?P<ver>[\d.]+)" '
    r"status: (?P<status>\d+) len: (?P<length>\d+) time: (?P<time>[\d.]+)"
)


class OpenStackParser(BaseParser):
    def enrich(self, record: Dict, g: Dict) -> None:
        logfile = g["logfile"]
        record["source"] = logfile
        fields = {"log_record": logfile, "service": logfile.split(".log")[0]}

        addr = g.get("addr")
        if addr:
            req = _REQUEST_RE.search(addr)
            if req:
                fields["request_id"] = req.group(0)

        content = record["message"]
        inst = _INSTANCE_RE.search(content)
        if inst:
            record["session_id"] = inst.group(1)

        http = _HTTP_RE.match(content)
        if http:
            fields.update(
                http_client_ip=http.group("client_ip"),
                http_method=http.group("method"),
                http_url=http.group("url"),
                http_status=int(http.group("status")),
                response_len=int(http.group("length")),
                response_time_s=float(http.group("time")),
            )
        record["fields"] = fields
