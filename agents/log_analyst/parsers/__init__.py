from typing import Optional

from config.dataset_configs import get_config
from parsers.base_parser import BaseParser
from parsers.bgl_parser import BGLParser
from parsers.openstack_parser import OpenStackParser

PARSERS = {"bgl": BGLParser, "openstack": OpenStackParser}


def get_parser(dataset: str, source_file: Optional[str] = None) -> BaseParser:
    cfg = get_config(dataset)
    return PARSERS[cfg.name](cfg, source_file)
