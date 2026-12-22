"""Per-record switch for keeping code indentation and line layout intact."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any


_CODE_TYPES = {"code", "source", "source_code", "assembly", "asm", "disassembly"}
_TYPE_FIELDS = ("type", "record_type", "content_type")


def should_preserve_structure(record: Mapping[str, Any], configured: bool = False) -> bool:
    """Enable structure-preserving cleanup for flagged or explicitly typed code records."""
    if configured or record.get("preserve_structure") is True:
        return True
    for field in _TYPE_FIELDS:
        value = record.get(field)
        if (
            isinstance(value, str)
            and value.strip().lower().replace("-", "_").replace(" ", "_") in _CODE_TYPES
        ):
            return True
    return False
