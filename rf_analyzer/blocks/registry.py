from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rf_analyzer.blocks.base import ProcessingBlock

# Maps block_type string -> ProcessingBlock subclass.
# Each block module registers itself here on import.
BLOCK_REGISTRY: dict[str, type["ProcessingBlock"]] = {}
