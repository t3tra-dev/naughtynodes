"""An external REIR dialect built on naughtynodes compiler infrastructure."""

from .analysis import PROPERTIES, Facts, analyze
from .ir import IR, Builder
from .normalize import canonicalize
from .source import Source, emit

__all__ = ["Builder", "Facts", "IR", "PROPERTIES", "Source", "analyze", "canonicalize", "emit"]
