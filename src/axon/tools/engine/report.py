"""Report: what one file's inference found."""

from dataclasses import dataclass, field

from axon.tools.engine.source import Span


@dataclass(frozen=True, slots=True)
class Problem:
    span: Span
    message: str


@dataclass(frozen=True, slots=True)
class Known:
    """A name or attribute with a known shape."""

    span: Span
    label: str  # Tensor[f32, B, C]
    is_hint: bool  # false if an axis has no name here, e.g. a default axis of another Fn


@dataclass(slots=True)
class Report:
    problems: list[Problem] = field(default_factory=list)
    known: list[Known] = field(default_factory=list)
