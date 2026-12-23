"""Structured error contract for FQDB data access and basic compute."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ErrorCode(str, Enum):
    """Standard error codes defined by FACTORPOOL_FQDB_COMPUTE_STANDARD V1.0."""

    DATASET_NOT_FOUND = "DATASET_NOT_FOUND"
    FIELD_NOT_FOUND = "FIELD_NOT_FOUND"
    AMBIGUOUS_FIELD = "AMBIGUOUS_FIELD"
    INVALID_FIELD_SEMANTICS = "INVALID_FIELD_SEMANTICS"
    INVALID_COMPUTE_SPEC = "INVALID_COMPUTE_SPEC"
    INVALID_EXPRESSION = "INVALID_EXPRESSION"
    INVALID_ALIAS = "INVALID_ALIAS"
    DUPLICATE_FIELD = "DUPLICATE_FIELD"
    INVALID_QUERY = "INVALID_QUERY"
    INVALID_ALIGNMENT = "INVALID_ALIGNMENT"
    DATA_NOT_AVAILABLE = "DATA_NOT_AVAILABLE"
    DATA_READ_ERROR = "DATA_READ_ERROR"
    PIT_UNAVAILABLE = "PIT_UNAVAILABLE"
    RESOURCE_LIMIT = "RESOURCE_LIMIT"
    TASK_CANCELLED = "TASK_CANCELLED"


@dataclass
class FactorPoolComputeError(Exception):
    """Explicit, user-actionable error that distinguishes faults from normal NULLs."""

    code: ErrorCode
    reason: str
    dataset: str | None = None
    field_name: str | None = None
    expression: str | None = None
    hint: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.code, str):
            self.code = ErrorCode(self.code)
        super().__init__(self.format_message())

    def format_message(self) -> str:
        parts = [f"[{self.code.value}] {self.reason}"]
        context = []
        if self.dataset:
            context.append(f"dataset={self.dataset}")
        if self.field_name:
            context.append(f"field={self.field_name}")
        if self.expression:
            context.append(f"expression={self.expression}")
        if context:
            parts.append("(" + ", ".join(context) + ")")
        if self.hint:
            parts.append(f"提示: {self.hint}")
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code.value,
            "reason": self.reason,
            "message": self.format_message(),
        }
        if self.dataset is not None:
            payload["dataset"] = self.dataset
        if self.field_name is not None:
            payload["field"] = self.field_name
        if self.expression is not None:
            payload["expression"] = self.expression
        if self.hint is not None:
            payload["hint"] = self.hint
        if self.details:
            payload["details"] = self.details
        return payload
