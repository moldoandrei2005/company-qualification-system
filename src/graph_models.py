from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictGraphModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GraphEvidenceStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class HardFilterNode(StrictGraphModel):
    type: Literal["hard_filter"]

    field: str = Field(min_length=1)
    operator: str = Field(min_length=1)
    value: Any


class SemanticNode(StrictGraphModel):
    type: Literal["semantic"]

    id: str = Field(min_length=1)
    statement: str = Field(min_length=1)
    website_verifiable: bool = False


class AllNode(StrictGraphModel):
    type: Literal["all"]

    children: list[GraphNode] = Field(min_length=1)


class AnyNode(StrictGraphModel):
    type: Literal["any"]

    children: list[GraphNode] = Field(min_length=1)


GraphNode = Annotated[
    HardFilterNode
    | SemanticNode
    | AllNode
    | AnyNode,
    Field(discriminator="type"),
]


class QualificationGraph(StrictGraphModel):
    original_query: str = Field(min_length=1)

    root: GraphNode

    ranking_statement: str = Field(min_length=1)

    evidence_limitations: list[str] = Field(
        default_factory=list
    )


class NodeEvaluation(StrictGraphModel):
    node_type: str
    node_id: str | None = None

    score: float = Field(ge=0.0, le=1.0)
    status: GraphEvidenceStatus

    reason: str

    children: list[NodeEvaluation] = Field(
        default_factory=list
    )


class CompanyGraphEvaluation(StrictGraphModel):
    root: NodeEvaluation

    ranking_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    status: GraphEvidenceStatus

    unknown_nodes: list[str] = Field(
        default_factory=list
    )

    failed_nodes: list[str] = Field(
        default_factory=list
    )