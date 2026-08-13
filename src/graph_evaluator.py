from dataclasses import dataclass
from typing import Any

from src.company_profile import build_company_profile
from src.filter_engine import evaluate_hard_filter
from src.graph_models import (
    AllNode, AnyNode, GraphEvidenceStatus, GraphNode, HardFilterNode,
    NodeEvaluation, QualificationGraph, SemanticNode,
)
from src.models import FilterStatus, HardFilter, NormalizedCompany
from src.ranker import CrossEncoderPredictor


@dataclass(frozen=True)
class GraphRankedCompany:
    company: NormalizedCompany
    graph_score: float
    graph_status: GraphEvidenceStatus
    root_evaluation: NodeEvaluation
    semantic_raw_scores: dict[str, float]
    semantic_rank_scores: dict[str, float]
    unknown_nodes: list[str]
    failed_nodes: list[str]


@dataclass(frozen=True)
class PrunedCompany:
    company: NormalizedCompany
    root_evaluation: NodeEvaluation
    failed_nodes: list[str]


@dataclass(frozen=True)
class GraphRankingResult:
    ranked_companies: list[GraphRankedCompany]
    pruned_companies: list[PrunedCompany]
    input_company_count: int
    retained_company_count: int
    semantic_node_count: int
    pair_count: int

    @property
    def company_count(self) -> int:
        return self.input_company_count

    @property
    def pruned_company_count(self) -> int:
        return len(self.pruned_companies)


def collect_semantic_nodes(node: GraphNode) -> list[SemanticNode]:
    if isinstance(node, SemanticNode):
        return [node]
    if isinstance(node, HardFilterNode):
        return []
    if isinstance(node, (AllNode, AnyNode)):
        return [
            semantic
            for child in node.children
            for semantic in collect_semantic_nodes(child)
        ]
    raise ValueError(f"Unsupported graph node: {type(node).__name__}")


def _relative_rank_scores(values: list[float]) -> list[float]:
    """Convert logits into deterministic query-relative percentile ranks."""
    if not values:
        return []
    if len(values) == 1:
        return [1.0]
    ordered = sorted(range(len(values)), key=lambda index: (-values[index], index))
    scores = [0.0] * len(values)
    position = 0
    while position < len(values):
        end = position + 1
        value = values[ordered[position]]
        while end < len(values) and values[ordered[end]] == value:
            end += 1
        average_rank = (position + end - 1) / 2
        score = 1.0 - average_rank / (len(values) - 1)
        for rank_position in range(position, end):
            scores[ordered[rank_position]] = score
        position = end
    return scores


def _semantic_query(node: SemanticNode) -> str:
    return f"Required company characteristic: {node.statement.strip()}"


def _hard_filter_evaluation(
    company: NormalizedCompany,
    node: HardFilterNode,
) -> NodeEvaluation:
    evaluation = evaluate_hard_filter(
        company,
        HardFilter(field=node.field, operator=node.operator, value=node.value),
    )
    status_map = {
        FilterStatus.PASS: (1.0, GraphEvidenceStatus.PASS),
        FilterStatus.FAIL: (0.0, GraphEvidenceStatus.FAIL),
        FilterStatus.UNKNOWN: (0.5, GraphEvidenceStatus.UNKNOWN),
    }
    score, status = status_map[evaluation.status]
    return NodeEvaluation(
        node_type="hard_filter",
        node_id=node.field,
        score=score,
        status=status,
        reason=evaluation.reason,
    )


def _semantic_evaluation(
    node: SemanticNode,
    *,
    rank_score: float,
    raw_score: float,
) -> NodeEvaluation:
    return NodeEvaluation(
        node_type="semantic",
        node_id=node.id,
        score=rank_score,
        status=GraphEvidenceStatus.UNKNOWN,
        reason=(
            "Ranked by a pretrained cross-encoder. "
            f"Raw logit: {raw_score:.4f}. The normalized score is "
            "query-relative, not a calibrated probability."
        ),
    )


def _all_status(children: list[NodeEvaluation]) -> GraphEvidenceStatus:
    if any(child.status == GraphEvidenceStatus.FAIL for child in children):
        return GraphEvidenceStatus.FAIL
    if any(child.status == GraphEvidenceStatus.UNKNOWN for child in children):
        return GraphEvidenceStatus.UNKNOWN
    return GraphEvidenceStatus.PASS


def _any_status(children: list[NodeEvaluation]) -> GraphEvidenceStatus:
    if any(child.status == GraphEvidenceStatus.PASS for child in children):
        return GraphEvidenceStatus.PASS
    if all(child.status == GraphEvidenceStatus.FAIL for child in children):
        return GraphEvidenceStatus.FAIL
    return GraphEvidenceStatus.UNKNOWN


def _combine(node_type: str, children: list[NodeEvaluation]) -> NodeEvaluation:
    if node_type == "all":
        return NodeEvaluation(
            node_type="all",
            score=min(child.score for child in children),
            status=_all_status(children),
            reason="Every child is mandatory; score is the minimum child score.",
            children=children,
        )
    return NodeEvaluation(
        node_type="any",
        score=max(child.score for child in children),
        status=_any_status(children),
        reason="At least one child is sufficient; score is the maximum child score.",
        children=children,
    )


def evaluate_hard_projection(node: GraphNode, company: NormalizedCompany) -> NodeEvaluation:
    """Evaluate deterministic leaves; semantic leaves remain UNKNOWN.

    A projected root FAIL is safe to prune because no semantic outcome can
    rescue it under the graph's ALL/ANY logic.
    """
    if isinstance(node, HardFilterNode):
        return _hard_filter_evaluation(company, node)
    if isinstance(node, SemanticNode):
        return NodeEvaluation(
            node_type="semantic",
            node_id=node.id,
            score=0.5,
            status=GraphEvidenceStatus.UNKNOWN,
            reason="Deferred to semantic inference.",
        )
    children = [evaluate_hard_projection(child, company) for child in node.children]
    return _combine(node.type, children)


def evaluate_graph_node(
    node: GraphNode,
    company: NormalizedCompany,
    *,
    semantic_raw_scores: dict[str, float],
    semantic_rank_scores: dict[str, float],
) -> NodeEvaluation:
    if isinstance(node, HardFilterNode):
        return _hard_filter_evaluation(company, node)
    if isinstance(node, SemanticNode):
        return _semantic_evaluation(
            node,
            rank_score=semantic_rank_scores[node.id],
            raw_score=semantic_raw_scores[node.id],
        )
    children = [
        evaluate_graph_node(
            child,
            company,
            semantic_raw_scores=semantic_raw_scores,
            semantic_rank_scores=semantic_rank_scores,
        )
        for child in node.children
    ]
    return _combine(node.type, children)


def _collect_node_ids_by_status(
    evaluation: NodeEvaluation,
    status: GraphEvidenceStatus,
) -> list[str]:
    identifiers = (
        [evaluation.node_id]
        if evaluation.status == status and evaluation.node_id is not None
        else []
    )
    for child in evaluation.children:
        identifiers.extend(_collect_node_ids_by_status(child, status))
    return identifiers


def rank_companies_with_graph(
    companies: list[NormalizedCompany],
    graph: QualificationGraph,
    model: CrossEncoderPredictor | None,
    *,
    batch_size: int = 32,
    show_progress_bar: bool = False,
) -> GraphRankingResult:
    """Prune definite hard failures, then score unresolved semantic leaves."""
    semantic_nodes = collect_semantic_nodes(graph.root)
    retained: list[NormalizedCompany] = []
    pruned: list[PrunedCompany] = []
    for company in companies:
        projection = evaluate_hard_projection(graph.root, company)
        if projection.status == GraphEvidenceStatus.FAIL:
            pruned.append(
                PrunedCompany(
                    company=company,
                    root_evaluation=projection,
                    failed_nodes=_collect_node_ids_by_status(
                        projection, GraphEvidenceStatus.FAIL
                    ),
                )
            )
        else:
            retained.append(company)

    profiles = [build_company_profile(company) for company in retained]
    pairs = [
        (_semantic_query(node), profile)
        for node in semantic_nodes
        for profile in profiles
    ]
    if pairs and model is None:
        raise ValueError("A cross-encoder model is required for semantic nodes.")
    raw_output: Any = (
        model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
        )
        if pairs and model is not None
        else []
    )
    output_scores = [float(score) for score in raw_output]
    if len(output_scores) != len(pairs):
        raise ValueError("The cross-encoder returned an unexpected number of scores.")

    count = len(retained)
    raw_by_node: dict[str, list[float]] = {}
    rank_by_node: dict[str, list[float]] = {}
    offset = 0
    for node in semantic_nodes:
        values = output_scores[offset : offset + count]
        offset += count
        raw_by_node[node.id] = values
        rank_by_node[node.id] = _relative_rank_scores(values)

    ranked: list[GraphRankedCompany] = []
    for index, company in enumerate(retained):
        raw_scores = {node.id: raw_by_node[node.id][index] for node in semantic_nodes}
        rank_scores = {node.id: rank_by_node[node.id][index] for node in semantic_nodes}
        root = evaluate_graph_node(
            graph.root,
            company,
            semantic_raw_scores=raw_scores,
            semantic_rank_scores=rank_scores,
        )
        ranked.append(
            GraphRankedCompany(
                company=company,
                graph_score=root.score,
                graph_status=root.status,
                root_evaluation=root,
                semantic_raw_scores=raw_scores,
                semantic_rank_scores=rank_scores,
                unknown_nodes=_collect_node_ids_by_status(
                    root, GraphEvidenceStatus.UNKNOWN
                ),
                failed_nodes=_collect_node_ids_by_status(root, GraphEvidenceStatus.FAIL),
            )
        )

    status_priority = {
        GraphEvidenceStatus.PASS: 0,
        GraphEvidenceStatus.UNKNOWN: 1,
        GraphEvidenceStatus.FAIL: 2,
    }
    ranked.sort(
        key=lambda result: (
            status_priority[result.graph_status],
            -result.graph_score,
            result.company.source_index
            if result.company.source_index is not None
            else float("inf"),
        )
    )
    return GraphRankingResult(
        ranked_companies=ranked,
        pruned_companies=pruned,
        input_company_count=len(companies),
        retained_company_count=len(retained),
        semantic_node_count=len(semantic_nodes),
        pair_count=len(pairs),
    )
