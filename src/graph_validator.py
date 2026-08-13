from src.filter_registry import (
    QueryPlanValidationError,
    validate_hard_filter,
)
from src.graph_models import (
    AllNode,
    AnyNode,
    GraphNode,
    HardFilterNode,
    QualificationGraph,
    SemanticNode,
)
from src.models import HardFilter


class QualificationGraphValidationError(ValueError):
    pass


MAX_GRAPH_DEPTH = 8
MAX_GRAPH_NODES = 50
MAX_SEMANTIC_NODES = 20


def validate_qualification_graph(
    graph: QualificationGraph,
) -> QualificationGraph:
    seen_semantic_ids: set[str] = set()

    node_count = 0
    semantic_count = 0

    def validate_node(
        node: GraphNode,
        depth: int,
    ) -> None:
        nonlocal node_count
        nonlocal semantic_count

        node_count += 1

        if node_count > MAX_GRAPH_NODES:
            raise QualificationGraphValidationError(
                "The qualification graph contains more "
                f"than {MAX_GRAPH_NODES} nodes."
            )

        if depth > MAX_GRAPH_DEPTH:
            raise QualificationGraphValidationError(
                "The qualification graph exceeds the "
                f"maximum depth of {MAX_GRAPH_DEPTH}."
            )

        if isinstance(node, HardFilterNode):
            hard_filter = HardFilter(
                field=node.field,
                operator=node.operator,
                value=node.value,
            )

            try:
                validate_hard_filter(hard_filter)
            except QueryPlanValidationError as error:
                raise QualificationGraphValidationError(
                    "The graph contains an invalid "
                    f"hard filter: {error}"
                ) from error

            return

        if isinstance(node, SemanticNode):
            semantic_count += 1

            if semantic_count > MAX_SEMANTIC_NODES:
                raise QualificationGraphValidationError(
                    "The qualification graph contains "
                    "more than "
                    f"{MAX_SEMANTIC_NODES} semantic nodes."
                )

            if node.id in seen_semantic_ids:
                raise QualificationGraphValidationError(
                    "Semantic node IDs must be unique. "
                    f"Duplicate ID: {node.id!r}"
                )

            seen_semantic_ids.add(node.id)
            return

        if isinstance(node, (AllNode, AnyNode)):
            for child in node.children:
                validate_node(
                    child,
                    depth=depth + 1,
                )

            return

        raise QualificationGraphValidationError(
            f"Unsupported graph node: {type(node).__name__}"
        )

    validate_node(
        graph.root,
        depth=1,
    )

    return graph