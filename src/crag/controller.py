"""Bounded local CRAG retrieval controller.

The controller receives the existing retriever and evaluator as callables. It
does not generate answers, read files, use network services, or alter records.
"""

from typing import Any, Callable


Retriever = Callable[[str, list[dict[str, Any]], int], list[dict[str, Any]]]
Evaluator = Callable[[str, list[dict[str, Any]]], dict[str, Any]]


def run_controller(
    question: str,
    records: list[dict[str, Any]],
    retriever: Retriever,
    evaluator: Evaluator,
    top_k: int = 5,
    corrective_top_k: int = 10,
) -> dict[str, Any]:
    """Retrieve, evaluate, then accept, retry once, or abstain.

    A corrective pass repeats local retrieval with a larger result limit. Query
    rewriting is deliberately outside this controller's scope.
    """
    if top_k < 1 or corrective_top_k < top_k:
        raise ValueError("Require 1 <= top_k <= corrective_top_k.")

    attempts = []
    initial_passages = retriever(question, records, top_k)
    initial_evaluation = evaluator(question, initial_passages)
    initial_outcome = initial_evaluation.get("outcome")
    attempts.append({"stage": "initial", "passage_count": len(initial_passages), "outcome": initial_outcome})

    if initial_outcome == "GOOD":
        return {
            "status": "ACCEPT",
            "evidence": initial_passages,
            "evaluation": initial_evaluation,
            "attempts": attempts,
            "recommended_next_action": "accept_evidence_for_downstream_use",
        }
    if initial_outcome not in {"WEAK", "POOR"}:
        raise ValueError("Evaluator outcome must be GOOD, WEAK, or POOR.")

    corrective_passages = retriever(question, records, corrective_top_k)
    corrective_evaluation = evaluator(question, corrective_passages)
    corrective_outcome = corrective_evaluation.get("outcome")
    attempts.append(
        {"stage": "corrective", "passage_count": len(corrective_passages), "outcome": corrective_outcome}
    )

    if corrective_outcome == "GOOD":
        return {
            "status": "ACCEPT",
            "evidence": corrective_passages,
            "evaluation": corrective_evaluation,
            "attempts": attempts,
            "recommended_next_action": "accept_corrected_evidence_for_downstream_use",
        }
    if corrective_outcome not in {"WEAK", "POOR"}:
        raise ValueError("Evaluator outcome must be GOOD, WEAK, or POOR.")
    return {
        "status": "ABSTAIN",
        "evidence": [],
        "evaluation": corrective_evaluation,
        "attempts": attempts,
        "recommended_next_action": "abstain_due_to_insufficient_evidence",
    }
