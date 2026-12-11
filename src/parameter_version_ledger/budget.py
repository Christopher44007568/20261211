from __future__ import annotations


PROCESSING_BUDGET_RATIO = 1.5
STATE_BUDGET_RATIO = 1.2


def within_budget(processing_ratio: float, state_ratio: float) -> bool:
    return processing_ratio <= PROCESSING_BUDGET_RATIO and state_ratio <= STATE_BUDGET_RATIO
