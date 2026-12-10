"""Group-keyed norm registry with no shared scalar norm slot."""

from __future__ import annotations

import threading
from collections import defaultdict

from .groups import GroupStepRecord


class NormRegistry:
    """Store one norm record per ``(step, group_id)``.

    Concurrent workers publish records under a lock.  The nested key structure
    prevents a recovered group's norm from overwriting another active group's
    norm.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._records: dict[tuple[int, str], GroupStepRecord] = {}
        self._by_group: dict[str, dict[int, GroupStepRecord]] = defaultdict(dict)

    def publish(self, record: GroupStepRecord) -> GroupStepRecord:
        key = (record.step, record.group_id)
        with self._lock:
            existing = self._records.get(key)
            if existing is not None:
                existing_payload = existing.to_dict()
                incoming_payload = record.to_dict()
                existing_payload.pop("replayed", None)
                incoming_payload.pop("replayed", None)
                if existing_payload != incoming_payload:
                    raise RuntimeError(
                        f"conflicting norm record for {key}: "
                        f"{existing.pre_gradient_norm!r} != {record.pre_gradient_norm!r}"
                    )
            self._records[key] = record
            self._by_group[record.group_id][record.step] = record
            return record

    def get(self, step: int, group_id: str) -> GroupStepRecord | None:
        with self._lock:
            return self._records.get((step, group_id))

    def group_history(self, group_id: str) -> dict[int, GroupStepRecord]:
        with self._lock:
            return dict(self._by_group[group_id])

    def all_records(self) -> list[GroupStepRecord]:
        with self._lock:
            return [self._records[key] for key in sorted(self._records)]

    def snapshot_norms(self) -> dict[tuple[int, str], float]:
        with self._lock:
            return {
                key: record.pre_gradient_norm
                for key, record in self._records.items()
            }
