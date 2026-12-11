import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from group_equal_opportunity import GroupEqualOpportunity


rng = random.Random(20261211)
records = [
    (rng.choice(("region-a", "region-b", "region-c")), rng.randrange(2), rng.randrange(2))
    for _ in range(3000)
]
records.extend([
    ("only-negatives", 0, 1),
    ("only-positives", 1, 0),
])

shards = [records[index:index + 127] for index in range(0, len(records), 127)]
rng.shuffle(shards)

calculator = GroupEqualOpportunity()
for shard in shards:
    rng.shuffle(shard)
    calculator.update(shard)

report = calculator.result()
for group in report["groups"]:
    print(
        group["group"],
        "TPR=", group["true_positive_rate"],
        "FPR=", group["false_positive_rate"],
        "status=", group["status"],
    )
print("TPR gap:", report["tpr_gap"])
print("FPR gap:", report["fpr_gap"])
print("Max gap:", report["max_gap"])
print("Gap status:", report["gap_status"])
