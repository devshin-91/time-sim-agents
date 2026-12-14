"""Generate deterministic train/validation/sealed-test instance splits (Section 3.6 & 3.7).

Produces:
- instances/train.json (36 DilatedKitchen instances)
- instances/validation.json (36 DilatedKitchen instances)
- instances/test.json (144 DilatedKitchen instances) + instances/test.sha256
- instances/deadline_sample_test.json (144 DeadlineSample instances) + .sha256
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.deadline_sample import make_deadline_sample_instance
from src.env import DilatedKitchen, save_instances_json

ROOT = Path(__file__).resolve().parent.parent
INST_DIR = ROOT / "instances"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    INST_DIR.mkdir(parents=True, exist_ok=True)

    # 3 difficulties x 24 instances x 3 seeds = 216 DilatedKitchen instances
    all_kitchen = []
    for seed in (101, 202, 303):
        for diff in (1, 2, 3):
            for idx in range(24):
                canary = (idx == 23 and diff == 3)
                all_kitchen.append(DilatedKitchen.make_instance(seed=seed, difficulty=diff, idx=idx, canary=canary))

    # Stratified split: 4 per (seed, diff) -> 36 train, 4 -> 36 val, 16 -> 144 test
    train, val, test = [], [], []
    for i, inst in enumerate(all_kitchen):
        slot = i % 24
        if slot < 4:
            train.append(inst)
        elif slot < 8:
            val.append(inst)
        else:
            test.append(inst)

    save_instances_json(train, str(INST_DIR / "train.json"))
    save_instances_json(val, str(INST_DIR / "validation.json"))
    test_sha = save_instances_json(test, str(INST_DIR / "test.json"))
    (INST_DIR / "test.sha256").write_text(f"{test_sha}  test.json\n", encoding="utf-8")

    # 36 validation + 144 sealed test DeadlineSample instances
    ds_val = []
    for seed in (101, 202, 303):
        for diff in (1, 2, 3):
            for idx in range(4):
                ds_val.append(make_deadline_sample_instance(seed=seed, difficulty=diff, idx=100 + idx).to_dict())
    ds_val_path = INST_DIR / "deadline_sample_val.json"
    ds_val_path.write_text(json.dumps(ds_val, indent=2), encoding="utf-8")

    ds_test = []
    for seed in (101, 202, 303):
        for diff in (1, 2, 3):
            for idx in range(16):
                ds_test.append(make_deadline_sample_instance(seed=seed, difficulty=diff, idx=idx).to_dict())
    ds_path = INST_DIR / "deadline_sample_test.json"
    ds_path.write_text(json.dumps(ds_test, indent=2), encoding="utf-8")
    ds_sha = sha256_file(ds_path)
    (INST_DIR / "deadline_sample_test.sha256").write_text(f"{ds_sha}  deadline_sample_test.json\n", encoding="utf-8")

    print(f"train.json: {len(train)} | validation.json: {len(val)} | test.json: {len(test)} (sha256={test_sha[:12]}...)")
    print(f"deadline_sample_val.json: {len(ds_val)} | deadline_sample_test.json: {len(ds_test)} (sha256={ds_sha[:12]}...)")


if __name__ == "__main__":
    main()
