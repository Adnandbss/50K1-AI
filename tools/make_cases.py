"""Generate the benchmark cases (train, dev, test) and their manifest.

Writes benchmark/cases/<split>.jsonl and benchmark/cases/MANIFEST.json (SHA-256 of each file). The test split is
frozen once committed: a test checks it against the manifest, so any change to it shows in review.
Usage: uv run python tools/make_cases.py   (needs the raw data, see EDRIFT_DATA_DIR)
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from edrift.bench.cases import Case, build_split, host, split_buildings
from edrift.data.datasets import drammen

OUT = Path(__file__).resolve().parents[1] / "benchmark" / "cases"


def main() -> None:
    ids = drammen.building_ids()
    hosts = {b: host(b) for b in ids}
    categories = {b: hosts[b].site.meta.category or "?" for b in ids}
    splits = split_buildings(ids, categories)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {"buildings": splits}
    for split, buildings in splits.items():
        cases: list[Case] = build_split(split, buildings, hosts)
        text = "".join(c.model_dump_json() + "\n" for c in cases)
        path = OUT / f"{split}.jsonl"
        path.write_text(text, encoding="utf-8")
        manifest[split] = {"cases": len(cases), "sha256": hashlib.sha256(text.encode()).hexdigest()}
        report(split, buildings, cases, categories)
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def report(split: str, buildings: list[str], cases: list[Case], categories: dict[str, str]) -> None:
    print(f"\n{split}: {len(cases)} cases on {len(set(c.building for c in cases))}/{len(buildings)} buildings "
          f"({dict(Counter(categories[b] for b in buildings))})")  # fmt: skip
    print("  expected:", dict(Counter(c.expected for c in cases)))
    print("  regime:  ", dict(Counter(c.context_truth.regime for c in cases)))
    print("  poisoned:", sum(c.context_truth.poisoned_index is not None for c in cases))
    by_cause: dict[str, list[float]] = {}
    for c in cases:
        by_cause.setdefault(c.expected, []).append(c.effect_share)
    for cause, effects in sorted(by_cause.items()):
        q = np.percentile(effects, [10, 50, 90])
        print(f"  effect {cause:20s} p10 {q[0]:+.1%}  median {q[1]:+.1%}  p90 {q[2]:+.1%}")


if __name__ == "__main__":
    main()
