"""Produce the v1 parity golden file by running the v1 dashboard's own code on the 45 Drammen buildings.

Needs a local checkout of the v1 repository (EDRIFT_V1_DIR, default ../revue-energetique) with its lab outputs
(labo/resultats/hebdo_*.csv, from labo/scripts/convertir.py) and its assembled script (assemble.js), plus Node.
Writes tests/fixtures/v1_golden.json.gz (gzip without timestamp, so an unchanged result gives identical bytes).

Usage: uv run python tools/parity/make_golden.py
"""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V1 = Path(os.environ.get("EDRIFT_V1_DIR", ROOT.parent / "revue-energetique")).resolve()
LAB = V1 / "labo" / "resultats"
OUT = ROOT / "tests" / "fixtures" / "v1_golden.json.gz"
SCRIPT = (Path(__file__).parent / "v1_golden.js").read_text(encoding="utf-8")


def run(building: str, workdir: Path) -> list[dict[str, object]]:
    csv = (LAB / f"hebdo_{building}.csv").read_text(encoding="utf-8")
    test = workdir / f"parity_{building}.js"
    test.write_text(f"const __PARITY = {json.dumps({'id': building, 'csv': csv})};\n{SCRIPT}", encoding="utf-8")
    done = subprocess.run(
        ["node", str(V1 / "outillage" / "banc.js"), str(V1 / "assemble.js"), str(test)],
        cwd=V1,
        capture_output=True,
        text=True,
        check=False,
    )
    rows = [json.loads(line[2:]) for line in done.stdout.splitlines() if line.startswith("@@")]
    if not any(r.get("type") == "fin" for r in rows) or "ÉCHEC" in done.stdout:
        raise RuntimeError(f"{building}: v1 run failed\n{(done.stderr or done.stdout)[-2000:]}")
    return [r for r in rows if r.get("type") != "fin"]


def main() -> None:
    if not (V1 / "assemble.js").is_file():
        sys.exit(f"v1 assembled script not found under {V1} (set EDRIFT_V1_DIR, run outillage/assembler.py there)")
    buildings = [line.split(";")[0] for line in (LAB / "batiments.csv").read_text(encoding="utf-8").splitlines()[1:]]
    with (
        tempfile.TemporaryDirectory() as tmp,
        ThreadPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as pool,
    ):
        results = list(pool.map(lambda b: run(b, Path(tmp)), buildings))
    series = [s for rows in results for s in rows]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"source": "v1 dashboard code via outillage/banc.js", "series": series}).encode("utf-8")
    OUT.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
    print(f"{len(series)} series from {len(buildings)} buildings -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
