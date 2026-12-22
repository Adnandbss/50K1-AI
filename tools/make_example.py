"""Write the example files of `examples/`: an invented office, with a known problem, to try the MCP server on.

Nothing here comes from a real site or from the benchmark. The file is made the way customers' files often look:
semicolons, decimal commas, day-first dates, a title line, local time with clock changes, a few missing hours. On
2025-02-10 the ventilation is put in manual mode and stays on outside working hours (+18 kWh per hour): a night base
load drift. The notes hold the clue among entries that have nothing to do with it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from edrift.analysis.calendar import day_types

OUT = Path(__file__).resolve().parents[1] / "examples"
TZ = "Europe/Oslo"
NOTES = [
    ("2024-09-03", "calendar", "New tenant on the second floor, same opening hours."),
    ("2024-11-18", "work order", "Replaced two door closers at the main entrance."),
    ("2025-01-22", "operator", "Meeting room 3: radiator valve sticking, tenant informed."),
    ("2025-02-10", "work order", "Air handling unit AHU-2: fan belt changed. Unit left in manual for testing."),
    ("2025-02-27", "operator", "Lift inspection done, no remarks."),
    ("2025-03-12", "calendar", "Fire drill at 10:00."),
]


def main() -> None:
    index = pd.date_range("2024-01-01", "2025-03-24", freq="h", tz=TZ, inclusive="left")
    rng = np.random.default_rng(50001)
    day = np.arange(len(index)) / 24
    temp = 7 - 10 * np.cos(2 * np.pi * (day - 15) / 365.25) + 3 * np.sin(2 * np.pi * (index.hour - 9) / 24)
    temp = temp + np.repeat(rng.normal(0, 2.5, len(index) // 24 + 1), 24)[: len(index)] + rng.normal(0, 0.4, len(index))
    occupied = (day_types(index, "NO") == "working_day") & (index.hour >= 7) & (index.hour < 17)
    cold = np.maximum(0, 15 - temp)
    load = np.where(occupied, 95 + 2.4 * cold, 28 + 0.9 * cold) * rng.normal(1, 0.04, len(index))
    load = load + np.where((index >= pd.Timestamp("2025-02-10 16:00", tz=TZ)) & ~occupied, 18, 0)
    table = pd.DataFrame(
        {
            "Date": index.strftime("%d.%m.%Y %H:%M"),
            "Electricity (kWh)": [f"{v:.1f}".replace(".", ",") for v in load],
            "Outdoor temp (°C)": [f"{v:.1f}".replace(".", ",") for v in temp],
        }
    )
    table = table.drop(index=range(5000, 5007))  # the logger was off for a few hours
    OUT.mkdir(exist_ok=True)
    body = table.to_csv(index=False, sep=";", lineterminator="\n")
    (OUT / "office_meter.csv").write_text("Meter export, invented example office;;\n" + body, encoding="utf-8")
    notes = pd.DataFrame(NOTES, columns=["date", "source", "text"])
    notes.to_csv(OUT / "office_notes.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
