"""Output of the analyses: JSON files with full precision and short tables on the terminal."""

import json
from pathlib import Path

from reranker_pilot.paths import ANALYSIS, ROOT


def save(name: str, result, folder: Path = ANALYSIS) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")


def load(name: str):
    path = ANALYSIS / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run the analysis '{name}' first")
    return json.loads(path.read_text())


def table(title: str, header: list, rows: list[list]) -> None:
    cells = [[f"{cell:.3f}" if isinstance(cell, float) else str(cell) for cell in row] for row in [header, *rows]]
    widths = [max(len(row[column]) for row in cells) for column in range(len(header))]
    print(f"\n{title}")
    for row in cells:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
