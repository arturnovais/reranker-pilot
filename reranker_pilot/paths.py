"""Where everything is stored."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data/eval"
RAW = ROOT / "data/raw"
EMBEDDINGS = ROOT / "data/embeddings"
FIRST_STAGE = ROOT / "results/runs"
SCORES = ROOT / "results/rerank"
CASCADES = ROOT / "results/pipeline"
BENCHMARKS = ROOT / "results/benchmarks"
CACHE = ROOT / "results/cache"
ANALYSIS = ROOT / "results/analysis"
EXPLORATION = ROOT / "results/exploration"
DERIVED = ROOT / "results/derived"
FIGURES = ROOT / "figures"
