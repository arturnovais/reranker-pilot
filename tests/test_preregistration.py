import hashlib
import json
import re

import pytest

from reranker_pilot.paths import ROOT

FOLDER = ROOT / "preregistration"
RECORDS = [line.split() for line in (FOLDER / "HASHES.txt").read_text().splitlines() if not line.startswith("#")]


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


@pytest.mark.parametrize("test, lines, file, expected", RECORDS)
def test_protocols_are_as_registered(test, lines, file, expected):
    content = (FOLDER / file).read_bytes().splitlines(keepends=True)
    registered = content if lines == "all" else content[: int(lines)]
    assert sha256(b"".join(registered)) == expected


def test_predictions_for_new_orderers_are_as_registered():
    rows = re.findall(r"\| (\S+\.json) \| [^|]+ \| (\w{64}) \|", (FOLDER / "registro_previsoes.md").read_text())
    assert len(rows) == 2
    for file, expected in rows:
        assert sha256((FOLDER / file).read_bytes()) == expected


def test_predictions_were_right_about_the_sign_of_most_gains():
    rows = json.loads((FOLDER / "new_orderers_score.json").read_text())
    significant = [row for row in rows if row["p"] < 0.05]
    assert len(rows) == 56
    assert sum((row["gain"] > 0) == row["pred_gain_positive"] for row in significant) >= 0.9 * len(significant)
