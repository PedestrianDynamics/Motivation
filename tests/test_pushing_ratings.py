"""Tests for the analysis of the pushing ratings."""

from pathlib import Path

import pandas as pd

from scripts.pushing_ratings import own_change, read_ratings, read_run

HEADER = "# ID| Comment\n#  1|Frame 0: 2\n#   |Frame 50: 3\n#   |Frame 200: End\n#  2|Frame 0: 1\n"


def write_run(path: Path) -> Path:
    rows = [f"1\t{f}\t0.0\t{4.0 - f / 50}\t1.7" for f in range(0, 250, 25)]
    rows += [f"2\t{f}\t0.0\t5.0\t1.7" for f in range(0, 250, 25)]
    path.write_text(HEADER + "\n".join(rows) + "\n")
    return path


def test_ratings_keep_the_id_on_continued_lines(tmp_path: Path) -> None:
    ratings = read_ratings(write_run(tmp_path / "a.txt"))
    assert ratings.to_numpy().tolist() == [[1, 0, 2], [1, 50, 3], [1, 200, 0], [2, 0, 1]]


def test_rating_holds_until_the_next_change(tmp_path: Path) -> None:
    df = read_run(write_run(tmp_path / "a.txt"))
    first = df[df["id"] == 1].sort_values("frame")
    assert first["push"].tolist() == [0, 0, 1, 1, 1, 1, 1, 1]
    assert set(first["rank"]) == {1}


def test_own_change_is_positive_when_pushing_starts_near_the_goal() -> None:
    person = pd.DataFrame({"distance": [6, 5, 4, 3, 2, 1], "push": [0, 0, 0, 1, 1, 1]})
    assert own_change(person) == 1.0
