from pathlib import Path

from research.non_native_benchmark import collect, run


class FakeResult:
    def __init__(self, p, n):
        self.prob_ai, self.n_words, self.too_short = p, n, n < 150
        self.detectors = {"stylometry": {"prob_ai": p}}


class FakeAnalyzer:
    def analyze(self, text, lang=None):
        return FakeResult(0.9 if "AI" in text else 0.2, len(text.split()))


def test_empty_dir(tmp_path: Path):
    assert run(tmp_path, FakeAnalyzer())["status"] == "empty"


def test_pipeline_reports_fpr_on_human(tmp_path: Path):
    (tmp_path / "human").mkdir()
    (tmp_path / "ai").mkdir()
    for i in range(6):
        (tmp_path / "human" / f"h{i}.txt").write_text("ľudský text " * 80, encoding="utf-8")
        (tmp_path / "ai" / f"a{i}.txt").write_text("AI text " * 80, encoding="utf-8")
    (tmp_path / "human" / "notes.xlsx").write_bytes(b"ignored")
    assert len(collect(tmp_path)) == 12
    res = run(tmp_path, FakeAnalyzer(), n_boot=50)
    assert res["n_human"] == 6 and res["n_ai"] == 6
    assert res["human_fpr"]["@0.5"]["fpr"] == 0.0
    assert res["ensemble"]["auroc"] == 1.0


def test_gitignore_protects_student_texts():
    gi = (Path(__file__).resolve().parents[1] / ".gitignore").read_text()
    assert "samples/non-native/**" in gi
    assert "!samples/non-native/README.md" in gi
