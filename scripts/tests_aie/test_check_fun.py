# check_lessons.py 의 fun.json 검사 테스트

def test_a_mission_command_runs_from_the_repo_root(tmp_path, monkeypatch):
    # the Build It box leaves the reader at the repo root, so `python3 code/main.py` would fail there
    import json
    import check_lessons as c
    d = tmp_path / "phases" / "01-a" / "01-b"
    (d / "code").mkdir(parents=True)
    (d / "code" / "main.py").write_text("")
    monkeypatch.setattr(c, "ROOT", tmp_path)

    def errs(cmd):
        (d / "fun.json").write_text(json.dumps({k: {"clip": "x", "mission": f"Run `{cmd}`."} for k in ("en", "ko")}))
        return [e for e in c.check_motion(d) if "mission" in e]

    assert len(errs("python3 code/main.py")) == 2 and len(errs("cd code && python3 main.py")) == 2
    assert len(errs("python3 -m pytest code/tests -q")) == 2
    assert errs("python3 phases/01-a/01-b/code/main.py") == [] and errs("python3 -m pytest phases/01-a/01-b/code -q") == []


def test_quiz_answers_are_spread_over_a_b_and_c(tmp_path):
    # picking B every time must not pass a round: each position holds two of the six answers
    import check_lessons as c
    assert c.quiz_spread([1, 1, 1, 1, 1, 1]) and c.quiz_spread([0, 1, 1, 1, 2, 2])
    assert c.quiz_spread([2, 0, 1, 1, 0, 2]) == []
