from edrift.bench.final import given_up, refusal


def why(
    run: str, kind: str = "c5", model: str = "claude-opus-5-5", *, effort: str = "medium", overwrite: bool = False
) -> str | None:
    return refusal(run, kind, model, effort=effort, max_tokens=32000, max_turns=12, overwrite=overwrite)


def test_a_test_run_carries_the_name_it_is_scored_under() -> None:
    assert why("test_c5_opus") is None and why("test_c5_opus_3") is None and why("test_c5_opus_r2_0") is None
    assert why("test_c0_opus", "c0") is None and why("test_c5_haiku_r3", model="claude-haiku-5-5") is None
    for name in ("c5_opus", "test_c5", "test_c5_gemini", "test_c5_opus_again", "test_c5_opus_r4"):
        assert "name it" in (why(name) or "")
    assert "must be c5 on claude-sonnet-5-5" in (why("test_c5_sonnet") or "")
    assert "must be c0" in (why("test_c0_opus") or "")
    assert "only C5" in (why("test_c4_opus_r2", "c4") or "")


def test_a_test_run_keeps_the_frozen_settings_and_its_answers() -> None:
    assert "frozen settings" in (why("test_c5_opus", effort="high") or "")
    assert "never discarded" in (why("test_c5_opus", overwrite=True) or "")


def test_a_case_is_given_up_after_three_failures_only() -> None:
    failures = ["a", "b", "a", "c", "a", "b", "c", "c"]
    assert given_up(failures, answered={"c"}) == ["a"]
