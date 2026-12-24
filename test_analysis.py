from analysis import load, run


def test_model_beats_chance_and_outputs_are_consistent():
    df = load()
    results = run(df)
    assert results["customers"] == len(df)
    assert all(m["test"] > 0.75 for m in results["models"])
    assert sum(s["n"] for s in results["segments"]["Contract"]) == len(df)
    assert all(0 <= p <= 1 for p, _ in results["scores"])
