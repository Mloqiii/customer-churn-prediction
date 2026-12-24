from analysis import load, run


def test_model_beats_chance_and_outputs_are_consistent():
    df = load()
    results = run(df)
    assert results["customers"] == len(df)
    assert all(m["test"] > 0.75 for m in results["models"])
    assert sum(s["n"] for s in results["segments"]["Contract"]) == len(df)
    assert all(0 <= p <= 1 for p, *_ in results["scores"])

    # The dashboard counts these rows itself, so they must agree with the data
    monthly = results["fields"][0]["options"].index("Month-to-month")
    match = [r for r in results["rows"] if r[0] == monthly]
    expected = df.loc[df["Contract"] == "Month-to-month", "Churn"]
    assert (len(match), sum(r[-1] for r in match)) == (len(expected), expected.sum())
    assert results["scores"] == sorted(results["scores"], key=lambda r: -r[0])
