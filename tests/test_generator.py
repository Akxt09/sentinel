from sentinel.data.generator import generate_dataset


def test_deterministic_for_seed():
    _, a = generate_dataset(seed=7, n_accounts=100, n_days=10)
    _, b = generate_dataset(seed=7, n_accounts=100, n_days=10)
    assert a.equals(b)


def test_all_typologies_present(dataset):
    _, txns = dataset
    typologies = set(txns.loc[txns["is_laundering"] == 1, "typology"])
    assert typologies == {
        "structuring",
        "mule_fan_in",
        "layering_chain",
        "dormant_burst",
    }


def test_realistic_class_imbalance(dataset):
    _, txns = dataset
    rate = txns["is_laundering"].mean()
    assert 0.005 < rate < 0.20


def test_structuring_amounts_under_threshold(dataset):
    _, txns = dataset
    s = txns[txns["typology"] == "structuring"]
    assert (s["amount"] >= 9_000).all()
    assert (s["amount"] < 10_000).all()
