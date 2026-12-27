from types import SimpleNamespace
import pytest
from house_price_api import app


def test_synthetic_model(monkeypatch):
    model = SimpleNamespace(predict=lambda frame: frame["Gr_Liv_Area"] * 125)
    monkeypatch.setattr(app, "load_artifacts", lambda: (model, ["Gr_Liv_Area"], []))
    valid = {"Gr_Liv_Area": 1200}
    assert app._predict_from_records([valid]) == [150000]
    for value in [None, -1, 0, True, float("nan")]:
        with pytest.raises(ValueError):
            app._predict_from_records([valid, {"Gr_Liv_Area": value}])
    model.predict = lambda _: []
    with pytest.raises(ValueError):
        app._predict_from_records([valid])
