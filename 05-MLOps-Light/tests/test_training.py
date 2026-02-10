import os
import joblib
from train import train

def test_train_creates_artifact(tmp_path, monkeypatch):
    # run training in temp dir
    monkeypatch.chdir(tmp_path)
    os.makedirs("artifacts", exist_ok=True)
    train()
    assert os.path.exists("artifacts/iris_model.joblib")
    art = joblib.load("artifacts/iris_model.joblib")
    assert 0.0 <= art["accuracy"] <= 1.0
