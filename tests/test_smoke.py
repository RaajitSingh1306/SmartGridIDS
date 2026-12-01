import asyncio
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.data_gen import generate_synthetic, load_dataset, random_record
from backend.detector import FEATURES, EnsembleDetector
from backend.config import settings
from backend import db


async def _pipeline(model_path):
    print("1. Loading/generating data...")
    df, is_real = load_dataset(settings.data_path)
    print(f"   Data shape: {df.shape}, Real: {is_real}")

    print("2. Training EnsembleDetector...")
    det = EnsembleDetector(
        if_n_estimators=50,  # fast test
        rf_n_estimators=50,
    )
    metrics = det.train(df)
    print(f"   Metrics: {metrics}")

    print("3. Testing prediction & SHAP...")
    rec = random_record(anomaly=True)
    res = det.predict_one(rec)
    print(f"   Anomaly result: is_anomaly={res['is_anomaly']}, severity={res['severity']}, top_feature={res['top_feature']}")

    print("4. Testing save & load...")
    det.save(model_path)
    loaded = EnsembleDetector.load(model_path)
    assert loaded.is_trained
    print(f"   Loaded is_trained: {loaded.is_trained}")

    print("5. Testing Database...")
    await db.init_db()
    alert_id = await db.insert_alert(res, rec)
    count = await db.count_alerts()
    alerts = await db.get_alerts(limit=5)
    print(f"   Inserted alert id={alert_id}, count={count}, fetched={len(alerts)}")
    assert count == 1 and len(alerts) == 1

    print("\n[SUCCESS] Pipeline and models validated!")


def test_readme_results_block_matches_json():
    import json
    import eval_ids
    out = json.load(open("results/ids_results.json", encoding="utf-8"))
    readme = open("README.md", encoding="utf-8").read().replace("\r\n", "\n")
    assert eval_ids.render_block(out) in readme, "README results table is stale: rerun python eval_ids.py"


def test_predict_one_matches_vectorised_models():
    df = generate_synthetic(n=600, seed=1)
    det = EnsembleDetector(if_n_estimators=50, rf_n_estimators=50)
    det.train(df)
    head = df.head(200)
    ref = (det.if_model.predict(det.scaler.transform(head[FEATURES].values.astype(float))) == -1).astype(int)
    results = det.predict_batch(head[FEATURES].to_dict("records"))
    assert list(ref) == [r["if_pred"] for r in results]                   # IF score computed once == predict()
    assert all(r["is_anomaly"] == bool(r["if_pred"]) for r in results)     # README claim: ensemble == IF alone
    assert all((r["top_feature"] is not None) == r["is_anomaly"] for r in results)   # SHAP only for alerts
    assert det.train_metrics and 0.0 <= det.train_metrics["f1"] <= 1.0


def test_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "alerts.db"))
    asyncio.run(_pipeline(tmp_path / "model.pkl"))


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        db.DB_PATH = str(Path(t) / "alerts.db")
        asyncio.run(_pipeline(Path(t) / "model.pkl"))
