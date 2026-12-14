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
    assert list(ref) == [r["if_pred"] for r in results]
    assert all((r["top_feature"] is not None) == r["is_anomaly"] for r in results)   # SHAP only for alerts
    # Batch and single-record paths must agree identically
    for rec, batch_res in zip(head[FEATURES].to_dict("records")[:25], results[:25]):
        assert det.predict_one(rec) == batch_res
    assert det.train_metrics and 0.0 <= det.train_metrics["f1"] <= 1.0


def test_shap_targets_if_model_across_all_4_features_and_fusion_non_degenerate():
    """Regression test: fails on old detector.py (where SHAP ran on 3-feature rf_model and 0.6/0.4 vote collapsed to IF)."""
    df = generate_synthetic(n=800, seed=7)
    det = EnsembleDetector(if_n_estimators=60, rf_n_estimators=60)
    det.train(df)

    # 1. Pure packet-rate surge with normal Volume/Requests/Latency MUST attribute Packet_Transmission_Rate_pps
    # (impossible on old detector.py because Packet_Transmission_Rate_pps was excluded from RF_FEATURES!)
    pps_surge = {
        "Packet_Transmission_Rate_pps": 1200.0,
        "Data_Volume_KBps": 549.0,
        "Requests_per_SM": 23.0,
        "Network_Latency_ms": 33.0,
    }
    res = det.predict_one(pps_surge)
    assert res["is_anomaly"] is True
    assert res["top_feature"] == "Packet_Transmission_Rate_pps"

    # 2. Non-degenerate quantile score fusion: RF residual can tip or suppress borderline IF decisions
    # Sweep packet-rate with moderately elevated other features to find a point where ensemble != IF_alone
    found_diff = False
    for pps in [45.0, 110.0, 205.0, 225.0, 245.0, 265.0, 310.0]:
        for vol in [550.0, 920.0, 1050.0]:
            cand = {
                "Packet_Transmission_Rate_pps": pps,
                "Data_Volume_KBps": vol,
                "Requests_per_SM": 58.0,
                "Network_Latency_ms": 58.0,
            }
            out = det.predict_one(cand)
            if out["is_anomaly"] != bool(out["if_pred"]):
                found_diff = True
                break
        if found_diff:
            break
    assert found_diff, "Quantile score fusion should allow RF residual to flip borderline IF decisions"


def test_nicegui_simulation_scoped_per_client():
    src = Path("frontend/app.py").read_text(encoding="utf-8")
    assert "global _sim_task" not in src
    assert "on_disconnect" in src


def test_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "alerts.db"))
    asyncio.run(_pipeline(tmp_path / "model.pkl"))


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        db.DB_PATH = str(Path(t) / "alerts.db")
        asyncio.run(_pipeline(Path(t) / "model.pkl"))
