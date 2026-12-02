import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import eval_cic


def _out():
    return json.loads((ROOT / "results" / "cic_results.json").read_text(encoding="utf-8"))


def test_readme_cic_block_matches_json():
    readme = (ROOT / "README.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert eval_cic.render_block(_out()) in readme, "README CIC table is stale: rerun python eval_cic.py"


def test_cic_json_records_environment_seeds_and_date_range():
    out = _out()
    assert out["env"]["scikit_learn"] and out["env"]["python"]
    assert out["seeds"] == eval_cic.SEEDS
    assert "3-7 July 2017" in out["data_date_range"]
    assert out["data_files"]["monday"]["sha256"]
