# Security

## Threat model

This system sits **inside** a smart grid operations network, receiving traffic telemetry from smart meters and DAPs. It is not internet-facing by design.

| Threat | Impact | Mitigated? |
|---|---|---|
| Adversarial / low-and-slow inputs inside IF boundary | Model bypass (`synthetic_overlap` recall = 0.40) | No — because `w_IF = 0.6 >= 0.5`, IF alone decides binary alerts; RF only affects severity |
| Model poisoning during retrain | Degraded detection | No — retrain endpoint has no auth by default |
| Alert log tampering | False audit trail | No — SQLite file, no write audit |
| Data exfiltration via API | Raw traffic leaks | No — endpoints are unauthenticated by default |
| DoS against the IDS itself | Detector goes down | Partial — inference runs in a thread pool so the event loop stays free; no rate limiting |

---

## Current security posture (default)

- **No authentication by default** (`API_KEY` empty). Set `API_KEY` to require an `X-API-Key` header on every route except `/health` (`/ws/stream` takes `?api_key=`). Without it: air-gapped lab/staging only.
- **No TLS**. Run behind an nginx reverse proxy with TLS in production.
- **CORS** allows only `CORS_ORIGINS` (default `http://localhost:8080`). Set it to the NiceGUI host in production.
- SQLite file at `models/alerts.db` is readable by any process with FS access.

---

## Production hardening checklist

```bash
# 1. API key auth — set API_KEY in .env (enforced by backend/auth.py)
API_KEY=your-secret-here           # set in .env

# 2. Set the allowed origin in .env
CORS_ORIGINS=http://your-nicegui-host:8080

# 3. TLS — nginx snippet
server {
    listen 443 ssl;
    ssl_certificate     /etc/ssl/certs/grid-ids.crt;
    ssl_certificate_key /etc/ssl/private/grid-ids.key;
    location / { proxy_pass http://localhost:8000; }
}

# 4. POST /train is covered by the same API_KEY check

# 5. SQLite → Postgres for multi-instance or audit requirements
# Swap aiosqlite for asyncpg in db.py
```

---

## Model security

**Adversarial robustness**: An attacker who knows IF's contamination rate or conducts a low-and-slow flood (`synthetic_overlap`, where attack means sit ~1.5 SD above normal) can evade detection (recall drops from 1.00 to 0.40). Because `w_IF = 0.6 >= 0.5` and `w_RF = 0.4 < 0.5`, the binary alert decision is determined solely by Isolation Forest; the RF residual only influences the 4-tier severity score and SHAP explanation. A future improvement is to recalibrate voting weights/thresholds on held-out validation data and add temporal features (e.g., request inter-arrival jitter).

**Model artefact integrity**: `models/saved/ensemble_detector.pkl` is a Python pickle. Do not load pickle files from untrusted sources. If the model file is delivered over a network, sign it with `hashlib.sha256` and verify before loading.

```python
# Verify before loading
import hashlib, pathlib
expected = "abc123..."   # known good hash stored separately
actual = hashlib.sha256(pathlib.Path("models/saved/ensemble_detector.pkl").read_bytes()).hexdigest()
assert actual == expected, "Model file tampered"
```

---

## Reporting a vulnerability

Open a GitHub issue with the label `security`. For sensitive disclosures, email the maintainer directly. Do not post exploit code publicly before a patch is available.
