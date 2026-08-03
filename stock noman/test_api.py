"""Quick API test script for the Stock Prediction Flask app."""
import urllib.request
import json

BASE = "http://127.0.0.1:5000"

def get(path):
    try:
        r = urllib.request.urlopen(BASE + path)
        return json.loads(r.read())
    except Exception as e:
        return {"error": str(e)}

def post_json(path, body):
    try:
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            BASE + path, data=data, method="POST",
            headers={"Content-Type": "application/json"}
        )
        r = urllib.request.urlopen(req)
        return json.loads(r.read())
    except Exception as e:
        return {"error": str(e)}

print("=" * 60)
print("TESTING FLASK API")
print("=" * 60)

# Test 1: Home
try:
    r = urllib.request.urlopen(BASE + "/")
    print(f"GET /         -> HTTP {r.status} OK")
except Exception as e:
    print(f"GET /         -> ERROR: {e}")

# Test 2: Status
d = get("/api/status")
print(f"GET /api/status -> {d}")

# Test 3: Upload via multipart
import os, email.mime.multipart, email.mime.base, email.encoders
try:
    import requests
    with open("data/sample_stock_data.csv", "rb") as f:
        resp = requests.post(BASE + "/api/upload", files={"file": ("sample_stock_data.csv", f, "text/csv")})
    d = resp.json()
    print(f"POST /api/upload -> success={d.get('success')} rows={d.get('rows')}")
except ImportError:
    print("POST /api/upload -> Skipped (requests not installed)")
except Exception as e:
    print(f"POST /api/upload -> ERROR: {e}")

# Test 4: Preprocess (requires upload first)
d = post_json("/api/preprocess", {})
if d.get("success"):
    print(f"POST /api/preprocess -> OK | n_train={d.get('n_train')} n_test={d.get('n_test')}")
else:
    print(f"POST /api/preprocess -> {d}")

# Test 5: Train
d = post_json("/api/train", {"n_estimators": 50, "random_state": 42})
if d.get("success"):
    lr = d.get("lr_metrics", {})
    rf = d.get("rf_metrics", {})
    print(f"POST /api/train -> LR R2={lr.get('r2')} RF R2={rf.get('r2')} Best={d.get('comparison',{}).get('best_model')}")
else:
    print(f"POST /api/train -> {d}")

# Test 6: Single prediction
d = post_json("/api/predict", {"open": 2450, "high": 2500, "low": 2420, "volume": 5000000})
if d.get("success"):
    print(f"POST /api/predict -> LR={d.get('lr_prediction')} RF={d.get('rf_prediction')}")
else:
    print(f"POST /api/predict -> {d}")

print("=" * 60)
print("All tests complete!")
