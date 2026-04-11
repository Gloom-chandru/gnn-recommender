"""Quick test of all API endpoints."""
import json
import requests

BASE = "http://127.0.0.1:8000"

def test(name, url, params=None):
    print(f"\n{'='*50}")
    print(f"TEST: {name}")
    print(f"URL: {url}")
    try:
        r = requests.get(url, params=params, timeout=30)
        print(f"Status: {r.status_code}")
        if r.ok:
            d = r.json()
            print(json.dumps(d, indent=2, default=str)[:600])
        else:
            print(f"ERROR: {r.text[:500]}")
        return r.status_code
    except Exception as e:
        print(f"EXCEPTION: {e}")
        return 0

results = {}

results["health"] = test("Health", f"{BASE}/health")
results["recommend"] = test("Recommend", f"{BASE}/recommend", {"user_id": 1, "top_k": 3, "lang": "en"})
results["explain"] = test("Explain", f"{BASE}/explain", {"user_id": 1, "item_id": 50})
results["item_detail"] = test("Item Detail", f"{BASE}/items/1")
results["item_similar"] = test("Item Similar", f"{BASE}/items/1/similar", {"top_k": 3})
results["cold_start"] = test("Cold Start", f"{BASE}/cold-start/recommend", {"genres": "Action,Comedy", "top_k": 3})
results["dashboard"] = test("Dashboard", f"{BASE}/evaluation/dashboard")
results["ablation"] = test("Ablation", f"{BASE}/evaluation/ablation")
results["metrics"] = test("Metrics", f"{BASE}/metrics")

print(f"\n{'='*50}")
print("SUMMARY:")
for name, code in results.items():
    status = "OK" if 200 <= code < 300 else ("EXPECTED" if code == 404 else "FAIL")
    print(f"  {name:20s} -> {code} {status}")
