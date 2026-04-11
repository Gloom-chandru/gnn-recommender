import requests, json
r = requests.get("http://127.0.0.1:8000/evaluation/dashboard")
print(f"Status: {r.status_code}")
d = r.json()
if r.ok:
    print(f"Models: {d.get('models', [])}")
    print(f"K values: {d.get('k_values', [])}")
    best = d.get("best_model", "")
    ndcg = d.get("best_ndcg_at_10", 0)
    print(f"Best: {best} NDCG@10={ndcg:.4f}")
    metrics = d.get("metrics", [])
    print(f"Num metrics: {len(metrics)}")
    for m in metrics[:6]:
        print(f"  {m['model']:15s} K={m['k']:2d} P={m['precision']:.4f} R={m['recall']:.4f} NDCG={m['ndcg']:.4f} HR={m['hit_rate']:.4f}")
else:
    print(f"Error: {d}")
