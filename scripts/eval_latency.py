"""Measure end-to-end /chat latency against a running server.
Run: python scripts/eval_latency.py --url http://localhost:8000 --runs 5"""
import argparse
import statistics
import time

import httpx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--phone", default="+919999900001")
    a = ap.parse_args()
    c = httpx.Client(base_url=a.url, timeout=30)
    otp = c.post("/auth/request-otp", json={"phone": a.phone}).json()["dev_otp"]
    tok = c.post("/auth/verify-otp", json={"phone": a.phone, "otp": otp}).json()["access_token"]
    h = {"Authorization": f"Bearer {tok}"}
    qs = [q for q in open("data/eval/latency_queries.txt").read().splitlines() if q.strip()]
    c.post("/chat", json={"message": "warmup"}, headers=h)
    times = []
    for i in range(a.runs):
        for q in qs:
            t = time.perf_counter()
            r = c.post("/chat", json={"message": q, "session_id": f"lat{i}"}, headers=h)
            r.raise_for_status()
            times.append((time.perf_counter() - t) * 1000)
    times.sort()
    print(f"n={len(times)} mean={statistics.mean(times):.0f}ms p50={times[len(times)//2]:.0f}ms "
          f"p95={times[int(len(times)*0.95)-1]:.0f}ms max={times[-1]:.0f}ms")


if __name__ == "__main__":
    main()
