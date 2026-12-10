"""Measure the latency of a running server (client side, including the network), for both modes.

    python scripts/benchmark.py --url http://localhost:8000 --n 30
"""
import argparse
import json
import statistics
import time
import urllib.request

SAMPLES = [
    "امروز قبول شدم، خیلی خوشحالم!",
    "دلم برای روزهای قدیم خیلی تنگ شده، حالم خوب نیست.",
    "دیگه تحمل این رفتارها رو ندارم، خسته شدم!",
    "تو تاریکی صدای عجیبی شنیدم و ترسیدم.",
    "باورم نمیشه! واقعاً همچین چیزی اتفاق افتاد؟",
]


def call(url: str, text: str, mode: str) -> float:
    data = json.dumps({"text": text, "mode": mode}).encode("utf-8")
    request = urllib.request.Request(url + "/predict", data=data, headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    urllib.request.urlopen(request, timeout=120).read()
    return 1000 * (time.perf_counter() - start)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--n", type=int, default=30, help="requests per mode (after 3 warm-up requests)")
    args = parser.parse_args()
    for mode in ("fast", "accurate"):
        try:
            for i in range(3):
                call(args.url, SAMPLES[i % len(SAMPLES)], mode)                       # warm-up
            times = sorted(call(args.url, SAMPLES[i % len(SAMPLES)], mode) for i in range(args.n))
        except Exception as exc:                                                     # mode not available, server down, ...
            print(f"{mode:9s} failed: {exc}")
            continue
        p95 = times[min(len(times) - 1, int(0.95 * len(times)))]
        print(f"{mode:9s} n={len(times)}  median {statistics.median(times):7.1f} ms   p95 {p95:7.1f} ms   max {times[-1]:7.1f} ms")


if __name__ == "__main__":
    main()
