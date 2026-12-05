from __future__ import annotations

import argparse
import json
import platform
import sys

from src.reporting.run_sim import run_simulation


def main() -> None:
    parser = argparse.ArgumentParser(description="Scale & Latency Benchmarks for Problem 5")
    parser.add_argument("--clients", default="50,500,5000")
    parser.add_argument("--days", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    client_counts = [int(x.strip()) for x in args.clients.split(",") if x.strip()]
    results = []
    for count in client_counts:
        summary = run_simulation(
            num_clients=count,
            total_days=args.days,
            seed=args.seed,
            db_path=f"artifacts/bench_{count}.db",
            include_red_team=True,
        )
        results.append(summary.__dict__)

    output = {
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor(),
            "seed": args.seed,
            "horizon_days": args.days,
        },
        "benchmarks": results,
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
