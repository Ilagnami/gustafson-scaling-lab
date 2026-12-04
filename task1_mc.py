import json
import multiprocessing as mp
import os
import random
import time


LOG_PATH = os.path.join("logs", "task1.jsonl")
PROCESS_COUNTS = [1, 2, 4, 8]
REPEATS = 3
TARGET_SINGLE_SEC = 180.0


def mc_worker(args):
    n_samples, seed = args
    rng = random.Random(seed)
    inside = 0
    for _ in range(n_samples):
        x = rng.random()
        y = rng.random()
        if x * x + y * y <= 1.0:
            inside += 1
    return inside


def calibrate_samples(target_sec=TARGET_SINGLE_SEC):
    pilot_n = 2_000_000
    t0 = time.perf_counter()
    mc_worker((pilot_n, 42))
    dt = time.perf_counter() - t0
    rate = pilot_n / dt
    calibrated = int(rate * target_sec)
    return max(calibrated, 100_000)


def run_experiment(p, n_per_proc, run_idx):
    tasks = [(n_per_proc, 1000 * run_idx + i + 1) for i in range(p)]
    t0 = time.perf_counter()
    if p == 1:
        results = [mc_worker(tasks[0])]
    else:
        with mp.Pool(processes=p) as pool:
            results = pool.map(mc_worker, tasks)
    elapsed = time.perf_counter() - t0
    total_inside = sum(results)
    total_samples = n_per_proc * p
    pi_est = 4.0 * total_inside / total_samples
    return {
        "task": "task1_mc",
        "p": p,
        "run": run_idx,
        "samples_per_proc": n_per_proc,
        "total_samples": total_samples,
        "pi_estimate": pi_est,
        "elapsed_sec": elapsed,
        "timestamp": time.time(),
    }


def main():
    os.makedirs("logs", exist_ok=True)
    print("[task1_mc] Calibrating workload...")
    n_per_proc = calibrate_samples()
    print(f"[task1_mc] Calibrated samples per process: {n_per_proc:,}")

    with open(LOG_PATH, "w", encoding="utf-8") as f:
        for p in PROCESS_COUNTS:
            for r in range(1, REPEATS + 1):
                rec = run_experiment(p, n_per_proc, r)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(
                    f"[task1_mc] p={p} run={r}/{REPEATS} "
                    f"elapsed={rec['elapsed_sec']:.2f}s pi={rec['pi_estimate']:.6f}"
                )
    print(f"[task1_mc] Done. Log saved to {LOG_PATH}")


if __name__ == "__main__":
    main()