import hashlib
import json
import multiprocessing as mp
import os
import time


LOG_PATH = os.path.join("logs", "task3.jsonl")
PROCESS_COUNTS = [1, 2, 4, 8]
REPEATS = 2
TARGET_SINGLE_SEC = 160.0
FILTER_PREFIX = "00"


def hash_worker(args):
    n_items, worker_id, run_idx = args
    kept = []
    prefix_bytes = f"r{run_idx}_w{worker_id}_".encode("ascii")
    for i in range(n_items):
        digest = hashlib.sha256(prefix_bytes + str(i).encode("ascii")).hexdigest()
        if digest.startswith(FILTER_PREFIX):
            kept.append(digest)
    return kept


def calibrate_items(target_sec=TARGET_SINGLE_SEC):
    pilot_n = 300_000
    t0 = time.perf_counter()
    kept = hash_worker((pilot_n, 0, 0))
    _ = sorted(set(kept))
    dt = time.perf_counter() - t0
    rate = pilot_n / dt
    return max(int(rate * target_sec), 50_000)


def run_experiment(p, n_per_proc, run_idx):
    tasks = [(n_per_proc, i, run_idx) for i in range(p)]
    t_start = time.perf_counter()

    if p == 1:
        parts = [hash_worker(tasks[0])]
    else:
        with mp.Pool(processes=p) as pool:
            parts = pool.map(hash_worker, tasks)
    t_par_end = time.perf_counter()

    # Serial bottleneck: merge, deduplicate, and sort in main process
    merged = set()
    for part in parts:
        merged.update(part)
    sorted_hashes = sorted(merged)
    t_end = time.perf_counter()

    par_sec = t_par_end - t_start
    serial_sec = t_end - t_par_end
    total_sec = t_end - t_start

    return {
        "task": "task3_serial_dom",
        "p": p,
        "run": run_idx,
        "items_per_proc": n_per_proc,
        "unique_kept": len(sorted_hashes),
        "parallel_sec": par_sec,
        "serial_sec": serial_sec,
        "elapsed_sec": total_sec,
        "timestamp": time.time(),
    }


def main():
    os.makedirs("logs", exist_ok=True)
    print("[task3_serial_dom] Calibrating hash workload...")
    n_per_proc = calibrate_items()
    print(f"[task3_serial_dom] Calibrated items per process: {n_per_proc:,}")

    with open(LOG_PATH, "w", encoding="utf-8") as f:
        for p in PROCESS_COUNTS:
            for r in range(1, REPEATS + 1):
                rec = run_experiment(p, n_per_proc, r)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(
                    f"[task3_serial_dom] p={p} run={r}/{REPEATS} "
                    f"total={rec['elapsed_sec']:.2f}s "
                    f"(par={rec['parallel_sec']:.2f}s, ser={rec['serial_sec']:.2f}s) "
                    f"kept={rec['unique_kept']}"
                )
    print(f"[task3_serial_dom] Done. Log saved to {LOG_PATH}")


if __name__ == "__main__":
    main()