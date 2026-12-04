import array
import json
import multiprocessing as mp
import os
import time


LOG_PATH = os.path.join("logs", "task2.jsonl")
PROCESS_COUNTS = [1, 2, 4, 8]
REPEATS = 2
PASSES = 40
STRIDE = 17
TARGET_SINGLE_SEC = 165.0


def membw_worker(args):
    n_elems, seed = args
    buf = array.array("Q", ((i * 2654435761 + seed) & 0xFFFFFFFFFFFFFFFF for i in range(n_elems)))
    checksum = 0
    mask = 0xFFFFFFFFFFFFFFFF
    for p_idx in range(PASSES):
        offset = p_idx % STRIDE
        acc = 0
        for i in range(offset, n_elems, STRIDE):
            val = (buf[i] + p_idx) & mask
            buf[i] = val
            acc = (acc + val) & mask
        checksum = (checksum ^ acc) & mask
    return checksum


def calibrate_size(target_sec=TARGET_SINGLE_SEC):
    pilot_n = 2_000_000
    t0 = time.perf_counter()
    membw_worker((pilot_n, 7))
    dt = time.perf_counter() - t0
    scale = target_sec / dt
    calibrated = int(pilot_n * scale)
    # Cap per-process memory around ~240 MB (30M uint64) to avoid OOM on 8 processes
    return max(500_000, min(calibrated, 30_000_000))


def run_experiment(p, n_elems, run_idx):
    tasks = [(n_elems, 100 * run_idx + i + 1) for i in range(p)]
    t0 = time.perf_counter()
    if p == 1:
        results = [membw_worker(tasks[0])]
    else:
        with mp.Pool(processes=p) as pool:
            results = pool.map(membw_worker, tasks)
    elapsed = time.perf_counter() - t0
    combined_checksum = 0
    for c in results:
        combined_checksum ^= c
    return {
        "task": "task2_membw",
        "p": p,
        "run": run_idx,
        "elements_per_proc": n_elems,
        "passes": PASSES,
        "stride": STRIDE,
        "checksum": hex(combined_checksum),
        "elapsed_sec": elapsed,
        "timestamp": time.time(),
    }


def main():
    os.makedirs("logs", exist_ok=True)
    print("[task2_membw] Calibrating memory workload...")
    n_elems = calibrate_size()
    print(f"[task2_membw] Calibrated elements per process: {n_elems:,}")

    with open(LOG_PATH, "w", encoding="utf-8") as f:
        for p in PROCESS_COUNTS:
            for r in range(1, REPEATS + 1):
                rec = run_experiment(p, n_elems, r)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(
                    f"[task2_membw] p={p} run={r}/{REPEATS} "
                    f"elapsed={rec['elapsed_sec']:.2f}s checksum={rec['checksum']}"
                )
    print(f"[task2_membw] Done. Log saved to {LOG_PATH}")


if __name__ == "__main__":
    main()