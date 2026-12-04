import json
import os
import statistics


LOG_FILES = [
    os.path.join("logs", "task1.jsonl"),
    os.path.join("logs", "task2.jsonl"),
    os.path.join("logs", "task3.jsonl"),
    os.path.join("logs", "task4.jsonl"),
]
RESULTS_FILE = "RESULTS.txt"
MIN_TOTAL_SEC = 5700.0


def load_jsonl(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing log file: {path}")
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarize_series(label, rows):
    by_p = {}
    for r in rows:
        by_p.setdefault(r["p"], []).append(r["elapsed_sec"])
    if 1 not in by_p:
        raise ValueError(f"Missing p=1 baseline in {label}")
    t1 = statistics.mean(by_p[1])
    lines = []
    for p in sorted(by_p.keys()):
        tp = statistics.mean(by_p[p])
        eff = t1 / tp
        sg = p * eff
        lines.append(
            f"| {label:<22} | {p:>2} | {tp:>10.2f} | {eff:>10.3f} | {sg:>10.3f} |"
        )
    return lines


def main():
    all_rows = {}
    total_sec = 0.0
    for path in LOG_FILES:
        rows = load_jsonl(path)
        all_rows[path] = rows
        total_sec += sum(r["elapsed_sec"] for r in rows)

    # Verify Task 4 hash consistency
    t4_rows = all_rows[os.path.join("logs", "task4.jsonl")]
    t4_ipc = [r for r in t4_rows if r.get("mode") == "ipc"]
    t4_shm = [r for r in t4_rows if r.get("mode") == "shm"]
    hash_ok = all(r.get("hash_match", False) for r in t4_rows)
    if not hash_ok or len(t4_ipc) != len(t4_shm):
        raise RuntimeError("Task 4 hash verification failed.")

    out = []
    out.append("=" * 70)
    out.append("GUSTAFSON WEAK SCALING LAB - VERIFICATION REPORT")
    out.append("=" * 70)
    out.append(f"Total measured compute time : {total_sec:.2f} s ({total_sec / 60.0:.2f} min)")
    out.append(f"Minimum required time       : {MIN_TOTAL_SEC:.2f} s ({MIN_TOTAL_SEC / 60.0:.2f} min)")
    out.append(f"Time requirement passed     : {'PASS' if total_sec >= MIN_TOTAL_SEC else 'FAIL'}")
    out.append(f"Task 4 IPC vs SHM hashes    : {'PASS' if hash_ok else 'FAIL'}")
    out.append("")
    header = "| Benchmark              |  p | Mean T (s) | Efficiency | Gustafson S |"
    sep =    "|------------------------|----|------------|------------|-------------|"
    out.append(header)
    out.append(sep)
    out.extend(summarize_series("task1_mc", all_rows[os.path.join("logs", "task1.jsonl")]))
    out.append(sep)
    out.extend(summarize_series("task2_membw", all_rows[os.path.join("logs", "task2.jsonl")]))
    out.append(sep)
    out.extend(summarize_series("task3_serial_dom", all_rows[os.path.join("logs", "task3.jsonl")]))
    out.append(sep)
    out.extend(summarize_series("task4_nbody_ipc", t4_ipc))
    out.append(sep)
    out.extend(summarize_series("task4_nbody_shm", t4_shm))
    out.append("=" * 70)

    report = "\n".join(out) + "\n"
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"Report saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()