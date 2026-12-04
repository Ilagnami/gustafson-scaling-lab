import array
import hashlib
import json
import math
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import random
import time


LOG_PATH = os.path.join("logs", "task4.jsonl")
PROCESS_COUNTS = [1, 2, 4, 8]
STEPS = 25
DT = 0.01
SOFTENING = 1e-4
TARGET_SINGLE_SEC = 185.0


def init_bodies(n, seed=12345):
    rng = random.Random(seed)
    x = [rng.uniform(-10.0, 10.0) for _ in range(n)]
    y = [rng.uniform(-10.0, 10.0) for _ in range(n)]
    vx = [rng.uniform(-0.5, 0.5) for _ in range(n)]
    vy = [rng.uniform(-0.5, 0.5) for _ in range(n)]
    m = [rng.uniform(0.5, 2.0) for _ in range(n)]
    return x, y, vx, vy, m


def state_hash(x, y, vx, vy):
    h = hashlib.sha256()
    for arr in (x, y, vx, vy):
        for v in arr:
            h.update(f"{v:.8f},".encode("ascii"))
    return h.hexdigest()


def ipc_step_chunk(args):
    start, end, x, y, vx, vy, m = args
    n = len(x)
    out_x = []
    out_y = []
    out_vx = []
    out_vy = []
    for i in range(start, end):
        xi = x[i]
        yi = y[i]
        ax = 0.0
        ay = 0.0
        for j in range(n):
            if i == j:
                continue
            dx = x[j] - xi
            dy = y[j] - yi
            dist2 = dx * dx + dy * dy + SOFTENING
            inv_d = 1.0 / math.sqrt(dist2)
            inv_d3 = inv_d * inv_d * inv_d
            f = m[j] * inv_d3
            ax += dx * f
            ay += dy * f
        nvx = vx[i] + ax * DT
        nvy = vy[i] + ay * DT
        out_vx.append(nvx)
        out_vy.append(nvy)
        out_x.append(xi + nvx * DT)
        out_y.append(yi + nvy * DT)
    return start, out_x, out_y, out_vx, out_vy


def run_nbody_ipc(n, p):
    x, y, vx, vy, m = init_bodies(n)
    chunks = []
    base = n // p
    rem = n % p
    cur = 0
    for i in range(p):
        sz = base + (1 if i < rem else 0)
        chunks.append((cur, cur + sz))
        cur += sz

    t0 = time.perf_counter()
    if p == 1:
        for _ in range(STEPS):
            _, nx, ny, nvx, nvy = ipc_step_chunk((0, n, x, y, vx, vy, m))
            x, y, vx, vy = nx, ny, nvx, nvy
    else:
        with mp.Pool(processes=p) as pool:
            for _ in range(STEPS):
                tasks = [(s, e, x, y, vx, vy, m) for (s, e) in chunks]
                res = pool.map(ipc_step_chunk, tasks)
                nx = [0.0] * n
                ny = [0.0] * n
                nvx = [0.0] * n
                nvy = [0.0] * n
                for s, cx, cy, cvx, cvy in res:
                    sz = len(cx)
                    nx[s : s + sz] = cx
                    ny[s : s + sz] = cy
                    nvx[s : s + sz] = cvx
                    nvy[s : s + sz] = cvy
                x, y, vx, vy = nx, ny, nvx, nvy
    elapsed = time.perf_counter() - t0
    return elapsed, state_hash(x, y, vx, vy)


def shm_worker(start, end, n, shm_name, barrier):
    shm = shared_memory.SharedMemory(name=shm_name)
    try:
        # Layout in doubles (8 bytes each):
        # [0..n): x, [n..2n): y, [2n..3n): vx, [3n..4n): vy, [4n..5n): m
        # [5n..6n): nx, [6n..7n): ny, [7n..8n): nvx, [8n..9n): nvy
        view = memoryview(shm.buf).cast("d")
        for _ in range(STEPS):
            for i in range(start, end):
                xi = view[i]
                yi = view[n + i]
                ax = 0.0
                ay = 0.0
                for j in range(n):
                    if i == j:
                        continue
                    dx = view[j] - xi
                    dy = view[n + j] - yi
                    dist2 = dx * dx + dy * dy + SOFTENING
                    inv_d = 1.0 / math.sqrt(dist2)
                    inv_d3 = inv_d * inv_d * inv_d
                    f = view[4 * n + j] * inv_d3
                    ax += dx * f
                    ay += dy * f
                nvx = view[2 * n + i] + ax * DT
                nvy = view[3 * n + i] + ay * DT
                view[7 * n + i] = nvx
                view[8 * n + i] = nvy
                view[5 * n + i] = xi + nvx * DT
                view[6 * n + i] = yi + nvy * DT
            barrier.wait()
            for i in range(start, end):
                view[i] = view[5 * n + i]
                view[n + i] = view[6 * n + i]
                view[2 * n + i] = view[7 * n + i]
                view[3 * n + i] = view[8 * n + i]
            barrier.wait()
        view.release()
    finally:
        shm.close()


def run_nbody_shm(n, p):
    x, y, vx, vy, m = init_bodies(n)
    total_doubles = 9 * n
    shm = shared_memory.SharedMemory(create=True, size=total_doubles * 8)
    try:
        view = memoryview(shm.buf).cast("d")
        for i in range(n):
            view[i] = x[i]
            view[n + i] = y[i]
            view[2 * n + i] = vx[i]
            view[3 * n + i] = vy[i]
            view[4 * n + i] = m[i]

        chunks = []
        base = n // p
        rem = n % p
        cur = 0
        for i in range(p):
            sz = base + (1 if i < rem else 0)
            chunks.append((cur, cur + sz))
            cur += sz

        barrier = mp.Barrier(p)
        t0 = time.perf_counter()
        if p == 1:
            shm_worker(0, n, n, shm.name, barrier)
        else:
            procs = [
                mp.Process(target=shm_worker, args=(s, e, n, shm.name, barrier))
                for (s, e) in chunks
            ]
            for pr in procs:
                pr.start()
            for pr in procs:
                pr.join()
        elapsed = time.perf_counter() - t0

        fx = [view[i] for i in range(n)]
        fy = [view[n + i] for i in range(n)]
        fvx = [view[2 * n + i] for i in range(n)]
        fvy = [view[3 * n + i] for i in range(n)]
        view.release()
        h = state_hash(fx, fy, fvx, fvy)
    finally:
        shm.close()
        shm.unlink()
    return elapsed, h


def calibrate_n1(target_sec=TARGET_SINGLE_SEC):
    pilot_n = 250
    t0 = time.perf_counter()
    run_nbody_ipc(pilot_n, 1)
    dt = time.perf_counter() - t0
    # N-body is O(N^2), so N scales with sqrt(target_sec / dt)
    n1 = int(pilot_n * math.sqrt(target_sec / dt))
    return max(n1, 100)


def main():
    os.makedirs("logs", exist_ok=True)
    print("[task4_nbody_weak] Calibrating N1...")
    n1 = calibrate_n1()
    print(f"[task4_nbody_weak] Calibrated N1={n1}")

    with open(LOG_PATH, "w", encoding="utf-8") as f:
        for p in PROCESS_COUNTS:
            n_p = int(round(math.sqrt(p) * n1))
            t_ipc, h_ipc = run_nbody_ipc(n_p, p)
            t_shm, h_shm = run_nbody_shm(n_p, p)
            match = h_ipc == h_shm
            rec_ipc = {
                "task": "task4_nbody_weak",
                "mode": "ipc",
                "p": p,
                "n_bodies": n_p,
                "steps": STEPS,
                "elapsed_sec": t_ipc,
                "state_hash": h_ipc,
                "hash_match": match,
                "timestamp": time.time(),
            }
            rec_shm = {
                "task": "task4_nbody_weak",
                "mode": "shm",
                "p": p,
                "n_bodies": n_p,
                "steps": STEPS,
                "elapsed_sec": t_shm,
                "state_hash": h_shm,
                "hash_match": match,
                "timestamp": time.time(),
            }
            f.write(json.dumps(rec_ipc) + "\n")
            f.write(json.dumps(rec_shm) + "\n")
            f.flush()
            print(
                f"[task4_nbody_weak] p={p} N={n_p} "
                f"IPC={t_ipc:.2f}s SHM={t_shm:.2f}s hash_match={match}"
            )
            if not match:
                raise RuntimeError(f"Hash mismatch for p={p}: {h_ipc} != {h_shm}")
    print(f"[task4_nbody_weak] Done. Log saved to {LOG_PATH}")


if __name__ == "__main__":
    main()