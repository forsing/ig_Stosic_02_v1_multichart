from __future__ import annotations

# IG = Information Geometry (informaciona geometrija) 

"""
inspiration / upgrade  <--->  inspiracija / nadogradnja


Dragan Stošić / dva rada LUCES / ESP32 osvetljenje: 

1. Empirijska IG: Fisher metric, Multi-Chart (kad signal padne prelaz chartova), Christoffel / Levi-Civita, Histerezis.
https://zenodo.org/records/20094759
(DOI 10.5281/zenodo.20094759) — Fisher, chartovi, Christoffel, histerezis.

2. Ceo experimentalni sloj (paper + data + PVS) — ovo je „journal-ready“ paket. 
isti Manifold + mikro-ekscitacija + Fisher-preconditioned kontrola (A/B −25% jitter) + PVS dokazi + senzorski CSV.
https://zenodo.org/records/20389804
(novija PDF verzija: https://zenodo.org/records/20393695)
Naslov: Excitation-Dependent Observability Geometry…
Sadrži: paper 15 str, 6 CSV (boot…), serial logovi, PVS dokazi, A/B Boot 291 (GEO −25% jitter).
"""


"""
Fisher metrika na porodici raspodela nad istorijom (npr. frekvencije / uslovne raspodele)
multi-chart kad „observabilnost“ padne (npr. drugačiji režim / era)
natural gradient (Fisher precondition) ako nešto optimizujem 
histerezis putanja kroz vreme
mikro-ekscitacija (loto ne možeš da „probudiš“ kao lampu); PVS dokazi.
"""



"""
sledeći sloj posle 01 (metrika) i 02 (chart/veza/putanja): kontrola observabilnosti
Observability / ekscitacija 

Ne samo meriti ρ, nego lokalno „probuditi“ signal: male perturbacije last-a / bootstrap nosača → gde Fisher/ρ najjače reaguje → skor → next.

multi-chart — kad uslovni signal padne, prelaz na drugi chart.

ρ = ||p_pair − p_glob||; τ = medijan istorije.
ρ≥τ → U1 (par Fisher); inače U2 (overdue). Ban last → next.

Observabilnost ρ = ||p_cond − p_glob||_2 na par-uslovnoj raspodeli (v5).
  Chart U1 (ρ ≥ τ): skor iz par Fisher (p_cond − p_glob)·√g
  Chart U2 (ρ < τ): signal „pao“ → overdue/gap simplex + Fisher

τ = medijan ρ_t na rolling historical last-ovima (isti recept).
Ban y∈last. Jedna next. CSV ceo, seed=39.
"""



import csv
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

SEED = 39
FRONT_N = 39
FRONT_SELECT = 7
MIN_PAIR = 20
# koliko istorijskih „last“ tačaka za medijan τ (bez trenutnog last)
RHO_CALIB = 200
CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "loto7_4650_k56.csv"

np.random.seed(SEED)


def load_draws(csv_path: Path = CSV_PATH) -> np.ndarray:
    draws = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if len(row) < FRONT_SELECT:
                continue
            try:
                draw = sorted(int(x.strip()) for x in row[:FRONT_SELECT])
            except ValueError:
                continue
            if len(draw) == FRONT_SELECT and all(1 <= x <= FRONT_N for x in draw):
                if len(set(draw)) == FRONT_SELECT:
                    draws.append(draw)
    if not draws:
        raise ValueError(f"Nema validnih kola u {csv_path}")
    return np.array(draws, dtype=int)


def global_p(draws: np.ndarray) -> np.ndarray:
    cnt = Counter(draws.reshape(-1).tolist())
    n_slots = len(draws) * FRONT_SELECT
    return np.array([cnt.get(i, 0) / n_slots for i in range(1, FRONT_N + 1)], dtype=float)


def pair_transition_tables(draws: np.ndarray) -> tuple[dict, dict]:
    present = np.zeros((len(draws), FRONT_N), dtype=np.uint8)
    for i, d in enumerate(draws):
        for x in d.tolist():
            present[i, int(x) - 1] = 1
    pair_count: dict[tuple[int, int], int] = {}
    pair_next: dict[tuple[int, int], np.ndarray] = {}
    for t in range(len(draws) - 1):
        xs = np.where(present[t] == 1)[0]
        ys = np.where(present[t + 1] == 1)[0]
        for a, b in combinations(xs.tolist(), 2):
            key = (a, b) if a < b else (b, a)
            pair_count[key] = pair_count.get(key, 0) + 1
            if key not in pair_next:
                pair_next[key] = np.zeros(FRONT_N, dtype=np.float64)
            for yi in ys:
                pair_next[key][yi] += 1.0
    return pair_count, pair_next


def conditional_from_query_pairs(
    query: np.ndarray,
    pair_count: dict,
    pair_next: dict,
    min_pair: int = MIN_PAIR,
) -> np.ndarray:
    carriers = sorted(int(x) - 1 for x in query.tolist())
    masses = []
    for a, b in combinations(carriers, 2):
        key = (a, b)
        c = pair_count.get(key, 0)
        if c < min_pair:
            continue
        masses.append(pair_next[key] / float(c))
    if not masses:
        for a, b in combinations(carriers, 2):
            key = (a, b)
            c = pair_count.get(key, 0)
            if c <= 0:
                continue
            masses.append(pair_next[key] / float(c))
    if not masses:
        mass = np.ones(FRONT_N, dtype=np.float64)
    else:
        mass = np.mean(np.stack(masses, axis=0), axis=0)
    mass = mass + 1e-6
    return mass / mass.sum()


def overdue_simplex(draws: np.ndarray) -> np.ndarray:
    """Chart U2: gap/mean_gap kao masa → simplex (kad par-signal padne)."""
    present = np.zeros((len(draws), FRONT_N), dtype=np.float64)
    for i, d in enumerate(draws):
        for x in d.tolist():
            present[i, int(x) - 1] = 1.0
    t_end = len(draws) - 1
    mass = np.zeros(FRONT_N, dtype=np.float64)
    for n in range(FRONT_N):
        idx = np.where(present[:, n] == 1.0)[0]
        mean_g = float(np.diff(idx).mean()) if len(idx) >= 2 else float(len(draws))
        last = int(idx[-1]) if len(idx) else -1
        cur = t_end - last if last >= 0 else len(draws)
        mass[n] = (cur / mean_g) if mean_g > 0 else 0.0
    mass = mass + 1e-6
    return mass / mass.sum()


def fisher_diagonal(p: np.ndarray) -> np.ndarray:
    return 1.0 / np.clip(p, 1e-18, None)


def observability(p_cond: np.ndarray, p_glob: np.ndarray) -> float:
    """ρ = L2 excess uslovne vs global — jači signal = veća ρ."""
    return float(np.linalg.norm(p_cond - p_glob))


def number_scores(
    p_chart: np.ndarray,
    p_glob: np.ndarray,
    g: np.ndarray,
    ban: set[int],
) -> dict[int, float]:
    out = {}
    for i in range(FRONT_N):
        n = i + 1
        if n in ban:
            out[n] = -1e18
        else:
            out[n] = float((p_chart[i] - p_glob[i]) * np.sqrt(g[i]))
    return out


def _combo_fit(
    combo: list[int],
    score: dict[int, float],
    target_sum: float,
    pos_means: list[float],
    target_odd: float,
    ban: set[int],
) -> float:
    nums = sorted(combo)
    if any(x in ban for x in nums):
        return -1e18
    s = sum(score[x] for x in nums)
    s -= 0.08 * abs(sum(nums) - target_sum)
    s -= 0.04 * sum(abs(nums[i] - pos_means[i]) for i in range(FRONT_SELECT))
    odd = sum(1 for x in nums if x % 2)
    s -= 0.3 * abs(odd - target_odd)
    return s


def predict_next(
    draws: np.ndarray,
    p_chart: np.ndarray,
    p_glob: np.ndarray,
    g: np.ndarray,
    ban: set[int],
) -> list[int]:
    score = number_scores(p_chart, p_glob, g, ban)
    ranked = sorted((n for n in score if n not in ban), key=lambda n: (-score[n], n))
    target_sum = float(draws.sum(axis=1).mean())
    pos_means = [float(draws[:, i].mean()) for i in range(FRONT_SELECT)]
    target_odd = float(np.mean([sum(1 for x in d if x % 2) for d in draws]))

    candidates = [sorted(ranked[:FRONT_SELECT])]
    for start in range(0, min(20, len(ranked) - FRONT_SELECT + 1)):
        candidates.append(sorted(ranked[start : start + FRONT_SELECT]))

    best, best_fit = None, -1e18
    for base in candidates:
        fit = _combo_fit(base, score, target_sum, pos_means, target_odd, ban)
        if fit > best_fit:
            best_fit, best = fit, list(base)
        for i in range(FRONT_SELECT):
            for repl in ranked[:30]:
                cand = sorted(set(base[:i] + base[i + 1 :] + [repl]))
                if len(cand) != FRONT_SELECT:
                    continue
                fit = _combo_fit(cand, score, target_sum, pos_means, target_odd, ban)
                if fit > best_fit:
                    best_fit, best = fit, cand
    return best if best is not None else sorted(ranked[:FRONT_SELECT])


def calibrate_tau(
    draws: np.ndarray,
    p_glob: np.ndarray,
    pair_count: dict,
    pair_next: dict,
    n_calib: int = RHO_CALIB,
) -> tuple[float, list[float]]:
    """Medijan ρ na poslednjih n_calib historical query = draws[-(n+1):-1]."""
    rhos = []
    start = max(1, len(draws) - n_calib - 1)
    for t in range(start, len(draws) - 1):
        p_c = conditional_from_query_pairs(draws[t], pair_count, pair_next)
        rhos.append(observability(p_c, p_glob))
    tau = float(np.median(rhos)) if rhos else 0.0
    return tau, rhos


def run_ig_02(csv_path: Path = CSV_PATH) -> None:
    draws = load_draws(csv_path)
    last = draws[-1]
    ban = set(int(x) for x in last.tolist())
    p_glob = global_p(draws)
    pair_count, pair_next = pair_transition_tables(draws)

    p_u1 = conditional_from_query_pairs(last, pair_count, pair_next)
    rho = observability(p_u1, p_glob)
    tau, rhos = calibrate_tau(draws, p_glob, pair_count, pair_next)

    if rho >= tau:
        chart = "U1_pair"
        p_chart = p_u1
    else:
        chart = "U2_overdue"
        p_chart = overdue_simplex(draws)

    g = fisher_diagonal(p_chart)

    print(f"CSV: {csv_path.name}")
    print(f"Kola: {len(draws)} | seed={SEED} | ig_02 multi-chart")
    print(f"last: {last.tolist()}")
    print()

    print("=== observabilnost / chart ===")
    print(
        {
            "rho": round(rho, 6),
            "tau_median": round(tau, 6),
            "chart": chart,
            "rho_calib_n": len(rhos),
            "rho_calib_min": round(min(rhos), 6) if rhos else None,
            "rho_calib_max": round(max(rhos), 6) if rhos else None,
        }
    )
    print()

    score = number_scores(p_chart, p_glob, g, ban)
    ranked = sorted(
        ((n, float(score[n])) for n in range(1, FRONT_N + 1) if n not in ban),
        key=lambda t: (-t[1], t[0]),
    )
    print(f"=== top12 skor ({chart}, ban last) ===")
    print([(n, round(sc, 5)) for n, sc in ranked[:12]])
    print()

    combo = predict_next(draws, p_chart, p_glob, g, ban)
    print("=== next (ig_02 multi-chart) ===")
    print("next:", combo)
    print("overlap last:", sorted(set(combo) & ban))


if __name__ == "__main__":
    run_ig_02()



"""
CSV: loto7_4650_k56.csv
Kola: 4650 | seed=39 | ig_02 multi-chart
last: [4, 5, 6, 11, 12, 18, 28]

=== observabilnost / chart ===
{'rho': 0.00974, 'tau_median': 0.009249, 'chart': 'U1_pair', 'rho_calib_n': 200, 'rho_calib_min': 0.006345, 'rho_calib_max': 0.013132}

=== top12 skor (U1_pair, ban last) ===
[(26, 0.01883), (30, 0.01372), (23, 0.01164), (35, 0.01127), (21, 0.01075), (38, 0.01044), (8, 0.00981), (32, 0.0084), (27, 0.00593), (1, 0.00578), (14, 0.00476), (7, 0.00443)]

=== next (ig_02 multi-chart) ===
next: [9, 10, 16, 19, 25, 29, 32]
overlap last: []
"""
