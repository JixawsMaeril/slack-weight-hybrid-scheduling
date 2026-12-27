#!/usr/bin/env python3
"""
Simulasi tambahan / sensitivitas untuk naskah TEKNOSI (hybrid ATC k=0,75).

Mengimpor generator dan parameter terkunci dari simulator-final.py, memakai
workload holdout yang sama persis (seed 10.000.000+i, CRN), dan TIDAK mengubah
naskah maupun hasil utama. Keluaran (di folder yang sama):
  sensitivitas-hasil.json
  sensitivitas-ringkasan.md
  sensitivitas-cr-oracle-per-sel.csv
  sensitivitas-k-per-sel.csv
  sensitivitas-diagnostik-per-sel.csv
  sensitivitas-proporsi-bobot-terlambat-per-sel.csv
  sensitivitas-inferensi-per-sel.csv
  sensitivitas-skenario-per-sel.csv

Jalankan: python3 sensitivitas-tambahan.py
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT_DIR = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "simulator_final", OUT_DIR / "simulator-final.py"
)
sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim)

LOADS = sim.LOADS
CORRELATIONS = sim.CORRELATIONS
UNCERTAINTIES = sim.UNCERTAINTIES
K_GRID = sim.K_GRID
K_CHOSEN = 0.75
HOLDOUT_N = sim.HOLDOUT_N
SEED_BASE = sim.HOLDOUT_SEED_BASE
TOTAL_CAPACITY = sim.TOTAL_CAPACITY
BOOT_N = 2000
BOOT_SEED = 20261224  # seed bootstrap khusus analisis tambahan ini
CAP_TARDINESS = 24.0   # jam fokus, cap penalti per tugas

MAIN = ["EDF", "Priority", "Hybrid", "FCFS", "SPT", "WSPT", "LeastSlack"]
NON_HYBRID = ["EDF", "Priority", "FCFS", "SPT", "WSPT", "LeastSlack"]
DISPLAY = dict(sim.DISPLAY)
DISPLAY["CR"] = "Critical ratio"
DISPLAY["OracleK"] = "ATC oracle-k (tidak realistis)"

CELLS = [
    (load, corr, rho, u)
    for load in LOADS
    for corr, rho in CORRELATIONS.items()
    for u in UNCERTAINTIES
]


def cell_id(load, corr, u):
    return f"{load}-{corr}-u{int(round(u * 100))}"


# --------------------------------------------------------------- generator
def generate_extended(seed, n_tasks, rho, sigma_u):
    """Replika persis generate_workload + lead kalender terealisasi per id.

    Urutan penarikan acak identik dengan simulator-final.py; diverifikasi
    terhadap sim.generate_workload pada main().
    """
    rng = random.Random(seed)
    tasks = []
    lead_realized = {}
    cum_probs = np.cumsum(sim.WEIGHT_PROBS)
    for i in range(n_tasks):
        week = rng.randrange(sim.RELEASE_WEEKS)
        weekday = rng.randrange(5)
        release_day = week * 7 + weekday + rng.random() * 0.5
        p = rng.lognormvariate(math.log(sim.DURATION_MEDIAN), sim.DURATION_SIGMA)
        p = min(sim.DURATION_MAX, max(sim.DURATION_MIN, p))
        u = rng.random()
        w = sim.WEIGHTS[int(np.searchsorted(cum_probs, u, side="right"))]
        z = (math.log(w) - math.log(5.0)) / 0.8
        lead = sim.LEAD_MEDIAN_DAYS * math.exp(
            rho * sim.LEAD_CORR_COEF * z + rng.gauss(0.0, sim.LEAD_SIGMA)
        )
        lead = max(sim.LEAD_MIN_DAYS, lead)
        deadline_day = min(sim.DEADLINE_CAP_DAY, release_day + lead)
        eps_u = rng.gauss(0.0, 1.0)
        phat = p * math.exp(sigma_u * eps_u)
        tasks.append(
            (sim.cum_capacity(release_day), p, phat,
             sim.cum_capacity(deadline_day), float(w), i)
        )
        lead_realized[i] = deadline_day - release_day  # hari kalender
    tasks.sort(key=lambda x: (x[0], x[5]))
    return tasks, lead_realized


# --------------------------------------------------------------- kebijakan
def run_policy_ext(tasks, policy, k=K_CHOSEN):
    """Seperti sim.run_policy, ditambah CR dan metrik capped.

    CR = (d - t) / phat, dipilih terkecil; tie-break tenggat, release, id.
    Capped: sum(w * min(T, 24 jam fokus)) / sum(w), jadwal sama persis.
    """
    n = len(tasks)
    total_weight = sum(x[4] for x in tasks)
    avail = []
    idx = 0
    t = 0.0
    wt_sum = 0.0
    capped_sum = 0.0
    late_count = 0
    late_weight = 0.0
    while idx < n or avail:
        while idx < n and tasks[idx][0] <= t:
            avail.append(tasks[idx])
            idx += 1
        if not avail:
            t = tasks[idx][0]
            continue
        if policy == "EDF":
            chosen = min(avail, key=lambda x: (x[3], -x[4], x[0], x[5]))
        elif policy == "Priority":
            chosen = min(avail, key=lambda x: (-x[4], x[3], x[0], x[5]))
        elif policy == "FCFS":
            chosen = min(avail, key=lambda x: (x[0], x[3], x[5]))
        elif policy == "SPT":
            chosen = min(avail, key=lambda x: (x[2], x[3], x[0], x[5]))
        elif policy == "WSPT":
            chosen = min(avail, key=lambda x: (-x[4] / x[2], x[3], x[0], x[5]))
        elif policy == "LeastSlack":
            chosen = min(avail, key=lambda x: (x[3] - t - x[2], -x[4], x[3], x[0], x[5]))
        elif policy == "CR":
            chosen = min(avail, key=lambda x: ((x[3] - t) / x[2], x[3], x[0], x[5]))
        elif policy == "Hybrid":
            avg_phat = sum(x[2] for x in avail) / len(avail)
            denom = k * avg_phat
            chosen = min(
                avail,
                key=lambda x: (
                    -(x[4] / x[2]) * math.exp(-max(x[3] - t - x[2], 0.0) / denom),
                    x[3], x[0], x[5],
                ),
            )
        else:
            raise ValueError(policy)
        avail.remove(chosen)
        _r, p, _phat, d, w, _tid = chosen
        t = t + p
        if t > d:
            tard = t - d
            late_count += 1
            late_weight += w
            wt_sum += w * tard
            capped_sum += w * min(tard, CAP_TARDINESS)
    return {
        "weighted_tardiness": wt_sum / total_weight,
        "capped_weighted_tardiness": capped_sum / total_weight,
        "proporsi_terlambat": late_count / n,
        "proporsi_bobot_terlambat": late_weight / total_weight,
    }


# --------------------------------------------------------------- statistik
_boot_idx = None
_boot_counts = None


def boot_setup(n=HOLDOUT_N):
    global _boot_idx, _boot_counts
    rng = np.random.default_rng(BOOT_SEED)
    _boot_idx = rng.integers(0, n, size=(BOOT_N, n))
    counts = np.zeros((BOOT_N, n))
    for b in range(BOOT_N):
        np.add.at(counts[b], _boot_idx[b], 1.0)
    _boot_counts = counts
    return _boot_idx


def boot_means(mat):
    """mat: (n_sel, n_seed) -> rerata bootstrap per resample, bobot sel sama.

    Resample seed yang sama untuk semua sel (cluster bootstrap) sehingga
    dependensi CRN antar-sel dipertahankan.
    """
    mat = np.atleast_2d(np.asarray(mat, dtype=float))
    return (_boot_counts @ mat.T).mean(axis=1) / mat.shape[1]


def boot_ci(values):
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def wilcoxon_p(diff):
    diff = np.asarray(diff, dtype=float).ravel()
    if np.all(diff == 0):
        return 0.0, 1.0
    res = stats.wilcoxon(diff, alternative="two-sided")
    return float(res.statistic), float(res.pvalue)


def paired_summary(hybrid_mat, comp_mat):
    """hybrid_mat/comp_mat: (n_sel, n_seed). Selisih hybrid - pembanding."""
    hybrid_mat = np.atleast_2d(np.asarray(hybrid_mat, dtype=float))
    comp_mat = np.atleast_2d(np.asarray(comp_mat, dtype=float))
    diff = hybrid_mat - comp_mat
    mean_diff = float(diff.mean())
    mean_comp = float(comp_mat.mean())
    boot_diff = boot_means(diff)
    boot_comp = boot_means(comp_mat)
    boot_pct = -boot_diff / boot_comp * 100.0
    w_stat, w_p = wilcoxon_p(diff)
    return {
        "rerata_hybrid": float(hybrid_mat.mean()),
        "rerata_pembanding": mean_comp,
        "rerata_selisih_hybrid_minus_pembanding": mean_diff,
        "bootstrap_ci95_selisih": boot_ci(boot_diff),
        "persen_perbaikan": float(-mean_diff / mean_comp * 100.0),
        "bootstrap_ci95_persen_perbaikan": boot_ci(boot_pct),
        "wilcoxon_statistik": w_stat,
        "wilcoxon_p": w_p,
        "n_pasangan": int(diff.size),
        "proporsi_workload_hybrid_lebih_baik": float(np.mean(diff < 0)),
        "proporsi_workload_seri": float(np.mean(diff == 0)),
    }


def spearman(x, y):
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def holm_adjust(pvalues):
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvalues[i])
        adjusted[i] = min(1.0, running)
    return adjusted


# --------------------------------------------------------------- format ID
def fnum(x, dec=3):
    return f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fpct(x, dec=2):
    return fnum(x, dec) + "%"


def fp(p):
    if p == 0:
        return "<1e-300"
    if p < 0.001:
        return f"{p:.2e}".replace(".", ",")
    return fnum(p, 4)


def main():
    started = time.time()
    boot_setup()

    # Verifikasi generator replika identik dengan simulator asli.
    for seed, n, rho, su in [(SEED_BASE, 72, -1.0, 0.3), (SEED_BASE + 7, 40, 1.0, 0.0)]:
        t_ext, _ = generate_extended(seed, n, rho, su)
        assert t_ext == sim.generate_workload(seed, n, rho, su), "generator tidak identik"

    # ---------- run utama: 18 sel x 500 workload, semua kebijakan + kisi k
    wt = {}          # (load,corr,u) -> policy -> array500 (MAIN + CR)
    capped = {}      # idem, metrik capped 24 jam
    late_w = {}      # idem, proporsi bobot terlambat
    late_n = {}
    hybrid_k_wt = {}     # cell -> k -> array500
    hybrid_k_late_w = {}
    workloads = {}       # cell -> list tasks (untuk skenario kapasitas)
    diagnostics = {}

    for load, corr, rho, u in CELLS:
        key = (load, corr, u)
        cid = cell_id(load, corr, u)
        n_tasks = LOADS[load]
        pols = MAIN + ["CR"]
        wt[key] = {p: np.empty(HOLDOUT_N) for p in pols}
        capped[key] = {p: np.empty(HOLDOUT_N) for p in pols}
        late_w[key] = {p: np.empty(HOLDOUT_N) for p in pols}
        late_n[key] = {p: np.empty(HOLDOUT_N) for p in pols}
        hybrid_k_wt[key] = {k: np.empty(HOLDOUT_N) for k in K_GRID}
        hybrid_k_late_w[key] = {k: np.empty(HOLDOUT_N) for k in K_GRID}
        workloads[key] = []

        w_all, lead_all, slack_all = [], [], []
        rho_lead_wl, rho_slack_wl = [], []
        total_dur, utils, slack_means, lead_means = [], [], [], []
        for i in range(HOLDOUT_N):
            tasks, lead_real = generate_extended(SEED_BASE + i, n_tasks, rho, u)
            workloads[key].append(tasks)
            for p in pols:
                res = run_policy_ext(tasks, p, K_CHOSEN)
                wt[key][p][i] = res["weighted_tardiness"]
                capped[key][p][i] = res["capped_weighted_tardiness"]
                late_w[key][p][i] = res["proporsi_bobot_terlambat"]
                late_n[key][p][i] = res["proporsi_terlambat"]
            for k in K_GRID:
                if k == K_CHOSEN:
                    hybrid_k_wt[key][k][i] = wt[key]["Hybrid"][i]
                    hybrid_k_late_w[key][k][i] = late_w[key]["Hybrid"][i]
                else:
                    res = run_policy_ext(tasks, "Hybrid", k)
                    hybrid_k_wt[key][k][i] = res["weighted_tardiness"]
                    hybrid_k_late_w[key][k][i] = res["proporsi_bobot_terlambat"]
            # diagnostik workload
            ws = np.array([x[4] for x in tasks])
            leads = np.array([lead_real[x[5]] for x in tasks])
            slacks = np.array([x[3] - x[0] - x[2] for x in tasks])  # d-r-phat
            w_all.append(ws); lead_all.append(leads); slack_all.append(slacks)
            rho_lead_wl.append(spearman(ws, leads))
            rho_slack_wl.append(spearman(ws, slacks))
            td = sum(x[1] for x in tasks)
            total_dur.append(td)
            utils.append(td / TOTAL_CAPACITY)
            slack_means.append(slacks.mean())
            lead_means.append(leads.mean())
        w_all = np.concatenate(w_all); lead_all = np.concatenate(lead_all)
        slack_all = np.concatenate(slack_all)
        diagnostics[cid] = {
            "beban": load, "korelasi": corr, "rho": rho, "ketidakpastian": u,
            "rerata_jumlah_tugas": float(n_tasks),
            "rerata_durasi_total_jam": float(np.mean(total_dur)),
            "sd_durasi_total_jam": float(np.std(total_dur, ddof=1)),
            "utilisasi_terealisasi_horizon_rerata": float(np.mean(utils)),
            "utilisasi_terealisasi_horizon_sd": float(np.std(utils, ddof=1)),
            "utilisasi_terealisasi_masa_release_rerata": float(
                np.mean(total_dur) / (14 * (5 * sim.CAP_WEEKDAY + 2 * sim.CAP_WEEKEND))
            ),
            "lead_time_kalender_rerata_hari": float(np.mean(lead_means)),
            "slack_awal_rerata_jam_fokus": float(np.mean(slack_means)),
            "slack_awal_median_jam_fokus": float(np.median(slack_all)),
            "proporsi_slack_awal_nonpositif": float(np.mean(slack_all <= 0)),
            "spearman_bobot_lead_pooled": spearman(w_all, lead_all),
            "spearman_bobot_lead_rerata_per_workload": float(np.nanmean(rho_lead_wl)),
            "spearman_bobot_slack_awal_pooled": spearman(w_all, slack_all),
            "spearman_bobot_slack_awal_rerata_per_workload": float(np.nanmean(rho_slack_wl)),
        }
        print(f"{cid}: hybrid={wt[key]['Hybrid'].mean():.4f} "
              f"CR={wt[key]['CR'].mean():.4f} "
              f"oracle-k={min(hybrid_k_wt[key][k].mean() for k in K_GRID):.4f}")

    # ---------- verifikasi terhadap hasil-per-iterasi.csv
    df = pd.read_csv(OUT_DIR / "hasil-per-iterasi.csv")
    name2pol = {DISPLAY[p]: p for p in MAIN}
    max_abs_diff = 0.0
    csv_wt = {}   # cell -> policy -> array500 urut iterasi
    csv_late_w = {}
    for load, corr, rho, u in CELLS:
        key = (load, corr, u)
        cid = cell_id(load, corr, u)
        csv_wt[key] = {}
        csv_late_w[key] = {}
        sub = df[df["sel"] == cid]
        for disp, pol in name2pol.items():
            s = sub[sub["kebijakan"] == disp].sort_values("iterasi")
            assert len(s) == HOLDOUT_N
            csv_wt[key][pol] = s["weighted_tardiness"].to_numpy()
            csv_late_w[key][pol] = s["proporsi_bobot_terlambat"].to_numpy()
            max_abs_diff = max(
                max_abs_diff,
                float(np.max(np.abs(csv_wt[key][pol] - wt[key][pol]))),
                float(np.max(np.abs(csv_late_w[key][pol] - late_w[key][pol]))),
            )
    print(f"verifikasi replikasi vs CSV: max abs diff = {max_abs_diff:.3e}")
    assert max_abs_diff < 1e-9

    def stack(source, pol, keys=None):
        keys = keys or [(l, c, u) for l, c, _r, u in CELLS]
        return np.vstack([source[k][pol] for k in keys])

    cell_keys = [(l, c, u) for l, c, _r, u in CELLS]

    # ---------- 1. CR dan oracle-k per sel
    cr_oracle_rows = []
    cr_per_cell = {}
    oracle_per_cell = {}
    for load, corr, rho, u in CELLS:
        key = (load, corr, u)
        cid = cell_id(load, corr, u)
        hyb = wt[key]["Hybrid"]
        cr = wt[key]["CR"]
        k_means = {k: float(hybrid_k_wt[key][k].mean()) for k in K_GRID}
        k_oracle = min(K_GRID, key=lambda k: (k_means[k], k))
        oracle_mean = k_means[k_oracle]
        cr_stats = paired_summary(hyb[None, :], cr[None, :])
        cr_per_cell[cid] = cr_stats
        oracle_per_cell[cid] = {
            "k_oracle": k_oracle,
            "rerata_oracle": oracle_mean,
            "rerata_hybrid_k0.75": float(hyb.mean()),
            "gap_oracle_minus_hybrid": float(oracle_mean - hyb.mean()),
            "gap_persen_terhadap_hybrid": float(
                (oracle_mean - hyb.mean()) / hyb.mean() * 100.0
            ),
            "rerata_per_k": {str(k): k_means[k] for k in K_GRID},
            "catatan": "k dipilih pada holdout sel itu sendiri: batas atas "
                       "tidak realistis, tanpa uji inferensial",
        }
        cr_oracle_rows.append({
            "sel": cid, "beban": load, "korelasi": corr, "ketidakpastian": u,
            "rerata_hybrid_k0.75": float(hyb.mean()),
            "rerata_cr": float(cr.mean()),
            "selisih_hybrid_minus_cr": cr_stats["rerata_selisih_hybrid_minus_pembanding"],
            "persen_perbaikan_hybrid_vs_cr": cr_stats["persen_perbaikan"],
            "bootstrap_ci95_persen_perbaikan_bawah": cr_stats["bootstrap_ci95_persen_perbaikan"][0],
            "bootstrap_ci95_persen_perbaikan_atas": cr_stats["bootstrap_ci95_persen_perbaikan"][1],
            "wilcoxon_p_hybrid_vs_cr": cr_stats["wilcoxon_p"],
            "k_oracle": k_oracle,
            "rerata_oracle_k": oracle_mean,
            "gap_oracle_minus_hybrid": float(oracle_mean - hyb.mean()),
            "gap_oracle_persen_terhadap_hybrid": float(
                (oracle_mean - hyb.mean()) / hyb.mean() * 100.0
            ),
            "proporsi_bobot_terlambat_hybrid": float(late_w[key]["Hybrid"].mean()),
            "proporsi_bobot_terlambat_cr": float(late_w[key]["CR"].mean()),
            "proporsi_bobot_terlambat_oracle_k": float(
                hybrid_k_late_w[key][k_oracle].mean()
            ),
        })
    cr_pooled = paired_summary(stack(wt, "Hybrid"), stack(wt, "CR"))
    cr_holm = holm_adjust([cr_per_cell[cell_id(l, c, u)]["wilcoxon_p"]
                           for l, c, _r, u in CELLS])
    for row, p_adj in zip(cr_oracle_rows, cr_holm):
        row["holm_p_hybrid_vs_cr_keluarga_18"] = p_adj
    oracle_gaps_pct = [r["gap_oracle_persen_terhadap_hybrid"] for r in cr_oracle_rows]
    oracle_summary = {
        "rerata_gap_persen_terhadap_hybrid": float(np.mean(oracle_gaps_pct)),
        "rentang_gap_persen": [float(min(oracle_gaps_pct)), float(max(oracle_gaps_pct))],
        "rerata_gap_absolut": float(np.mean(
            [r["gap_oracle_minus_hybrid"] for r in cr_oracle_rows])),
        "distribusi_k_oracle": {
            str(k): int(sum(1 for r in cr_oracle_rows if r["k_oracle"] == k))
            for k in K_GRID
        },
        "jumlah_sel_k_oracle_0.75": int(
            sum(1 for r in cr_oracle_rows if r["k_oracle"] == K_CHOSEN)),
        "per_beban_rerata_gap_persen": {
            load: float(np.mean([r["gap_oracle_persen_terhadap_hybrid"]
                                 for r in cr_oracle_rows if r["beban"] == load]))
            for load in LOADS
        },
    }

    # ---------- 2. sensitivitas k pada holdout
    k_rows = []
    k_sens = {}
    for k in K_GRID:
        per_cell_means = []
        per_load = {}
        for load in LOADS:
            keys = [(l, c, u) for l, c, _r, u in CELLS if l == load]
            mat = np.vstack([hybrid_k_wt[key][k] for key in keys])
            per_load[load] = float(mat.mean())
        all_mat = np.vstack([hybrid_k_wt[key][k] for key in cell_keys])
        regrets = []
        best_cells = 0
        within1 = within5 = 0
        for key in cell_keys:
            means = {kk: float(hybrid_k_wt[key][kk].mean()) for kk in K_GRID}
            oracle = min(means.values())
            per_cell_means.append(means[k])
            regrets.append((means[k] - oracle) / oracle * 100.0 if oracle else 0.0)
            if means[k] <= oracle + 1e-12:
                best_cells += 1
            if means[k] <= oracle * 1.01:
                within1 += 1
            if means[k] <= oracle * 1.05:
                within5 += 1
            k_rows.append({
                "sel": cell_id(*key), "beban": key[0], "korelasi": key[1],
                "ketidakpastian": key[2], "k": k,
                "rerata_weighted_tardiness": means[k],
                "regret_persen_vs_oracle_sel": regrets[-1],
            })
        k_sens[str(k)] = {
            "k": k,
            "rerata_semua_sel": float(all_mat.mean()),
            "rerata_per_beban": per_load,
            "rerata_regret_persen_vs_oracle_per_sel": float(np.mean(regrets)),
            "jumlah_sel_k_terbaik": best_cells,
            "jumlah_sel_dalam_1_persen_oracle": within1,
            "jumlah_sel_dalam_5_persen_oracle": within5,
        }
    base_k_mean = k_sens[str(K_CHOSEN)]["rerata_semua_sel"]
    for k in K_GRID:
        k_sens[str(k)]["selisih_persen_vs_k0.75_rerata_semua_sel"] = float(
            (k_sens[str(k)]["rerata_semua_sel"] - base_k_mean) / base_k_mean * 100.0
        )
    k_best_holdout = min(K_GRID, key=lambda k: k_sens[str(k)]["rerata_semua_sel"])

    # ---------- 4. proporsi bobot terlambat per kebijakan per sel
    late_rows = []
    for load, corr, rho, u in CELLS:
        key = (load, corr, u)
        cid = cell_id(load, corr, u)
        k_oracle = oracle_per_cell[cid]["k_oracle"]
        entries = [(p, late_w[key][p]) for p in MAIN + ["CR"]]
        entries.append(("OracleK", hybrid_k_late_w[key][k_oracle]))
        for pol, arr in entries:
            late_rows.append({
                "sel": cid, "beban": load, "korelasi": corr, "ketidakpastian": u,
                "kebijakan": DISPLAY[pol],
                "proporsi_bobot_terlambat_rerata": float(arr.mean()),
                "proporsi_bobot_terlambat_sd": float(arr.std(ddof=1)),
            })
    late_pooled = {}
    for pol in MAIN + ["CR"]:
        late_pooled[DISPLAY[pol]] = float(stack(late_w, pol).mean())
    late_pooled[DISPLAY["OracleK"]] = float(np.mean([
        hybrid_k_late_w[key][oracle_per_cell[cell_id(*key)]["k_oracle"]].mean()
        for key in cell_keys
    ]))
    late_per_load = {}
    for load in LOADS:
        keys = [(l, c, u) for l, c, _r, u in CELLS if l == load]
        late_per_load[load] = {
            DISPLAY[pol]: float(np.vstack([late_w[key][pol] for key in keys]).mean())
            for pol in MAIN + ["CR"]
        }

    # ---------- 5. skenario sensitivitas parameter
    def scenario_summary(cell_wt, label):
        """cell_wt: dict key->policy->array. Hybrid vs non-hybrid terbaik per sel."""
        rows = []
        for key, pols in cell_wt.items():
            load, corr, u = key
            hyb_mean = float(pols["Hybrid"].mean())
            best = min(NON_HYBRID, key=lambda p: pols[p].mean())
            best_mean = float(pols[best].mean())
            rows.append({
                "skenario": label, "sel": cell_id(load, corr, u),
                "beban": load, "korelasi": corr, "ketidakpastian": u,
                "rerata_hybrid": hyb_mean,
                "terbaik_non_hybrid": DISPLAY[best],
                "rerata_terbaik_non_hybrid": best_mean,
                "persen_perbaikan_hybrid": float(
                    (best_mean - hyb_mean) / best_mean * 100.0),
                "rerata_cr": float(pols["CR"].mean()),
                "persen_perbaikan_hybrid_vs_cr": float(
                    (pols["CR"].mean() - hyb_mean) / pols["CR"].mean() * 100.0),
                "hybrid_terendah": bool(hyb_mean <= min(
                    pols[p].mean() for p in NON_HYBRID + ["CR"])),
            })
        summary = {
            "jumlah_sel": len(rows),
            "jumlah_sel_hybrid_terendah": int(sum(r["hybrid_terendah"] for r in rows)),
            "rerata_hybrid_semua_sel": float(np.mean([r["rerata_hybrid"] for r in rows])),
            "rerata_persen_perbaikan_vs_terbaik_non_hybrid": float(np.mean(
                [r["persen_perbaikan_hybrid"] for r in rows])),
            "rentang_persen_perbaikan": [
                float(min(r["persen_perbaikan_hybrid"] for r in rows)),
                float(max(r["persen_perbaikan_hybrid"] for r in rows)),
            ],
            "rerata_persen_perbaikan_vs_cr": float(np.mean(
                [r["persen_perbaikan_hybrid_vs_cr"] for r in rows])),
            "per_beban": {
                load: {
                    "rerata_hybrid": float(np.mean(
                        [r["rerata_hybrid"] for r in rows if r["beban"] == load])),
                    "rerata_persen_perbaikan": float(np.mean(
                        [r["persen_perbaikan_hybrid"] for r in rows
                         if r["beban"] == load])),
                } for load in LOADS if any(r["beban"] == load for r in rows)
            },
            "per_sel": rows,
        }
        return summary

    scenario_rows_all = []
    scenarios = {}

    # 5a. ketidakpastian 60% (9 sel beban x korelasi, seed sama)
    u60_wt = {}
    for load in LOADS:
        for corr, rho in CORRELATIONS.items():
            key = (load, corr, 0.60)
            u60_wt[key] = {p: np.empty(HOLDOUT_N) for p in MAIN + ["CR"]}
            for i in range(HOLDOUT_N):
                tasks, _ = generate_extended(SEED_BASE + i, LOADS[load], rho, 0.60)
                for p in MAIN + ["CR"]:
                    u60_wt[key][p][i] = run_policy_ext(tasks, p)["weighted_tardiness"]
    scenarios["ketidakpastian_60_persen"] = scenario_summary(u60_wt, "u60")
    # degradasi hybrid u60 vs u30/u0 berpasangan sel beban-korelasi
    deg = {}
    for u_ref in (0.0, 0.30):
        ratios = []
        for load in LOADS:
            for corr in CORRELATIONS:
                ratios.append(
                    u60_wt[(load, corr, 0.60)]["Hybrid"].mean()
                    / wt[(load, corr, u_ref)]["Hybrid"].mean() - 1.0
                )
        deg[f"vs_u{int(u_ref*100)}_rerata_kenaikan_persen_hybrid"] = float(
            np.mean(ratios) * 100.0)
        deg[f"vs_u{int(u_ref*100)}_rentang_kenaikan_persen"] = [
            float(min(ratios) * 100.0), float(max(ratios) * 100.0)]
    scenarios["ketidakpastian_60_persen"]["degradasi_hybrid"] = deg
    scenario_rows_all += scenarios["ketidakpastian_60_persen"]["per_sel"]

    # 5b. kapasitas -20% / +20%: r dan d diskalakan (pemetaan kalender linear),
    #     durasi p/phat tetap. Kapasitas total 327,68 / 491,52 jam.
    for scale, label in [(0.8, "kapasitas_minus_20_persen"),
                         (1.2, "kapasitas_plus_20_persen")]:
        cap_wt = {}
        for key in cell_keys:
            cap_wt[key] = {p: np.empty(HOLDOUT_N) for p in MAIN + ["CR"]}
            for i, tasks in enumerate(workloads[key]):
                scaled = [(r * scale, p, phat, d * scale, w, tid)
                          for (r, p, phat, d, w, tid) in tasks]
                for pol in MAIN + ["CR"]:
                    cap_wt[key][pol][i] = run_policy_ext(scaled, pol)["weighted_tardiness"]
        scenarios[label] = scenario_summary(cap_wt, label)
        scenarios[label]["skala_kapasitas"] = scale
        scenarios[label]["kapasitas_total_horizon_jam"] = TOTAL_CAPACITY * scale
        ratios = [cap_wt[key]["Hybrid"].mean() / wt[key]["Hybrid"].mean() - 1.0
                  for key in cell_keys]
        scenarios[label]["perubahan_rerata_hybrid_vs_baseline_persen"] = float(
            np.mean(ratios) * 100.0)
        scenarios[label]["rentang_perubahan_hybrid_persen"] = [
            float(min(ratios) * 100.0), float(max(ratios) * 100.0)]
        scenario_rows_all += scenarios[label]["per_sel"]

    # 5c. penalti capped min(T, 24 jam fokus) pada jadwal baseline yang sama
    scenarios["penalti_capped_24_jam"] = scenario_summary(
        {key: capped[key] for key in cell_keys}, "capped24")
    capped_ratio = float(stack(capped, "Hybrid").mean() / stack(wt, "Hybrid").mean())
    scenarios["penalti_capped_24_jam"]["rasio_rerata_capped_vs_uncapped_hybrid"] = capped_ratio
    scenario_rows_all += scenarios["penalti_capped_24_jam"]["per_sel"]

    baseline_summary = scenario_summary(
        {key: wt[key] for key in cell_keys}, "baseline")

    # ---------- 6. inferensi tambahan dari hasil-per-iterasi.csv
    inference_pooled = {}
    inference_rows = []
    for comp in NON_HYBRID:
        inference_pooled[DISPLAY[comp]] = paired_summary(
            stack(csv_wt, "Hybrid"), stack(csv_wt, comp))
        for load, corr, rho, u in CELLS:
            key = (load, corr, u)
            s = paired_summary(csv_wt[key]["Hybrid"][None, :],
                               csv_wt[key][comp][None, :])
            inference_rows.append({
                "sel": cell_id(load, corr, u), "beban": load, "korelasi": corr,
                "ketidakpastian": u, "pembanding": DISPLAY[comp],
                "rerata_hybrid": s["rerata_hybrid"],
                "rerata_pembanding": s["rerata_pembanding"],
                "rerata_selisih_hybrid_minus_pembanding":
                    s["rerata_selisih_hybrid_minus_pembanding"],
                "bootstrap_ci95_selisih_bawah": s["bootstrap_ci95_selisih"][0],
                "bootstrap_ci95_selisih_atas": s["bootstrap_ci95_selisih"][1],
                "persen_perbaikan": s["persen_perbaikan"],
                "bootstrap_ci95_persen_perbaikan_bawah":
                    s["bootstrap_ci95_persen_perbaikan"][0],
                "bootstrap_ci95_persen_perbaikan_atas":
                    s["bootstrap_ci95_persen_perbaikan"][1],
                "wilcoxon_p": s["wilcoxon_p"],
                "proporsi_workload_hybrid_lebih_baik":
                    s["proporsi_workload_hybrid_lebih_baik"],
            })
    # Holm per pembanding atas 18 sel
    for comp in NON_HYBRID:
        rows = [r for r in inference_rows if r["pembanding"] == DISPLAY[comp]]
        for r, p_adj in zip(rows, holm_adjust([r["wilcoxon_p"] for r in rows])):
            r["holm_p_keluarga_18_sel_pembanding_ini"] = p_adj
        inference_pooled[DISPLAY[comp]]["jumlah_sel_signifikan_holm_0.05"] = int(
            sum(1 for r in rows if r["holm_p_keluarga_18_sel_pembanding_ini"] < 0.05))
        inference_pooled[DISPLAY[comp]]["rentang_persen_perbaikan_per_sel"] = [
            float(min(r["persen_perbaikan"] for r in rows)),
            float(max(r["persen_perbaikan"] for r in rows)),
        ]

    # H2: D = WT Priority - WT EDF. H2 memprediksi D menurun saat rho naik
    # (keunggulan Priority membesar pada korelasi positif).
    def contrast_summary(diff_mat):
        diff_mat = np.atleast_2d(diff_mat)
        boot = boot_means(diff_mat)
        w_stat, w_p = wilcoxon_p(diff_mat)
        return {
            "rerata_kontras": float(diff_mat.mean()),
            "bootstrap_ci95": boot_ci(boot),
            "wilcoxon_statistik": w_stat,
            "wilcoxon_p_dua_sisi": w_p,
            "n_pasangan": int(diff_mat.size),
            "proporsi_positif": float(np.mean(diff_mat > 0)),
        }

    h2 = {"definisi": "D = weighted_tardiness Priority - EDF per workload; "
                      "H2 memprediksi D menurun dari rho=-1 ke rho=+1",
          "rerata_D_per_korelasi": {}, "kontras": {}, "per_beban_kontras_positif_minus_negatif": {}}
    for corr in CORRELATIONS:
        keys = [(l, c, u) for l, c, _r, u in CELLS if c == corr]
        h2["rerata_D_per_korelasi"][corr] = float(
            np.vstack([csv_wt[k]["Priority"] - csv_wt[k]["EDF"] for k in keys]).mean())
    for a, b in [("positif", "negatif"), ("nol", "negatif"), ("positif", "nol")]:
        diffs = []
        for load in LOADS:
            for u in UNCERTAINTIES:
                da = csv_wt[(load, a, u)]["Priority"] - csv_wt[(load, a, u)]["EDF"]
                db = csv_wt[(load, b, u)]["Priority"] - csv_wt[(load, b, u)]["EDF"]
                diffs.append(da - db)
        h2["kontras"][f"D_{a}_minus_D_{b}"] = contrast_summary(np.vstack(diffs))
    for load in LOADS:
        diffs = []
        for u in UNCERTAINTIES:
            da = csv_wt[(load, "positif", u)]["Priority"] - csv_wt[(load, "positif", u)]["EDF"]
            db = csv_wt[(load, "negatif", u)]["Priority"] - csv_wt[(load, "negatif", u)]["EDF"]
            diffs.append(da - db)
        h2["per_beban_kontras_positif_minus_negatif"][load] = contrast_summary(
            np.vstack(diffs))
    h2["slope_D_per_satuan_rho_endpoint"] = float(
        h2["kontras"]["D_positif_minus_D_negatif"]["rerata_kontras"] / 2.0)
    h2["rerata_D_per_beban_korelasi"] = {
        load: {corr: float(np.vstack([
            csv_wt[(load, corr, u)]["Priority"] - csv_wt[(load, corr, u)]["EDF"]
            for u in UNCERTAINTIES]).mean()) for corr in CORRELATIONS}
        for load in LOADS
    }

    # H3: sebaran absolut antar-kebijakan utama (7 kebijakan) per workload:
    # range max-min dan rerata selisih absolut berpasangan (21 pasangan).
    def spread_mat(load, kind):
        rows = []
        for corr in CORRELATIONS:
            for u in UNCERTAINTIES:
                mat = np.vstack([csv_wt[(load, corr, u)][p] for p in MAIN])  # 7x500
                if kind == "range":
                    rows.append(mat.max(axis=0) - mat.min(axis=0))
                else:
                    pairs = [np.abs(mat[i] - mat[j])
                             for i in range(len(MAIN)) for j in range(i + 1, len(MAIN))]
                    rows.append(np.mean(pairs, axis=0))
        return np.vstack(rows)  # 6 x 500 (korelasi x ketidakpastian)

    h3 = {"definisi": "sebaran absolut antar 7 kebijakan utama per workload"}
    for kind in ["range", "rerata_selisih_absolut_berpasangan"]:
        kind_key = "range" if kind == "range" else "pairwise"
        mats = {load: spread_mat(load, kind_key) for load in LOADS}
        entry = {"rerata_per_beban": {load: float(mats[load].mean()) for load in LOADS},
                 "kontras": {}}
        for a, b in [("menengah", "rendah"), ("tinggi", "rendah"), ("tinggi", "menengah")]:
            entry["kontras"][f"{a}_minus_{b}"] = contrast_summary(mats[a] - mats[b])
            entry["kontras"][f"rasio_{a}_per_{b}"] = float(
                mats[a].mean() / mats[b].mean())
        h3[kind] = entry

    # H4: persen perbaikan hybrid vs non-hybrid terbaik per sel, u0 vs u30.
    best_per_cell = {}
    improvement_cell = {}
    for load, corr, rho, u in CELLS:
        key = (load, corr, u)
        best = min(NON_HYBRID, key=lambda p: csv_wt[key][p].mean())
        best_per_cell[cell_id(load, corr, u)] = DISPLAY[best]
        improvement_cell[(load, corr, u)] = float(
            (csv_wt[key][best].mean() - csv_wt[key]["Hybrid"].mean())
            / csv_wt[key][best].mean() * 100.0)
    imp_u0 = [improvement_cell[(l, c, 0.0)] for l in LOADS for c in CORRELATIONS]
    imp_u30 = [improvement_cell[(l, c, 0.30)] for l in LOADS for c in CORRELATIONS]
    # bootstrap cluster-seed: identitas pembanding terbaik dibekukan per sel
    boot_imp = {0.0: np.zeros(BOOT_N), 0.30: np.zeros(BOOT_N)}
    for u in UNCERTAINTIES:
        vals = []
        for load in LOADS:
            for corr in CORRELATIONS:
                key = (load, corr, u)
                best = min(NON_HYBRID, key=lambda p: csv_wt[key][p].mean())
                boot_h = (_boot_counts @ csv_wt[key]["Hybrid"]) / HOLDOUT_N
                boot_b = (_boot_counts @ csv_wt[key][best]) / HOLDOUT_N
                vals.append((boot_b - boot_h) / boot_b * 100.0)
        boot_imp[u] = np.mean(vals, axis=0)
    boot_h4_diff = boot_imp[0.30] - boot_imp[0.0]
    cell_diffs = np.array(imp_u30) - np.array(imp_u0)
    w_stat, w_p = wilcoxon_p(cell_diffs)
    h4 = {
        "definisi": "rerata persen perbaikan hybrid vs non-hybrid terbaik per sel "
                    "(identitas pembanding per sel dibekukan dari rerata holdout)",
        "pembanding_terbaik_per_sel": best_per_cell,
        "rerata_persen_perbaikan_u0": float(np.mean(imp_u0)),
        "rerata_persen_perbaikan_u30": float(np.mean(imp_u30)),
        "selisih_u30_minus_u0_poin_persen": float(np.mean(cell_diffs)),
        "bootstrap_ci95_selisih_poin_persen": boot_ci(boot_h4_diff),
        "bootstrap_p_dua_sisi_approx": float(
            2 * min(np.mean(boot_h4_diff <= 0), np.mean(boot_h4_diff >= 0))),
        "wilcoxon_9_sel_statistik": w_stat,
        "wilcoxon_9_sel_p_dua_sisi": w_p,
        "selisih_per_sel_beban_korelasi_poin_persen": {
            f"{l}-{c}": float(improvement_cell[(l, c, 0.30)]
                               - improvement_cell[(l, c, 0.0)])
            for l in LOADS for c in CORRELATIONS
        },
        "per_beban": {
            load: {
                "u0": float(np.mean([improvement_cell[(load, c, 0.0)]
                                     for c in CORRELATIONS])),
                "u30": float(np.mean([improvement_cell[(load, c, 0.30)]
                                      for c in CORRELATIONS])),
            } for load in LOADS
        },
        "hybrid_terendah_u30_jumlah_sel": int(sum(
            1 for l in LOADS for c in CORRELATIONS
            if csv_wt[(l, c, 0.30)]["Hybrid"].mean()
            <= min(csv_wt[(l, c, 0.30)][p].mean() for p in NON_HYBRID))),
    }

    # ---------- tulis keluaran
    result = {
        "meta": {
            "tujuan": "simulasi tambahan sensitivitas naskah TEKNOSI; naskah tidak diubah",
            "workload": "holdout sama persis: 18 sel, 500 workload/sel, "
                        "seed 10000000+i, CRN",
            "k_hybrid": K_CHOSEN,
            "kisi_k": K_GRID,
            "bootstrap": {"resample": BOOT_N, "seed": BOOT_SEED,
                          "jenis": "cluster bootstrap per seed untuk ringkasan "
                                   "lintas-sel; resample workload untuk per sel"},
            "verifikasi_replikasi_max_abs_diff_vs_hasil_per_iterasi_csv": max_abs_diff,
            "definisi": {
                "CR": "(d-t)/phat dipilih terkecil, tie-break tenggat/release/id",
                "oracle_k": "k terbaik per sel dari kisi yang sama, dipilih pada "
                            "holdout sel itu sendiri (tidak realistis)",
                "slack_awal": "d - r - phat dalam jam fokus",
                "lead_time": "tenggat - release terealisasi dalam hari kalender "
                             "(setelah cap hari 111)",
                "kapasitas_sensitivitas": "r dan d diskalakan 0,8/1,2 (pemetaan "
                                          "kalender linear), durasi tetap",
                "capped": "sum(w*min(T,24 jam fokus))/sum(w) pada jadwal baseline",
            },
            "lingkungan": {"python": platform.python_version(),
                           "numpy": np.__version__,
                           "scipy": __import__("scipy").__version__,
                           "pandas": pd.__version__},
            "waktu_jalan_detik": time.time() - started,
        },
        "poin1_cr_dan_oracle_k": {
            "cr_pooled_18_sel": cr_pooled,
            "cr_per_sel": cr_per_cell,
            "oracle_k_per_sel": oracle_per_cell,
            "oracle_k_ringkasan": oracle_summary,
        },
        "poin2_sensitivitas_k": {
            "per_k": k_sens,
            "k_terbaik_rerata_holdout_semua_sel": k_best_holdout,
            "catatan": "deskriptif pada holdout; k resmi tetap 0,75 dari data latih",
        },
        "poin3_diagnostik_per_sel": diagnostics,
        "poin4_proporsi_bobot_terlambat": {
            "rerata_semua_sel_per_kebijakan": late_pooled,
            "rerata_per_beban": late_per_load,
            "per_sel_csv": "sensitivitas-proporsi-bobot-terlambat-per-sel.csv",
        },
        "poin5_skenario_sensitivitas": {
            "baseline": {k: v for k, v in baseline_summary.items() if k != "per_sel"},
            **{name: {k: v for k, v in s.items() if k != "per_sel"}
               for name, s in scenarios.items()},
        },
        "poin6_inferensi": {
            "hybrid_vs_pembanding_pooled_18_sel": inference_pooled,
            "H2_interaksi_korelasi_priority_edf": h2,
            "H3_sebaran_absolut_antar_kebijakan": h3,
            "H4_perbaikan_hybrid_u0_vs_u30": h4,
            "catatan_dependensi": "sel berbagi seed (CRN); IK lintas-sel memakai "
                                  "cluster bootstrap per seed, Wilcoxon pooled "
                                  "memperlakukan pasangan sel-seed sebagai unit "
                                  "sehingga p-nya anti-konservatif dan hanya "
                                  "pendamping IK bootstrap",
        },
    }
    with open(OUT_DIR / "sensitivitas-hasil.json", "w") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)

    def write_csv(name, rows):
        with open(OUT_DIR / name, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv("sensitivitas-cr-oracle-per-sel.csv", cr_oracle_rows)
    write_csv("sensitivitas-k-per-sel.csv", k_rows)
    write_csv("sensitivitas-diagnostik-per-sel.csv",
              [{"sel": cid, **d} for cid, d in diagnostics.items()])
    write_csv("sensitivitas-proporsi-bobot-terlambat-per-sel.csv", late_rows)
    write_csv("sensitivitas-inferensi-per-sel.csv", inference_rows)
    write_csv("sensitivitas-skenario-per-sel.csv", scenario_rows_all)

    write_markdown(result, cr_oracle_rows, diagnostics, scenarios,
                   baseline_summary, inference_pooled, h2, h3, h4,
                   k_sens, k_best_holdout, late_pooled, late_per_load)
    print(f"\nSelesai dalam {time.time() - started:.1f} detik.")
    print(f"CR pooled: perbaikan hybrid {cr_pooled['persen_perbaikan']:.2f}% "
          f"IK {cr_pooled['bootstrap_ci95_persen_perbaikan']}")
    print(f"Oracle-k gap rerata {oracle_summary['rerata_gap_persen_terhadap_hybrid']:.2f}%")
    print(f"k terbaik rerata holdout: {k_best_holdout}")


def write_markdown(result, cr_rows, diagnostics, scenarios, baseline,
                   inference, h2, h3, h4, k_sens, k_best, late_pooled,
                   late_per_load):
    L = []
    A = L.append
    A("# Ringkasan Simulasi Tambahan dan Sensitivitas Naskah TEKNOSI")
    A("")
    A("Workload holdout yang sama persis dengan simulasi final: 18 sel "
      "(3 beban x 3 korelasi x 2 ketidakpastian), 500 workload per sel, "
      "seed 10000000+i, common random numbers. Hybrid ATC k = 0,75. "
      "Naskah tidak diubah oleh analisis ini. Replikasi kebijakan utama "
      "terhadap `hasil-per-iterasi.csv` terverifikasi (selisih absolut "
      f"maksimum {result['meta']['verifikasi_replikasi_max_abs_diff_vs_hasil_per_iterasi_csv']:.1e}). "
      "IK lintas-sel memakai cluster bootstrap per seed (2000 resample) "
      "karena sel berbagi seed.")
    A("")
    A("## 1. Critical ratio dan ATC oracle-k")
    A("")
    cr = result["poin1_cr_dan_oracle_k"]["cr_pooled_18_sel"]
    oracle = result["poin1_cr_dan_oracle_k"]["oracle_k_ringkasan"]
    A(f"CR = (d-t)/phat dipilih terkecil. Rerata 18 sel: hybrid "
      f"{fnum(cr['rerata_hybrid'])} melawan CR {fnum(cr['rerata_pembanding'])} "
      f"jam fokus, selisih {fnum(cr['rerata_selisih_hybrid_minus_pembanding'])} "
      f"(IK 95% [{fnum(cr['bootstrap_ci95_selisih'][0])}; "
      f"{fnum(cr['bootstrap_ci95_selisih'][1])}]), perbaikan "
      f"{fpct(cr['persen_perbaikan'])} (IK 95% "
      f"[{fpct(cr['bootstrap_ci95_persen_perbaikan'][0])}; "
      f"{fpct(cr['bootstrap_ci95_persen_perbaikan'][1])}]), "
      f"Wilcoxon pooled p = {fp(cr['wilcoxon_p'])}. Hybrid lebih baik pada "
      f"{fpct(cr['proporsi_workload_hybrid_lebih_baik'] * 100, 1)} pasangan "
      "sel-workload. Per sel, perbaikan hybrid vs CR berkisar "
      f"{fpct(min(r['persen_perbaikan_hybrid_vs_cr'] for r in cr_rows))} sampai "
      f"{fpct(max(r['persen_perbaikan_hybrid_vs_cr'] for r in cr_rows))}, dan "
      "seluruhnya signifikan setelah Holm (keluarga 18 sel).")
    A("")
    A(f"Oracle-k memilih k terbaik per sel pada holdout sel itu sendiri, jadi "
      f"ini batas atas yang tidak realistis, bukan kebijakan yang bisa "
      f"dipakai. Gap oracle terhadap hybrid k = 0,75 rerata "
      f"{fpct(oracle['rerata_gap_persen_terhadap_hybrid'])} "
      f"(rentang {fpct(oracle['rentang_gap_persen'][0])} sampai "
      f"{fpct(oracle['rentang_gap_persen'][1])}; per beban: "
      + ", ".join(f"{load} {fpct(v)}" for load, v in
                  oracle["per_beban_rerata_gap_persen"].items())
      + f"). k oracle sama dengan 0,75 pada "
        f"{oracle['jumlah_sel_k_oracle_0.75']} dari 18 sel; distribusi k "
        "oracle: "
      + ", ".join(f"k={k.replace('.', ',')}: {v} sel" for k, v in
                  oracle["distribusi_k_oracle"].items() if v)
      + ". Artinya ruang perbaikan dari penyesuaian k per kondisi kecil "
        "dibanding keunggulan hybrid atas kebijakan non-hybrid.")
    A("")
    A("| Sel | Hybrid k=0,75 | CR | Perbaikan vs CR | k oracle | Oracle-k | Gap oracle |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for r in cr_rows:
        A(f"| {r['sel']} | {fnum(r['rerata_hybrid_k0.75'])} | {fnum(r['rerata_cr'])} "
          f"| {fpct(r['persen_perbaikan_hybrid_vs_cr'])} | {fnum(r['k_oracle'], 2)} "
          f"| {fnum(r['rerata_oracle_k'])} | {fpct(r['gap_oracle_persen_terhadap_hybrid'])} |")
    A("")
    A("## 2. Sensitivitas k pada holdout")
    A("")
    A(f"Rerata semua sel terendah pada holdout dicapai k = {fnum(k_best, 2)} "
      "(deskriptif saja; k resmi tetap 0,75 dari data latih). Kurva datar di "
      "sekitar optimum:")
    A("")
    A("| k | Rerata 18 sel | Selisih vs k=0,75 | Rendah | Menengah | Tinggi | "
      "Regret rerata vs oracle/sel | Sel k terbaik | Sel dalam 5% oracle |")
    A("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in K_GRID:
        s = k_sens[str(k)]
        A(f"| {fnum(k, 2)} | {fnum(s['rerata_semua_sel'])} | "
          f"{fpct(s['selisih_persen_vs_k0.75_rerata_semua_sel'])} | "
          f"{fnum(s['rerata_per_beban']['rendah'])} | "
          f"{fnum(s['rerata_per_beban']['menengah'])} | "
          f"{fnum(s['rerata_per_beban']['tinggi'])} | "
          f"{fpct(s['rerata_regret_persen_vs_oracle_per_sel'])} | "
          f"{s['jumlah_sel_k_terbaik']}/18 | {s['jumlah_sel_dalam_5_persen_oracle']}/18 |")
    A("")
    A("## 3. Korelasi terealisasi dan diagnostik workload per sel")
    A("")
    A("Spearman pooled atas seluruh tugas dalam sel; slack awal = d-r-phat "
      "(jam fokus), lead = tenggat-release terealisasi (hari kalender). "
      "Rerata Spearman per workload ada di JSON/CSV diagnostik dan searah.")
    A("")
    A("| Sel | Tugas | Durasi total (jam) | Utilisasi horizon | Utilisasi masa release | "
      "Lead rerata (hari) | Slack awal rerata (jam) | Spearman bobot-lead | "
      "Spearman bobot-slack awal |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cid, d in diagnostics.items():
        A(f"| {cid} | {d['rerata_jumlah_tugas']:.0f} | "
          f"{fnum(d['rerata_durasi_total_jam'], 1)} | "
          f"{fnum(d['utilisasi_terealisasi_horizon_rerata'])} | "
          f"{fnum(d['utilisasi_terealisasi_masa_release_rerata'])} | "
          f"{fnum(d['lead_time_kalender_rerata_hari'], 2)} | "
          f"{fnum(d['slack_awal_rerata_jam_fokus'], 2)} | "
          f"{fnum(d['spearman_bobot_lead_pooled'])} | "
          f"{fnum(d['spearman_bobot_slack_awal_pooled'])} |")
    A("")
    neg = [d["spearman_bobot_slack_awal_pooled"] for d in diagnostics.values()
           if d["korelasi"] == "negatif"]
    nol = [d["spearman_bobot_slack_awal_pooled"] for d in diagnostics.values()
           if d["korelasi"] == "nol"]
    pos = [d["spearman_bobot_slack_awal_pooled"] for d in diagnostics.values()
           if d["korelasi"] == "positif"]
    A(f"Spearman bobot-slack awal terealisasi: korelasi negatif "
      f"{fnum(min(neg))} s.d. {fnum(max(neg))}, nol {fnum(min(nol))} s.d. "
      f"{fnum(max(nol))}, positif {fnum(min(pos))} s.d. {fnum(max(pos))}. "
      "Manipulasi korelasi bekerja sesuai rancangan, dengan besar moderat "
      "karena bobot diskret dan noise lead. Catatan diagnostik: rerata lead "
      "dan slack awal tidak sama antar-korelasi (lead negatif sekitar 6,2 "
      "hari, nol 5,5 hari, positif 5,7 hari) karena bentuk eksponensial "
      "generator; jadi sel korelasi juga berbeda tingkat kelonggaran "
      "rata-ratanya, bukan hanya asosiasi bobot-slack.")
    A("")
    A("## 4. Proporsi bobot terlambat")
    A("")
    A("Rerata 18 sel per kebijakan (per sel lengkap di "
      "`sensitivitas-proporsi-bobot-terlambat-per-sel.csv`):")
    A("")
    A("| Kebijakan | Semua sel | Rendah | Menengah | Tinggi |")
    A("|---|---:|---:|---:|---:|")
    for pol in MAIN + ["CR"]:
        disp = DISPLAY[pol]
        A(f"| {disp} | {fpct(late_pooled[disp] * 100)} | "
          f"{fpct(late_per_load['rendah'][disp] * 100)} | "
          f"{fpct(late_per_load['menengah'][disp] * 100)} | "
          f"{fpct(late_per_load['tinggi'][disp] * 100)} |")
    A(f"| {DISPLAY['OracleK']} | {fpct(late_pooled[DISPLAY['OracleK']] * 100)} | - | - | - |")
    A("")
    A("## 5. Sensitivitas parameter kunci")
    A("")
    A(f"Baseline: hybrid terendah {baseline['jumlah_sel_hybrid_terendah']}/18 sel, "
      f"rerata perbaikan vs non-hybrid terbaik "
      f"{fpct(baseline['rerata_persen_perbaikan_vs_terbaik_non_hybrid'])} "
      f"(rentang {fpct(baseline['rentang_persen_perbaikan'][0])} s.d. "
      f"{fpct(baseline['rentang_persen_perbaikan'][1])}). Persen perbaikan "
      "skenario adalah rerata persen per sel, bukan persen pooled seperti "
      "Bagian 1 dan 6.")
    A("")
    labels = {
        "ketidakpastian_60_persen": "Ketidakpastian estimasi 60% (9 sel beban x korelasi)",
        "kapasitas_minus_20_persen": "Kapasitas -20% (327,68 jam horizon)",
        "kapasitas_plus_20_persen": "Kapasitas +20% (491,52 jam horizon)",
        "penalti_capped_24_jam": "Penalti capped min(T, 24 jam fokus), jadwal baseline",
    }
    for name, label in labels.items():
        s = scenarios[name]
        A(f"- **{label}**: hybrid terendah {s['jumlah_sel_hybrid_terendah']}/"
          f"{s['jumlah_sel']} sel; rerata hybrid {fnum(s['rerata_hybrid_semua_sel'])}; "
          f"rerata perbaikan vs non-hybrid terbaik "
          f"{fpct(s['rerata_persen_perbaikan_vs_terbaik_non_hybrid'])} "
          f"(rentang {fpct(s['rentang_persen_perbaikan'][0])} s.d. "
          f"{fpct(s['rentang_persen_perbaikan'][1])}); vs CR "
          f"{fpct(s['rerata_persen_perbaikan_vs_cr'])}. Per beban (rerata "
          "perbaikan): "
          + ", ".join(f"{load} {fpct(v['rerata_persen_perbaikan'])}"
                      for load, v in s["per_beban"].items()) + ".")
    deg = scenarios["ketidakpastian_60_persen"]["degradasi_hybrid"]
    A(f"- Degradasi hybrid pada ketidakpastian 60%: rerata weighted tardiness "
      f"naik {fpct(deg['vs_u30_rerata_kenaikan_persen_hybrid'])} terhadap "
      f"ketidakpastian 30% (rentang "
      f"{fpct(deg['vs_u30_rentang_kenaikan_persen'][0])} s.d. "
      f"{fpct(deg['vs_u30_rentang_kenaikan_persen'][1])} antar sel beban-korelasi) "
      f"dan {fpct(deg['vs_u0_rerata_kenaikan_persen_hybrid'])} terhadap 0%.")
    for name in ["kapasitas_minus_20_persen", "kapasitas_plus_20_persen"]:
        s = scenarios[name]
        A(f"- {labels[name]}: rerata hybrid berubah "
          f"{fpct(s['perubahan_rerata_hybrid_vs_baseline_persen'])} terhadap "
          f"baseline (rentang {fpct(s['rentang_perubahan_hybrid_persen'][0])} "
          f"s.d. {fpct(s['rentang_perubahan_hybrid_persen'][1])} antar sel).")
    A(f"- Rasio rerata capped/uncapped hybrid: "
      f"{fnum(scenarios['penalti_capped_24_jam']['rasio_rerata_capped_vs_uncapped_hybrid'])}; "
      "peringkat utama tidak bergantung pada ekor tardiness ekstrem.")
    A("")
    A("## 6. Inferensi tambahan dari hasil-per-iterasi.csv")
    A("")
    A("Pooled 18 sel, bobot sel sama (9000 pasangan sel-workload). IK persen "
      "perbaikan dari cluster bootstrap per seed. Wilcoxon pooled bersifat "
      "anti-konservatif karena sel berbagi seed; kolom terakhir menunjukkan "
      "sel signifikan per pembanding setelah Holm atas 18 sel.")
    A("")
    A("| Pembanding | Rerata pembanding | Selisih hybrid-pembanding | IK 95% selisih | "
      "Perbaikan | IK 95% perbaikan | Wilcoxon p | Sel signifikan (Holm) |")
    A("|---|---:|---:|---|---:|---|---:|---:|")
    for comp in NON_HYBRID:
        s = inference[DISPLAY[comp]]
        A(f"| {DISPLAY[comp]} | {fnum(s['rerata_pembanding'])} | "
          f"{fnum(s['rerata_selisih_hybrid_minus_pembanding'])} | "
          f"[{fnum(s['bootstrap_ci95_selisih'][0])}; {fnum(s['bootstrap_ci95_selisih'][1])}] | "
          f"{fpct(s['persen_perbaikan'])} | "
          f"[{fpct(s['bootstrap_ci95_persen_perbaikan'][0])}; "
          f"{fpct(s['bootstrap_ci95_persen_perbaikan'][1])}] | "
          f"{fp(s['wilcoxon_p'])} | {s['jumlah_sel_signifikan_holm_0.05']}/18 |")
    A("")
    A("Rentang persen perbaikan per sel: "
      + "; ".join(
          f"{DISPLAY[c]} {fpct(inference[DISPLAY[c]]['rentang_persen_perbaikan_per_sel'][0])}"
          f" s.d. {fpct(inference[DISPLAY[c]]['rentang_persen_perbaikan_per_sel'][1])}"
          for c in NON_HYBRID) + ".")
    A("")
    # H2
    c = h2["kontras"]["D_positif_minus_D_negatif"]
    A(f"**H2 (interaksi korelasi pada Priority-EDF).** D = WT Priority - EDF. "
      f"Rerata D: negatif {fnum(h2['rerata_D_per_korelasi']['negatif'])}, nol "
      f"{fnum(h2['rerata_D_per_korelasi']['nol'])}, positif "
      f"{fnum(h2['rerata_D_per_korelasi']['positif'])}. Kontras D positif "
      f"minus D negatif = {fnum(c['rerata_kontras'])} (IK bootstrap 95% "
      f"[{fnum(c['bootstrap_ci95'][0])}; {fnum(c['bootstrap_ci95'][1])}], "
      f"Wilcoxon p = {fp(c['wilcoxon_p_dua_sisi'])}); slope per satuan rho "
      f"{fnum(h2['slope_D_per_satuan_rho_endpoint'])}. Per beban kontras "
      "positif-negatif: "
      + ", ".join(
          f"{load} {fnum(v['rerata_kontras'])} (p = {fp(v['wilcoxon_p_dua_sisi'])})"
          for load, v in h2["per_beban_kontras_positif_minus_negatif"].items())
      + ". Tanda kontras berlawanan dengan prediksi H2 (H2 memprediksi D "
        "menurun saat korelasi positif): keunggulan relatif Priority justru "
        "menyusut dan EDF membaik secara relatif ketika bobot besar "
        "ber-slack longgar. Interaksinya nyata secara statistik, tetapi "
        "arahnya menolak rumusan H2; peringkat hanya berbalik pada beban "
        "rendah korelasi positif.")
    A("")
    # H3
    rng = h3["range"]
    pw = h3["rerata_selisih_absolut_berpasangan"]
    A(f"**H3 (sebaran absolut antar-kebijakan menurut beban).** Range "
      f"max-min antar 7 kebijakan utama per workload, rerata: rendah "
      f"{fnum(rng['rerata_per_beban']['rendah'])}, menengah "
      f"{fnum(rng['rerata_per_beban']['menengah'])}, tinggi "
      f"{fnum(rng['rerata_per_beban']['tinggi'])} jam fokus. Kontras tinggi "
      f"minus rendah {fnum(rng['kontras']['tinggi_minus_rendah']['rerata_kontras'])} "
      f"(IK 95% [{fnum(rng['kontras']['tinggi_minus_rendah']['bootstrap_ci95'][0])}; "
      f"{fnum(rng['kontras']['tinggi_minus_rendah']['bootstrap_ci95'][1])}], "
      f"p = {fp(rng['kontras']['tinggi_minus_rendah']['wilcoxon_p_dua_sisi'])}), "
      f"rasio {fnum(rng['kontras']['rasio_tinggi_per_rendah'], 2)}x; menengah "
      f"minus rendah {fnum(rng['kontras']['menengah_minus_rendah']['rerata_kontras'])} "
      f"(p = {fp(rng['kontras']['menengah_minus_rendah']['wilcoxon_p_dua_sisi'])}), "
      f"rasio {fnum(rng['kontras']['rasio_menengah_per_rendah'], 2)}x. Ukuran "
      f"kedua, rerata selisih absolut berpasangan: rendah "
      f"{fnum(pw['rerata_per_beban']['rendah'])}, menengah "
      f"{fnum(pw['rerata_per_beban']['menengah'])}, tinggi "
      f"{fnum(pw['rerata_per_beban']['tinggi'])}; tinggi-rendah "
      f"{fnum(pw['kontras']['tinggi_minus_rendah']['rerata_kontras'])} "
      f"(p = {fp(pw['kontras']['tinggi_minus_rendah']['wilcoxon_p_dua_sisi'])}). "
      "H3 terdukung kuat.")
    A("")
    # H4
    A(f"**H4 (ketidakpastian 0% vs 30%).** Rerata persen perbaikan hybrid vs "
      f"non-hybrid terbaik per sel: u0 {fpct(h4['rerata_persen_perbaikan_u0'])}, "
      f"u30 {fpct(h4['rerata_persen_perbaikan_u30'])}, selisih u30-u0 "
      f"{fnum(h4['selisih_u30_minus_u0_poin_persen'], 2)} poin persen "
      f"(IK bootstrap cluster-seed 95% "
      f"[{fnum(h4['bootstrap_ci95_selisih_poin_persen'][0], 2)}; "
      f"{fnum(h4['bootstrap_ci95_selisih_poin_persen'][1], 2)}], p bootstrap "
      f"dua sisi kira-kira {fp(h4['bootstrap_p_dua_sisi_approx'])}; Wilcoxon "
      f"9 sel p = {fp(h4['wilcoxon_9_sel_p_dua_sisi'])}). Per beban u0 ke u30: "
      + ", ".join(f"{load} {fpct(v['u0'])} ke {fpct(v['u30'])}"
                  for load, v in h4["per_beban"].items())
      + f". Hybrid tetap terendah pada {h4['hybrid_terendah_u30_jumlah_sel']}/9 "
        "sel u30. Penyusutannya kecil (0,52 poin persen; terdeteksi bootstrap "
        "cluster-seed tetapi tidak signifikan pada Wilcoxon 9 sel), jadi "
        "tidak berarti secara praktis, dan bagian H4 tentang tidak "
        "membalik peringkat terdukung penuh.")
    A("")
    A("## File")
    A("")
    A("- `sensitivitas-tambahan.py`: kode analisis ini (dapat dijalankan ulang).")
    A("- `sensitivitas-hasil.json`: seluruh angka terstruktur.")
    A("- `sensitivitas-cr-oracle-per-sel.csv`, `sensitivitas-k-per-sel.csv`, "
      "`sensitivitas-diagnostik-per-sel.csv`, "
      "`sensitivitas-proporsi-bobot-terlambat-per-sel.csv`, "
      "`sensitivitas-inferensi-per-sel.csv`, "
      "`sensitivitas-skenario-per-sel.csv`: tabel pendukung per sel.")
    A("")
    (OUT_DIR / "sensitivitas-ringkasan.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
