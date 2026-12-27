#!/usr/bin/env python3
"""
Simulator final: perbandingan EDF, Priority Scheduling, hybrid slack-bobot
(adaptasi ATC), baseline dispatching, dan ablasi hybrid pada workload tugas
mahasiswa sintesis yang datang bertahap.

Jalankan ulang dengan:
    python3 simulator-final.py
Semua output ditulis ke direktori yang sama dengan berkas ini.

PARAMETER TERKUNCI (ditetapkan sebelum holdout dijalankan)
----------------------------------------------------------
Horizon            : 112 hari (16 pekan); hari 0 = Senin, hari % 7 >= 5 akhir pekan.
Release            : pekan seragam 0..13, hari kuliah seragam Senin..Jumat,
                     ditambah U(0, 0,5) hari. Tidak ada release baru pada
                     dua pekan terakhir horizon.
Kalender kapasitas : hari kuliah 3,2 jam fokus, akhir pekan 4,8 jam fokus
                     (1,5x hari kuliah), sama untuk semua tingkat beban.
                     Total kapasitas horizon = 16*(5*3,2 + 2*4,8) = 409,6 jam.
                     Release, tenggat, dan penyelesaian dipetakan ke waktu
                     kerja kumulatif (jam fokus) lewat kalender ini, sehingga
                     kapasitas harian tidak pernah terlampaui menurut
                     konstruksi. Di dalam satu hari, kapasitas terakumulasi
                     linear terhadap fraksi hari.
Beban              : rendah 40 tugas, menengah 55 tugas, tinggi 72 tugas.
                     Dengan rerata durasi terpotong 4,747 jam, utilisasi
                     ekspektasian terhadap kapasitas horizon adalah
                     0,46 / 0,64 / 0,83; terhadap kapasitas 14 pekan masa
                     release (358,4 jam) adalah 0,53 / 0,73 / 0,95.
Durasi aktual p    : lognormal median 4 jam, sigma log 0,6, dipotong
                     (clipping) ke [0,5, 16] jam.
Bobot w            : 2 / 5 / 10 / 20 dengan probabilitas 0,4 / 0,3 / 0,2 / 0,1.
Lead time          : median dasar 5 hari,
                     lead = max(2, 5 * exp(rho*0,4*z + eps)),
                     z = (ln w - ln 5)/0,8, eps ~ N(0, 0,45) hari log.
                     rho = -1 (negatif), 0 (nol), +1 (positif) mengendalikan
                     hubungan bobot-slack: rho positif berarti tugas berbobot
                     besar cenderung berlead lebih panjang (slack longgar),
                     rho negatif sebaliknya. Tenggat = min(111, release+lead)
                     hari kalender, lalu dipetakan ke jam kerja kumulatif.
Estimasi durasi    : phat = p * exp(sigma_u * eps_u), eps_u ~ N(0,1),
                     sigma_u = 0 (tepat) atau 0,30 (ketidakpastian 30%).
                     Noise selalu ditarik walaupun sigma_u = 0 agar workload
                     antar-sel memakai common random numbers.
Sel                : 3 beban x 3 korelasi x 2 ketidakpastian = 18 sel.
Holdout            : 500 workload per sel. Seed holdout = 10.000.000 + i
                     (i = 0..499), sama untuk semua sel dan semua kebijakan
                     (common random numbers); urutan penarikan acak tetap
                     sehingga workload antar-sel berbagi komponen dasar yang
                     sama dan workload beban lebih kecil adalah awalan
                     (prefix) dari beban lebih besar pada seed yang sama.
Latih (tuning k)   : 500 workload terpisah, beban menengah, korelasi nol,
                     ketidakpastian 30%, seed = 1.000.000 + i (i = 0..499).
                     Kisi k = [0,25; 0,5; 0,75; 1; 1,5; 2; 3; 4; 6; 8].
                     k dipilih dari rerata metrik primer terendah pada data
                     latih (seri: k terkecil), lalu dibekukan untuk holdout.
Bootstrap          : 2.000 resample berpasangan per perbandingan,
                     seed tetap 20261223, CI persentil 95%.

KEBIJAKAN (non-preemptive; keputusan setiap sumber daya bebas dan ada tugas
tersedia; tugas tidak pernah dimulai sebelum release-nya)
----------------------------------------------------------
EDF                : tenggat terkecil.
Priority           : bobot terbesar (Priority Scheduling).
Hybrid             : indeks ATC terbesar,
                     I = (w/phat) * exp(-max(slack,0)/(k*avg_phat)),
                     slack = d - t - phat, avg_phat = rerata phat tugas
                     yang tersedia pada saat keputusan.
FCFS               : release terawal.
SPT                : phat terkecil.
WSPT               : w/phat terbesar.
LeastSlack         : slack terkecil.
HybridTanpaSlack   : ablasi, indeks w/phat saja (secara konstruksi identik
                     dengan WSPT, termasuk tie-break; dicatat eksplisit).
HybridTanpaBobot   : ablasi, indeks (1/phat)*exp(-max(slack,0)/(k*avg_phat)).
Tie-break deterministik: tenggat terdekat, lalu release terawal, lalu id tugas
(EDF memakai bobot terbesar sebagai tie-break pertama; Priority memakai
tenggat terdekat; LeastSlack memakai bobot terbesar).

METRIK
------
Primer   : normalized weighted tardiness = sum(w_i*max(0,C_i-d_i))/sum(w_i),
           dalam jam kerja.
Sekunder : proporsi tugas terlambat dan proporsi bobot terlambat
           (sum w_i tugas terlambat / sum w_i).
"""

from __future__ import annotations

import csv
import json
import math
import platform
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

OUT_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------- parameter
HORIZON_DAYS = 112
RELEASE_WEEKS = 14
CAP_WEEKDAY = 3.2
CAP_WEEKEND = 4.8
TOTAL_CAPACITY = 16 * (5 * CAP_WEEKDAY + 2 * CAP_WEEKEND)  # 409,6 jam
LOADS = {"rendah": 40, "menengah": 55, "tinggi": 72}
CORRELATIONS = {"negatif": -1.0, "nol": 0.0, "positif": 1.0}
UNCERTAINTIES = [0.0, 0.30]
DURATION_MEDIAN = 4.0
DURATION_SIGMA = 0.6
DURATION_MIN, DURATION_MAX = 0.5, 16.0
WEIGHTS = [2, 5, 10, 20]
WEIGHT_PROBS = [0.4, 0.3, 0.2, 0.1]
LEAD_MEDIAN_DAYS = 5.0
LEAD_SIGMA = 0.45
LEAD_MIN_DAYS = 2.0
LEAD_CORR_COEF = 0.4
DEADLINE_CAP_DAY = 111.0
K_GRID = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
TRAIN_N = 500
TRAIN_SEED_BASE = 1_000_000
HOLDOUT_N = 500
HOLDOUT_SEED_BASE = 10_000_000
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 20261223
ALPHA = 0.05

POLICIES = [
    "EDF",
    "Priority",
    "Hybrid",
    "FCFS",
    "SPT",
    "WSPT",
    "LeastSlack",
    "HybridTanpaSlack",
    "HybridTanpaBobot",
]
MAIN_POLICIES = POLICIES[:7]
NON_HYBRID = ["EDF", "Priority", "FCFS", "SPT", "WSPT", "LeastSlack"]
ABLATIONS = ["HybridTanpaSlack", "HybridTanpaBobot"]
DISPLAY = {
    "EDF": "EDF",
    "Priority": "Priority Scheduling",
    "Hybrid": "Hybrid slack-bobot",
    "FCFS": "FCFS",
    "SPT": "SPT",
    "WSPT": "WSPT",
    "LeastSlack": "Least slack",
    "HybridTanpaSlack": "Hybrid tanpa slack",
    "HybridTanpaBobot": "Hybrid tanpa bobot",
}
METRICS = ["weighted_tardiness", "proporsi_terlambat", "proporsi_bobot_terlambat"]

PARAMETERS = {
    "horizon_hari": HORIZON_DAYS,
    "pekan_release": RELEASE_WEEKS,
    "release": "pekan U{0..13}, hari kuliah U{Senin..Jumat}, + U(0,0.5) hari",
    "kapasitas_hari_kuliah_jam": CAP_WEEKDAY,
    "kapasitas_akhir_pekan_jam": CAP_WEEKEND,
    "kapasitas_total_horizon_jam": TOTAL_CAPACITY,
    "beban_jumlah_tugas": LOADS,
    "utilisasi_ekspektasian_horizon": {
        k: round(v * 4.747039764025446 / TOTAL_CAPACITY, 4) for k, v in LOADS.items()
    },
    "utilisasi_ekspektasian_masa_release_14_pekan": {
        k: round(v * 4.747039764025446 / (14 * (5 * CAP_WEEKDAY + 2 * CAP_WEEKEND)), 4)
        for k, v in LOADS.items()
    },
    "durasi": "lognormal median 4 jam, sigma log 0.6, clipping [0.5, 16] jam",
    "bobot": {"nilai": WEIGHTS, "probabilitas": WEIGHT_PROBS},
    "lead_time": (
        "max(2, 5*exp(rho*0.4*z + eps)) hari, z=(ln w-ln 5)/0.8, "
        "eps~N(0,0.45); tenggat=min(111, release+lead)"
    ),
    "korelasi_bobot_slack_rho": CORRELATIONS,
    "ketidakpastian_estimasi_sigma": UNCERTAINTIES,
    "estimasi_durasi": "phat = p*exp(sigma_u*eps_u), eps_u~N(0,1)",
    "sel_total": 18,
    "latih": {
        "n_workload": TRAIN_N,
        "kondisi": "beban menengah, korelasi nol, ketidakpastian 0.30",
        "seed": f"{TRAIN_SEED_BASE}+i, i=0..{TRAIN_N - 1}",
        "kisi_k": K_GRID,
        "kriteria": "rerata normalized weighted tardiness terendah; seri: k terkecil",
    },
    "holdout": {
        "n_workload_per_sel": HOLDOUT_N,
        "seed": f"{HOLDOUT_SEED_BASE}+i, i=0..{HOLDOUT_N - 1}, sama untuk semua sel/kebijakan (CRN)",
    },
    "bootstrap": {"resample": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED, "ci": "persentil 95%"},
    "kebijakan": [DISPLAY[p] for p in POLICIES],
    "metrik_primer": "normalized weighted tardiness (jam kerja)",
    "metrik_sekunder": ["proporsi tugas terlambat", "proporsi bobot terlambat"],
    "avg_phat_hybrid": "rerata phat tugas tersedia pada saat keputusan",
    "catatan_ablasi": "Hybrid tanpa slack berindeks w/phat sehingga identik dengan WSPT menurut konstruksi",
}


# ------------------------------------------------------------------ kalender
def _day_capacity(day: int) -> float:
    return CAP_WEEKEND if day % 7 >= 5 else CAP_WEEKDAY


# Kapasitas kumulatif pada awal setiap hari, untuk pemetaan cepat.
_CUM_AT_DAY_START = [0.0]
for _d in range(HORIZON_DAYS + 60):
    _CUM_AT_DAY_START.append(_CUM_AT_DAY_START[-1] + _day_capacity(_d))


def cum_capacity(day_float: float) -> float:
    """Petakan waktu kalender (hari) ke waktu kerja kumulatif (jam fokus)."""
    d = int(math.floor(day_float))
    frac = day_float - d
    return _CUM_AT_DAY_START[d] + _day_capacity(d) * frac


# ------------------------------------------------------------------ generator
# Tugas: tuple (r, p, phat, d, w, id); r/d dalam jam kerja kumulatif.
def generate_workload(seed: int, n_tasks: int, rho: float, sigma_u: float):
    rng = random.Random(seed)
    tasks = []
    cum_probs = np.cumsum(WEIGHT_PROBS)
    for i in range(n_tasks):
        week = rng.randrange(RELEASE_WEEKS)
        weekday = rng.randrange(5)
        release_day = week * 7 + weekday + rng.random() * 0.5
        p = rng.lognormvariate(math.log(DURATION_MEDIAN), DURATION_SIGMA)
        p = min(DURATION_MAX, max(DURATION_MIN, p))
        u = rng.random()
        w = WEIGHTS[int(np.searchsorted(cum_probs, u, side="right"))]
        z = (math.log(w) - math.log(5.0)) / 0.8
        lead = LEAD_MEDIAN_DAYS * math.exp(
            rho * LEAD_CORR_COEF * z + rng.gauss(0.0, LEAD_SIGMA)
        )
        lead = max(LEAD_MIN_DAYS, lead)
        deadline_day = min(DEADLINE_CAP_DAY, release_day + lead)
        eps_u = rng.gauss(0.0, 1.0)  # selalu ditarik: CRN antar ketidakpastian
        phat = p * math.exp(sigma_u * eps_u)
        tasks.append(
            (
                cum_capacity(release_day),
                p,
                phat,
                cum_capacity(deadline_day),
                float(w),
                i,
            )
        )
    tasks.sort(key=lambda x: (x[0], x[5]))
    return tasks


# ------------------------------------------------------------------ kebijakan
def run_policy(tasks, policy: str, k: float):
    """Jalankan satu kebijakan non-preemptive; kembalikan metrik + diagnostik."""
    n = len(tasks)
    total_weight = sum(x[4] for x in tasks)
    avail: list = []
    idx = 0
    t = 0.0
    weighted_tardiness_sum = 0.0
    late_count = 0
    late_weight = 0.0
    min_start_minus_release = math.inf
    completed = 0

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
        elif policy in ("WSPT", "HybridTanpaSlack"):
            chosen = min(avail, key=lambda x: (-x[4] / x[2], x[3], x[0], x[5]))
        elif policy == "LeastSlack":
            chosen = min(
                avail, key=lambda x: (x[3] - t - x[2], -x[4], x[3], x[0], x[5])
            )
        elif policy in ("Hybrid", "HybridTanpaBobot"):
            avg_phat = sum(x[2] for x in avail) / len(avail)
            denom = k * avg_phat
            if policy == "Hybrid":
                chosen = min(
                    avail,
                    key=lambda x: (
                        -(x[4] / x[2])
                        * math.exp(-max(x[3] - t - x[2], 0.0) / denom),
                        x[3],
                        x[0],
                        x[5],
                    ),
                )
            else:
                chosen = min(
                    avail,
                    key=lambda x: (
                        -(1.0 / x[2])
                        * math.exp(-max(x[3] - t - x[2], 0.0) / denom),
                        x[3],
                        x[0],
                        x[5],
                    ),
                )
        else:  # pragma: no cover
            raise ValueError(f"kebijakan tidak dikenal: {policy}")

        avail.remove(chosen)
        r, p, _phat, d, w, _tid = chosen
        start = t
        min_start_minus_release = min(min_start_minus_release, start - r)
        t = start + p
        completed += 1
        if t > d:
            late_count += 1
            late_weight += w
            weighted_tardiness_sum += w * (t - d)

    return {
        "weighted_tardiness": weighted_tardiness_sum / total_weight,
        "proporsi_terlambat": late_count / n,
        "proporsi_bobot_terlambat": late_weight / total_weight,
        "_completed": completed,
        "_min_start_minus_release": min_start_minus_release,
    }


# ------------------------------------------------------------------ statistik
def mean_ci(values: np.ndarray):
    n = len(values)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if n > 1 else 0.0
    half = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)) if n > 1 else 0.0
    return mean, mean - half, mean + half, sd


def paired_stats(hybrid: np.ndarray, comparator: np.ndarray, boot_rng):
    """Selisih berpasangan hybrid - pembanding pada metrik primer."""
    diff = hybrid - comparator
    n = len(diff)
    mean_diff = float(diff.mean())
    sd_diff = float(diff.std(ddof=1)) if n > 1 else 0.0
    idx = boot_rng.integers(0, n, size=(BOOTSTRAP_N, n))
    boot_means = diff[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    if np.all(diff == 0):
        wilcoxon_stat, wilcoxon_p = 0.0, 1.0
    else:
        res = stats.wilcoxon(diff, alternative="two-sided")
        wilcoxon_stat, wilcoxon_p = float(res.statistic), float(res.pvalue)
    mean_comp = float(comparator.mean())
    return {
        "rerata_hybrid": float(hybrid.mean()),
        "rerata_pembanding": mean_comp,
        "rerata_selisih_hybrid_minus_pembanding": mean_diff,
        "bootstrap_ci95_selisih": [float(ci_low), float(ci_high)],
        "persen_perbaikan": float(-mean_diff / mean_comp * 100.0) if mean_comp else 0.0,
        "effect_size_dz": float(mean_diff / sd_diff) if sd_diff else 0.0,
        "wilcoxon_statistik": wilcoxon_stat,
        "wilcoxon_p": wilcoxon_p,
        "proporsi_workload_hybrid_lebih_baik": float(np.mean(diff < 0)),
        "proporsi_workload_seri": float(np.mean(diff == 0)),
    }


def holm_adjust(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, (m - rank) * pvalues[i])
        adjusted[i] = min(1.0, running_max)
    return adjusted


def pareto_frontier(points: dict[str, tuple[float, float]]) -> list[str]:
    """Kebijakan non-dominated pada (metrik primer, proporsi terlambat)."""
    frontier = []
    for name, (x, y) in points.items():
        dominated = any(
            ox <= x and oy <= y and (ox < x or oy < y)
            for other, (ox, oy) in points.items()
            if other != name
        )
        if not dominated:
            frontier.append(name)
    return sorted(frontier, key=lambda name: points[name][0])


# ------------------------------------------------------------------ validasi
def self_test():
    # Contoh manual: dua tugas tersedia di t=0.
    # A: p=2, d=3, w=2 ; B: p=2, d=10, w=20. EDF memilih A lalu B (tanpa
    # keterlambatan). Priority memilih B lalu A: A selesai t=4, tardiness 1,
    # weighted tardiness ternormalisasi = 2*1/22.
    tasks = [(0.0, 2.0, 2.0, 3.0, 2.0, 0), (0.0, 2.0, 2.0, 10.0, 20.0, 1)]
    edf = run_policy(tasks, "EDF", 1.0)
    pri = run_policy(tasks, "Priority", 1.0)
    assert abs(edf["weighted_tardiness"]) < 1e-12
    assert abs(pri["weighted_tardiness"] - 2.0 / 22.0) < 1e-12
    # Release: tugas rilis t=5 tidak boleh mulai sebelum 5.
    tasks2 = [(5.0, 1.0, 1.0, 6.0, 2.0, 0)]
    res = run_policy(tasks2, "Hybrid", 1.0)
    assert res["_min_start_minus_release"] >= -1e-9
    assert abs(res["weighted_tardiness"]) < 1e-12
    # Pemetaan kalender monoton dan total kapasitas benar.
    assert abs(cum_capacity(112.0) - TOTAL_CAPACITY) < 1e-9
    assert cum_capacity(6.0) > cum_capacity(5.0) > cum_capacity(4.0)


# ------------------------------------------------------------------ gambar
def make_figures(cells, paired_best, tuning, k_chosen):
    plt.rcParams.update({"font.size": 9})

    # 1) Heatmap keunggulan hybrid vs terbaik non-hybrid.
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    loads = list(LOADS)
    corrs = list(CORRELATIONS)
    all_vals = [
        paired_best[(load, corr, u)]["persen_perbaikan"]
        for load in loads
        for corr in corrs
        for u in UNCERTAINTIES
    ]
    vmin, vmax = min(0.0, min(all_vals)), max(all_vals)
    for ax, u in zip(axes, UNCERTAINTIES):
        mat = np.array(
            [
                [paired_best[(load, corr, u)]["persen_perbaikan"] for corr in corrs]
                for load in loads
            ]
        )
        im = ax.imshow(mat, cmap="RdYlGn", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(corrs)), [c.capitalize() for c in corrs])
        ax.set_yticks(range(len(loads)), [l.capitalize() for l in loads])
        ax.set_xlabel("Korelasi bobot-slack")
        ax.set_title(f"Ketidakpastian estimasi {int(u * 100)}%")
        for i in range(len(loads)):
            for j in range(len(corrs)):
                ax.text(
                    j, i, f"{mat[i, j]:.1f}%", ha="center", va="center",
                    color="black", fontsize=10, fontweight="bold",
                )
    axes[0].set_ylabel("Beban")
    fig.suptitle(
        "Perbaikan normalized weighted tardiness hybrid vs kebijakan\n"
        "non-hybrid terbaik per sel (%)"
    )
    fig.subplots_adjust(left=0.09, right=0.97, top=0.80, bottom=0.24, wspace=0.12)
    cax = fig.add_axes([0.30, 0.07, 0.40, 0.03])
    fig.colorbar(im, cax=cax, orientation="horizontal", label="Perbaikan (%)")
    fig.savefig(OUT_DIR / "heatmap-keunggulan-hybrid.png", dpi=200)
    plt.close(fig)

    # 2) Pareto semua beban (korelasi nol), panel beban x ketidakpastian.
    fig, axes = plt.subplots(3, 2, figsize=(10, 10), sharex=False, sharey=False)
    markers = {
        "EDF": "o", "Priority": "s", "Hybrid": "*", "FCFS": "^", "SPT": "v",
        "WSPT": "D", "LeastSlack": "P", "HybridTanpaSlack": "x",
        "HybridTanpaBobot": "X",
    }
    for row, load in enumerate(loads):
        for col, u in enumerate(UNCERTAINTIES):
            ax = axes[row][col]
            cell = cells[(load, "nol", u)]
            points = {
                p: (
                    cell[p]["weighted_tardiness"]["rerata"],
                    cell[p]["proporsi_terlambat"]["rerata"] * 100,
                )
                for p in POLICIES
            }
            frontier = pareto_frontier(points)
            fx = [points[p][0] for p in frontier]
            fy = [points[p][1] for p in frontier]
            ax.plot(fx, fy, color="gray", linestyle="--", linewidth=1, zorder=1)
            label_offsets = {
                "EDF": (5, 5), "Priority": (5, 6), "Hybrid": (6, 4),
                "FCFS": (5, 5), "SPT": (5, -2), "WSPT": (5, -11),
                "LeastSlack": (5, 5), "HybridTanpaBobot": (5, -12),
            }
            for p in POLICIES:
                if p == "HybridTanpaSlack":
                    continue  # titik identik dengan WSPT; label digabung di bawah
                x, y = points[p]
                on_frontier = p in frontier
                ax.scatter(
                    x, y, marker=markers[p],
                    s=220 if p == "Hybrid" else 80,
                    edgecolors="black" if on_frontier else "none",
                    linewidths=1.2 if on_frontier else 0,
                    zorder=3 if p == "Hybrid" else 2,
                )
                label = (
                    "WSPT = hybrid tanpa slack" if p == "WSPT" else DISPLAY[p]
                )
                ax.annotate(
                    label, (x, y), textcoords="offset points",
                    xytext=label_offsets[p], fontsize=7.5,
                )
            xs = [v[0] for v in points.values()]
            ys = [v[1] for v in points.values()]
            x_pad = 0.08 * (max(xs) - min(xs) or 1)
            y_pad = 0.10 * (max(ys) - min(ys) or 1)
            ax.set_xlim(min(xs) - x_pad, max(xs) + 3.2 * x_pad)
            ax.set_ylim(min(ys) - y_pad, max(ys) + y_pad)
            ax.set_title(
                f"Beban {load}, ketidakpastian {int(u * 100)}% (korelasi nol)"
            )
            ax.set_xlabel("Normalized weighted tardiness (jam kerja)")
            ax.grid(alpha=0.3)
    for row in range(3):
        axes[row][0].set_ylabel("Proporsi tugas terlambat (%)")
    fig.suptitle(
        "Pareto metrik primer vs proporsi terlambat\n"
        "(garis putus-putus: frontier non-dominated; WSPT = hybrid tanpa slack)"
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pareto-semua-beban.png", dpi=200)
    plt.close(fig)

    # 3) Metrik primer per kebijakan menurut beban (korelasi nol).
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    x = np.arange(len(loads))
    for ax, u in zip(axes, UNCERTAINTIES):
        for p in MAIN_POLICIES:
            means = [cells[(load, "nol", u)][p]["weighted_tardiness"]["rerata"] for load in loads]
            lows = [cells[(load, "nol", u)][p]["weighted_tardiness"]["ci95"][0] for load in loads]
            highs = [cells[(load, "nol", u)][p]["weighted_tardiness"]["ci95"][1] for load in loads]
            ax.plot(x, means, marker="o", linewidth=2.2 if p == "Hybrid" else 1.4,
                    label=DISPLAY[p])
            ax.fill_between(x, lows, highs, alpha=0.12)
        ax.set_xticks(x, [l.capitalize() for l in loads])
        ax.set_xlabel("Beban")
        ax.set_title(f"Ketidakpastian {int(u * 100)}% (korelasi nol)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Normalized weighted tardiness (jam kerja)")
    axes[1].legend(fontsize=8, loc="upper left")
    fig.suptitle("Metrik primer per kebijakan menurut beban (rerata dan CI 95%)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "metrik-primer-per-kebijakan.png", dpi=200)
    plt.close(fig)

    # 4) Kurva tuning k.
    fig, ax = plt.subplots(figsize=(7, 4))
    ks = [row["k"] for row in tuning]
    means = [row["rerata_weighted_tardiness"] for row in tuning]
    lows = [row["ci95"][0] for row in tuning]
    highs = [row["ci95"][1] for row in tuning]
    ax.plot(ks, means, marker="o", label="Data latih (500 workload)")
    ax.fill_between(ks, lows, highs, alpha=0.15, label="CI 95% rerata")
    ax.axvline(k_chosen, color="red", linestyle="--", label=f"k terpilih = {k_chosen:g}")
    ax.set_xscale("log")
    ax.set_xticks(ks, [f"{k:g}" for k in ks])
    ax.set_xlabel("Parameter look-ahead k")
    ax.set_ylabel("Normalized weighted tardiness (jam kerja)")
    ax.set_title(
        "Tuning k pada workload latih\n"
        "(beban menengah, korelasi nol, ketidakpastian 30%)"
    )
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "kurva-tuning-k.png", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ utama
def main():
    started = time.time()
    self_test()

    # --- tuning k pada workload latih terpisah (CRN antar-k) ---
    train_workloads = [
        generate_workload(TRAIN_SEED_BASE + i, LOADS["menengah"], 0.0, 0.30)
        for i in range(TRAIN_N)
    ]
    tuning = []
    for k in K_GRID:
        wt, late = [], []
        for tasks in train_workloads:
            res = run_policy(tasks, "Hybrid", k)
            wt.append(res["weighted_tardiness"])
            late.append(res["proporsi_terlambat"])
        mean, lo, hi, _sd = mean_ci(np.array(wt))
        tuning.append(
            {
                "k": k,
                "rerata_weighted_tardiness": mean,
                "ci95": [lo, hi],
                "rerata_proporsi_terlambat": float(np.mean(late)),
            }
        )
        print(f"tuning k={k:g}: wtard={mean:.4f} late={np.mean(late) * 100:.2f}%")
    k_chosen = min(tuning, key=lambda r: (r["rerata_weighted_tardiness"], r["k"]))["k"]
    print(f"k terpilih (latih, dibekukan): {k_chosen:g}")

    # --- holdout 18 sel ---
    boot_rng = np.random.default_rng(BOOTSTRAP_SEED)
    per_iteration_rows = []
    cells = {}          # (load, corr, u) -> policy -> metric -> summary
    raw = {}            # (load, corr, u) -> policy -> metric -> np.array
    paired = {}         # (load, corr, u) -> comparator -> stats
    paired_best = {}    # (load, corr, u) -> stats vs terbaik non-hybrid
    best_non_hybrid = {}
    pareto = {}
    validation = {
        "min_start_minus_release_jam": math.inf,
        "semua_metrik_nonnegatif": True,
        "semua_tugas_selesai": True,
        "proporsi_dalam_0_1": True,
    }
    realized_utilization = {}

    for load, n_tasks in LOADS.items():
        for corr_label, rho in CORRELATIONS.items():
            for sigma_u in UNCERTAINTIES:
                cell_key = (load, corr_label, sigma_u)
                cell_id = f"{load}-{corr_label}-u{int(sigma_u * 100)}"
                values = {p: {m: [] for m in METRICS} for p in POLICIES}
                utils = []
                for i in range(HOLDOUT_N):
                    seed = HOLDOUT_SEED_BASE + i
                    tasks = generate_workload(seed, n_tasks, rho, sigma_u)
                    total_duration = sum(x[1] for x in tasks)
                    utilization = total_duration / TOTAL_CAPACITY
                    utils.append(utilization)
                    for policy in POLICIES:
                        res = run_policy(tasks, policy, k_chosen)
                        validation["min_start_minus_release_jam"] = min(
                            validation["min_start_minus_release_jam"],
                            res["_min_start_minus_release"],
                        )
                        if res["_completed"] != n_tasks:
                            validation["semua_tugas_selesai"] = False
                        for m in METRICS:
                            if res[m] < 0:
                                validation["semua_metrik_nonnegatif"] = False
                            values[policy][m].append(res[m])
                        if not (0.0 <= res["proporsi_terlambat"] <= 1.0):
                            validation["proporsi_dalam_0_1"] = False
                        if not (0.0 <= res["proporsi_bobot_terlambat"] <= 1.0):
                            validation["proporsi_dalam_0_1"] = False
                        per_iteration_rows.append(
                            {
                                "sel": cell_id,
                                "beban": load,
                                "jumlah_tugas": n_tasks,
                                "korelasi": corr_label,
                                "rho": rho,
                                "ketidakpastian": sigma_u,
                                "iterasi": i,
                                "seed": seed,
                                "kebijakan": DISPLAY[policy],
                                "weighted_tardiness": res["weighted_tardiness"],
                                "proporsi_terlambat": res["proporsi_terlambat"],
                                "proporsi_bobot_terlambat": res[
                                    "proporsi_bobot_terlambat"
                                ],
                                "total_durasi_aktual_jam": total_duration,
                                "utilisasi_horizon": utilization,
                            }
                        )
                realized_utilization[cell_id] = {
                    "rerata": float(np.mean(utils)),
                    "sd": float(np.std(utils, ddof=1)),
                }
                raw[cell_key] = {
                    p: {m: np.array(values[p][m]) for m in METRICS} for p in POLICIES
                }
                cells[cell_key] = {}
                for policy in POLICIES:
                    cells[cell_key][policy] = {}
                    for m in METRICS:
                        mean, lo, hi, sd = mean_ci(raw[cell_key][policy][m])
                        cells[cell_key][policy][m] = {
                            "rerata": mean,
                            "ci95": [lo, hi],
                            "sd": sd,
                        }
                best = min(
                    NON_HYBRID,
                    key=lambda p: cells[cell_key][p]["weighted_tardiness"]["rerata"],
                )
                best_non_hybrid[cell_key] = best
                paired[cell_key] = {}
                for comparator in POLICIES:
                    if comparator == "Hybrid":
                        continue
                    paired[cell_key][comparator] = paired_stats(
                        raw[cell_key]["Hybrid"]["weighted_tardiness"],
                        raw[cell_key][comparator]["weighted_tardiness"],
                        boot_rng,
                    )
                paired_best[cell_key] = paired[cell_key][best]
                points = {
                    p: (
                        cells[cell_key][p]["weighted_tardiness"]["rerata"],
                        cells[cell_key][p]["proporsi_terlambat"]["rerata"],
                    )
                    for p in POLICIES
                }
                pareto[cell_key] = pareto_frontier(points)
                print(
                    f"{cell_id}: hybrid="
                    f"{cells[cell_key]['Hybrid']['weighted_tardiness']['rerata']:.4f} "
                    f"terbaik non-hybrid={best} "
                    f"({cells[cell_key][best]['weighted_tardiness']['rerata']:.4f}), "
                    f"perbaikan={paired_best[cell_key]['persen_perbaikan']:.2f}%"
                )

    # --- Holm untuk keluarga 18 perbandingan hybrid vs terbaik non-hybrid ---
    cell_keys = [
        (load, corr, u)
        for load in LOADS
        for corr in CORRELATIONS
        for u in UNCERTAINTIES
    ]
    raw_p = [paired_best[key]["wilcoxon_p"] for key in cell_keys]
    holm_p = holm_adjust(raw_p)
    holm = {}
    for key, p_raw, p_adj in zip(cell_keys, raw_p, holm_p):
        cell_id = f"{key[0]}-{key[1]}-u{int(key[2] * 100)}"
        holm[cell_id] = {
            "pembanding_terbaik_non_hybrid": DISPLAY[best_non_hybrid[key]],
            "wilcoxon_p": p_raw,
            "holm_p": p_adj,
            "signifikan_alpha_0.05": bool(p_adj < ALPHA),
        }
        paired_best[key]["holm_p"] = p_adj

    # --- ringkasan interaksi deskriptif ---
    def marginal(filter_fn, value_fn):
        vals = [value_fn(key) for key in cell_keys if filter_fn(key)]
        return float(np.mean(vals))

    interaction = {
        "persen_perbaikan_hybrid_vs_terbaik": {
            "per_beban": {
                load: marginal(
                    lambda key, load=load: key[0] == load,
                    lambda key: paired_best[key]["persen_perbaikan"],
                )
                for load in LOADS
            },
            "per_korelasi": {
                corr: marginal(
                    lambda key, corr=corr: key[1] == corr,
                    lambda key: paired_best[key]["persen_perbaikan"],
                )
                for corr in CORRELATIONS
            },
            "per_ketidakpastian": {
                str(u): marginal(
                    lambda key, u=u: key[2] == u,
                    lambda key: paired_best[key]["persen_perbaikan"],
                )
                for u in UNCERTAINTIES
            },
            "beban_x_korelasi_rerata_atas_ketidakpastian": {
                load: {
                    corr: marginal(
                        lambda key, load=load, corr=corr: key[0] == load
                        and key[1] == corr,
                        lambda key: paired_best[key]["persen_perbaikan"],
                    )
                    for corr in CORRELATIONS
                }
                for load in LOADS
            },
        },
        "edf_vs_priority_rerata_weighted_tardiness": {
            "per_korelasi": {
                corr: {
                    "EDF": marginal(
                        lambda key, corr=corr: key[1] == corr,
                        lambda key: cells[key]["EDF"]["weighted_tardiness"]["rerata"],
                    ),
                    "Priority": marginal(
                        lambda key, corr=corr: key[1] == corr,
                        lambda key: cells[key]["Priority"]["weighted_tardiness"][
                            "rerata"
                        ],
                    ),
                }
                for corr in CORRELATIONS
            },
            "per_beban_x_korelasi": {
                load: {
                    corr: {
                        "EDF": marginal(
                            lambda key, load=load, corr=corr: key[0] == load
                            and key[1] == corr,
                            lambda key: cells[key]["EDF"]["weighted_tardiness"][
                                "rerata"
                            ],
                        ),
                        "Priority": marginal(
                            lambda key, load=load, corr=corr: key[0] == load
                            and key[1] == corr,
                            lambda key: cells[key]["Priority"][
                                "weighted_tardiness"
                            ]["rerata"],
                        ),
                    }
                    for corr in CORRELATIONS
                }
                for load in LOADS
            },
        },
        "catatan": (
            "Ringkasan interaksi bersifat deskriptif dari rerata sel; "
            "sel berbagi seed (CRN) sehingga tidak independen antar-sel."
        ),
    }

    # --- ablasi pada beban menengah dan tinggi ---
    ablation = {}
    for abl in ABLATIONS:
        per_cell = {}
        improvements = []
        for key in cell_keys:
            if key[0] == "rendah":
                continue
            cell_id = f"{key[0]}-{key[1]}-u{int(key[2] * 100)}"
            stats_abl = paired[key][abl]
            per_cell[cell_id] = {
                "rerata_ablasi": stats_abl["rerata_pembanding"],
                "rerata_hybrid": stats_abl["rerata_hybrid"],
                "persen_perbaikan_hybrid_vs_ablasi": stats_abl["persen_perbaikan"],
                "bootstrap_ci95_selisih": stats_abl["bootstrap_ci95_selisih"],
                "effect_size_dz": stats_abl["effect_size_dz"],
                "wilcoxon_p": stats_abl["wilcoxon_p"],
            }
            improvements.append(stats_abl["persen_perbaikan"])
        ablation[DISPLAY[abl]] = {
            "sel_beban_menengah_tinggi": per_cell,
            "rerata_persen_perbaikan_hybrid": float(np.mean(improvements)),
            "rentang_persen_perbaikan": [float(min(improvements)), float(max(improvements))],
        }

    # --- validasi jumlah baris dan identitas ablasi tanpa slack = WSPT ---
    expected_rows = 18 * HOLDOUT_N * len(POLICIES)
    validation["jumlah_baris_per_iterasi"] = len(per_iteration_rows)
    validation["jumlah_baris_diharapkan"] = expected_rows
    validation["jumlah_baris_benar"] = len(per_iteration_rows) == expected_rows
    validation["tidak_ada_mulai_sebelum_release"] = (
        validation["min_start_minus_release_jam"] >= -1e-9
    )
    validation["hybrid_tanpa_slack_identik_wspt"] = all(
        np.array_equal(
            raw[key]["HybridTanpaSlack"]["weighted_tardiness"],
            raw[key]["WSPT"]["weighted_tardiness"],
        )
        for key in cell_keys
    )
    validation["self_test_manual"] = "lulus"
    assert validation["jumlah_baris_benar"]
    assert validation["tidak_ada_mulai_sebelum_release"]
    assert validation["semua_metrik_nonnegatif"]
    assert validation["semua_tugas_selesai"]

    hybrid_best_cells = sum(
        1
        for key in cell_keys
        if cells[key]["Hybrid"]["weighted_tardiness"]["rerata"]
        <= min(
            cells[key][p]["weighted_tardiness"]["rerata"] for p in NON_HYBRID
        )
    )

    # --- tulis CSV per iterasi ---
    with open(OUT_DIR / "hasil-per-iterasi.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(per_iteration_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_iteration_rows)

    # --- tabel metrik primer ---
    with open(OUT_DIR / "tabel-metrik-primer.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "sel", "beban", "jumlah_tugas", "korelasi", "ketidakpastian",
                "kebijakan", "weighted_tardiness_rerata", "ci95_bawah",
                "ci95_atas", "sd", "proporsi_terlambat_rerata",
                "proporsi_terlambat_ci95_bawah", "proporsi_terlambat_ci95_atas",
                "proporsi_bobot_terlambat_rerata",
                "proporsi_bobot_terlambat_ci95_bawah",
                "proporsi_bobot_terlambat_ci95_atas", "pareto_non_dominated",
            ]
        )
        for key in cell_keys:
            load, corr, u = key
            cell_id = f"{load}-{corr}-u{int(u * 100)}"
            for policy in POLICIES:
                s = cells[key][policy]
                writer.writerow(
                    [
                        cell_id, load, LOADS[load], corr, u, DISPLAY[policy],
                        s["weighted_tardiness"]["rerata"],
                        s["weighted_tardiness"]["ci95"][0],
                        s["weighted_tardiness"]["ci95"][1],
                        s["weighted_tardiness"]["sd"],
                        s["proporsi_terlambat"]["rerata"],
                        s["proporsi_terlambat"]["ci95"][0],
                        s["proporsi_terlambat"]["ci95"][1],
                        s["proporsi_bobot_terlambat"]["rerata"],
                        s["proporsi_bobot_terlambat"]["ci95"][0],
                        s["proporsi_bobot_terlambat"]["ci95"][1],
                        policy in pareto[key],
                    ]
                )

    # --- tabel selisih berpasangan ---
    with open(OUT_DIR / "tabel-selisih-berpasangan.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "sel", "beban", "korelasi", "ketidakpastian", "pembanding",
                "terbaik_non_hybrid", "rerata_hybrid", "rerata_pembanding",
                "rerata_selisih_hybrid_minus_pembanding",
                "bootstrap_ci95_bawah", "bootstrap_ci95_atas",
                "persen_perbaikan", "effect_size_dz", "wilcoxon_statistik",
                "wilcoxon_p", "holm_p_keluarga_18_vs_terbaik",
                "proporsi_workload_hybrid_lebih_baik",
            ]
        )
        for key in cell_keys:
            load, corr, u = key
            cell_id = f"{load}-{corr}-u{int(u * 100)}"
            for comparator in POLICIES:
                if comparator == "Hybrid":
                    continue
                s = paired[key][comparator]
                is_best = comparator == best_non_hybrid[key]
                writer.writerow(
                    [
                        cell_id, load, corr, u, DISPLAY[comparator], is_best,
                        s["rerata_hybrid"], s["rerata_pembanding"],
                        s["rerata_selisih_hybrid_minus_pembanding"],
                        s["bootstrap_ci95_selisih"][0],
                        s["bootstrap_ci95_selisih"][1],
                        s["persen_perbaikan"], s["effect_size_dz"],
                        s["wilcoxon_statistik"], s["wilcoxon_p"],
                        s.get("holm_p", "") if is_best else "",
                        s["proporsi_workload_hybrid_lebih_baik"],
                    ]
                )

    make_figures(cells, paired_best, tuning, k_chosen)

    runtime = time.time() - started
    summary = {
        "parameter_terkunci": PARAMETERS,
        "k_terpilih": k_chosen,
        "tuning_k": tuning,
        "utilisasi_terealisasi_per_sel": realized_utilization,
        "per_sel": {
            f"{load}-{corr}-u{int(u * 100)}": {
                "beban": load,
                "jumlah_tugas": LOADS[load],
                "korelasi": corr,
                "ketidakpastian": u,
                "kebijakan": {
                    DISPLAY[p]: cells[(load, corr, u)][p] for p in POLICIES
                },
                "terbaik_non_hybrid": DISPLAY[best_non_hybrid[(load, corr, u)]],
                "pareto_non_dominated": [
                    DISPLAY[p] for p in pareto[(load, corr, u)]
                ],
            }
            for load, corr, u in cell_keys
        },
        "selisih_berpasangan_hybrid_vs": {
            f"{load}-{corr}-u{int(u * 100)}": {
                DISPLAY[comp]: paired[(load, corr, u)][comp]
                for comp in paired[(load, corr, u)]
            }
            for load, corr, u in cell_keys
        },
        "holm_keluarga_18_hybrid_vs_terbaik_non_hybrid": holm,
        "jumlah_sel_hybrid_terbaik_metrik_primer": hybrid_best_cells,
        "jumlah_sel_signifikan_setelah_holm": sum(
            1 for v in holm.values() if v["signifikan_alpha_0.05"]
        ),
        "interaksi_deskriptif": interaction,
        "ablasi_beban_menengah_tinggi": ablation,
        "validasi_sanity": validation,
        "lingkungan": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": stats.__name__ and __import__("scipy").__version__,
            "matplotlib": matplotlib.__version__,
        },
        "waktu_jalan_detik": runtime,
    }
    with open(OUT_DIR / "ringkasan-hasil.json", "w") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(f"\nSelesai dalam {runtime:.1f} detik.")
    print(f"Hybrid terbaik pada {hybrid_best_cells}/18 sel (metrik primer).")
    print(
        "Signifikan setelah Holm: "
        f"{summary['jumlah_sel_signifikan_setelah_holm']}/18 sel."
    )


if __name__ == "__main__":
    main()
