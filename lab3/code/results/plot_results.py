#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Графики для отчёта ЛР3 по данным core/summary.csv и registers_grid_summary.csv."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)


def load(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fnum(row, key):
    value = row[key]
    return float(value) if value not in ("", None) else None


def find(rows, impl, n, tile=None, rm=None, rn=None):
    for r in rows:
        if r["implementation"] != impl or int(r["n"]) != n:
            continue
        if tile is not None and int(r["tile"]) != tile:
            continue
        if rm is not None and int(r["reg_m"]) != rm:
            continue
        if rn is not None and int(r["reg_n"]) != rn:
            continue
        return r
    return None


core = load(HERE / "core" / "summary.csv")
grid_path = HERE / "registers_grid_summary.csv"
grid = load(grid_path) if grid_path.exists() else []
sizes = sorted({int(r["n"]) for r in core})

# Лучшая конфигурация каждой реализации по медиане на каждом размере.
best = {}
for n in sizes:
    for impl in ("cpu", "cublas", "naive", "tiled", "registers"):
        rows = [r for r in core if r["implementation"] == impl and int(r["n"]) == n]
        if rows:
            best[(impl, n)] = min(rows, key=lambda r: fnum(r, "median_ms"))

series = [
    ("cpu", "CPU BLAS (OpenBLAS, 1 поток)"),
    ("cublas", "cuBLAS (FP32 pedantic)"),
    ("naive", "Naive"),
    ("tiled", "Tiled / shared memory"),
    ("registers", "Register blocking 2×2"),
]

# ---- Рисунок 1: время от размера матрицы ----
fig, ax = plt.subplots(figsize=(8, 5))
for impl, label in series:
    xs, ys = [], []
    for n in sizes:
        r = best.get((impl, n))
        if r:
            xs.append(n)
            ys.append(fnum(r, "median_ms"))
    ax.plot(xs, ys, marker="o", label=label)
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel("Размер матрицы N (M = N = K)")
ax.set_ylabel("Медиана времени, мс")
ax.set_title("Время GEMM от размера матрицы (медиана, 10 повторов)")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "time_vs_n.png", dpi=150)
plt.close(fig)

# ---- Рисунок 2: производительность от размера матрицы ----
fig, ax = plt.subplots(figsize=(8, 5))
for impl, label in series:
    xs, ys = [], []
    for n in sizes:
        r = best.get((impl, n))
        if r:
            xs.append(n)
            ys.append(fnum(r, "median_gflops"))
    ax.plot(xs, ys, marker="o", label=label)
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel("Размер матрицы N (M = N = K)")
ax.set_ylabel("Производительность, GFLOP/s")
ax.set_title("Производительность GEMM от размера матрицы")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "gflops_vs_n.png", dpi=150)
plt.close(fig)

# ---- Рисунок 3: влияние tile ----
tiles = (8, 16, 32)
focus = [n for n in (512, 1024) if n in sizes]
fig, axes = plt.subplots(1, len(focus), figsize=(10, 4.2), sharey=False)
if len(focus) == 1:
    axes = [axes]
for ax, n in zip(axes, focus):
    for impl, label, marker in (("tiled", "Tiled", "o"),
                                ("registers", "Registers 2×2", "s")):
        ys = []
        for t in tiles:
            r = find(core, impl, n, tile=t, rm=2 if impl == "registers" else None,
                     rn=2 if impl == "registers" else None)
            ys.append(fnum(r, "median_ms") if r else None)
        ax.plot(tiles, ys, marker=marker, label=label)
    ax.set_xticks(tiles)
    ax.set_xlabel("Размер tile T")
    ax.set_ylabel("Медиана времени, мс")
    ax.set_title(f"N = {n}")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
fig.suptitle("Влияние размера tile на время GEMM")
fig.tight_layout()
fig.savefig(OUT / "tile_effect.png", dpi=150)
plt.close(fig)

# ---- Рисунок 4: влияние регистрового блока ----
if grid:
    configs = [(1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (2, 4),
               (4, 1), (4, 2), (4, 4)]
    labels = [f"{a}×{b}" for a, b in configs]
    gsizes = sorted({int(r["n"]) for r in grid})
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.8 / max(len(gsizes), 1)
    for k, n in enumerate(gsizes):
        vals = []
        for a, b in configs:
            r = find(grid, "registers", n, tile=16, rm=a, rn=b)
            vals.append(fnum(r, "median_gflops") if r else 0.0)
        xs = [i + (k - (len(gsizes) - 1) / 2) * width for i in range(len(configs))]
        ax.bar(xs, vals, width=width, label=f"N = {n}")
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Размер результата на поток reg_m × reg_n (tile = 16)")
    ax.set_ylabel("Производительность, GFLOP/s")
    ax.set_title("Влияние register blocking")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "register_effect.png", dpi=150)
    plt.close(fig)

# ---- Рисунок 5: ускорение относительно naive ----
fig, ax = plt.subplots(figsize=(8, 5))
for impl, label, marker in (("tiled", "Tiled / Naive", "o"),
                            ("registers", "Registers / Naive", "s")):
    xs, ys = [], []
    for n in sizes:
        a = best.get(("naive", n))
        b = best.get((impl, n))
        if a and b:
            xs.append(n)
            ys.append(fnum(a, "median_ms") / fnum(b, "median_ms"))
    ax.plot(xs, ys, marker=marker, label=label)
ax.set_xscale("log", base=2)
ax.set_xlabel("Размер матрицы N (M = N = K)")
ax.set_ylabel("Ускорение относительно лучшей naive, раз")
ax.set_title("Ускорение tiled и register blocking относительно naive")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "speedup_vs_naive.png", dpi=150)
plt.close(fig)

print("Графики сохранены в", OUT)
