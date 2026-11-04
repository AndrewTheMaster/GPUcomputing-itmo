#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Извлечь ресурсы ядер из отчёта ptxas и статистику PTX для отчёта ЛР3."""
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = HERE / "registers.log"
PTX = HERE / "code" / "student.ptx"


def parse_ptxas(text):
    entries = []
    current = None
    for line in text.splitlines():
        m = re.search(r"Compiling entry function '([^']+)' for '([^']+)'", line)
        if m:
            current = {"kernel": m.group(1), "target": m.group(2),
                       "registers": None, "smem": None, "spill_stores": 0,
                       "spill_loads": 0, "stack": 0}
            entries.append(current)
            continue
        if current is None:
            continue
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m:
            current["stack"] = int(m.group(1))
            current["spill_stores"] = int(m.group(2))
            current["spill_loads"] = int(m.group(3))
            continue
        m = re.search(r"Used (\d+) registers", line)
        if m:
            current["registers"] = int(m.group(1))
            smem = re.search(r"(\d+) bytes smem", line)
            current["smem"] = int(smem.group(1)) if smem else 0
    return [e for e in entries if e["registers"] is not None]


def demangle(name):
    # nvcc emits Itanium names; restore the interesting template parameters.
    nums = re.findall(r"Li(\d+)E", name)
    if "gemm_registers_kernel" in name and len(nums) >= 3:
        return f"gemm_registers_kernel<{nums[0]},{nums[1]},{nums[2]}>"
    for base in ("gemm_naive_kernel", "gemm_tiled_kernel"):
        if base in name and nums:
            return f"{base}<{nums[0]}>"
    return name


def ptx_stats(path):
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    ops = Counter()
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("//") or not line:
            continue
        m = re.match(r"([a-z][\w.]*)\s", line)
        if m:
            op = m.group(1)
            if op.startswith(("ld.global", "ld.shared", "st.shared", "st.global",
                              "fma.rn", "mul.f32", "add.f32", "bar.sync")):
                ops[op] += 1
    return dict(sorted(ops.items()))


if __name__ == "__main__":
    entries = parse_ptxas(LOG.read_text(encoding="utf-8", errors="replace")) if LOG.exists() else []
    for e in entries:
        e["short"] = demangle(e["kernel"])
    # matmul.h is compiled by several targets; keep one record per specialization.
    unique = {}
    for e in entries:
        if e["short"].startswith("gemm_"):
            unique.setdefault(e["short"], e)
    entries = list(unique.values())
    result = {"ptxas": entries, "ptx_ops": ptx_stats(PTX)}
    out = HERE / "resources.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(entries)} kernels -> {out}")
    for e in entries:
        print(f'{e["short"]:45s} regs={e["registers"]:3d} smem={e["smem"]:5d} '
              f'spill={e["spill_stores"]}/{e["spill_loads"]}')
    print("PTX ops:", result["ptx_ops"])
