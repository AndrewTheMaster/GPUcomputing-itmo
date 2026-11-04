#!/usr/bin/env bash
# Полная серия ЛР3: эталоны, этапы 1-3, исследование tile/register tile,
# прямоугольные матрицы и beta != 0. Все результаты складываются в lab3/results.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${1:-$ROOT/NVIDIA/build/bench/bench_matmul}"
RES="$ROOT/results"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

[[ -x "$BIN" ]] || { echo "Build bench_matmul first: $BIN" >&2; exit 2; }
mkdir -p "$RES"
{
  date -Is
  uname -a
  lscpu
  echo '=== memory ==='
  free -h
  echo '=== nvidia-smi ==='
  nvidia-smi
  echo '=== nvcc ==='
  nvcc --version
  echo '=== cmake ==='
  cmake --version
  echo '=== g++ ==='
  g++ --version
  g++-14 --version
  echo '=== blas ==='
  rpm -q openblas openblas-devel
} > "$RES/environment.txt" 2>&1

# Отдельные CSV этой серии создаются заново; каталог core не перезаписывается.
rm -f "$RES/references.csv" "$RES/naive.csv" "$RES/tiled.csv" \
      "$RES/registers_grid.csv" "$RES/registers_grid_summary.csv" \
      "$RES/rect_beta.csv" "$RES/rect_beta_summary.csv" "$RES/summary.csv"

echo '[1/7] references 256'
"$BIN" --impl references --m 256 --n 256 --k 256 --csv "$RES/references.csv"

echo '[2/7] naive 512'
"$BIN" --impl cpu,cublas,naive --m 512 --n 512 --k 512 --tile 16 \
  --warmup 3 --repeats 10 --csv "$RES/naive.csv"

echo '[3/7] tile study 512'
for t in 8 16 32; do
  "$BIN" --impl cpu,cublas,naive,tiled --m 512 --n 512 --k 512 \
    --tile "$t" --warmup 3 --repeats 10 --csv "$RES/tiled.csv"
done

echo '[4/7] core series 256/512/1024/2048'
if [[ -e "$RES/core" ]]; then
  echo "results/core already exists, refusing to overwrite" >&2
  exit 3
fi
bash "$ROOT/scripts/run_experiments.sh" core "$BIN" "$RES/core"

echo '[5/7] register-tile grid, tile=16, 512 and 1024'
: > "$RES/registers_grid.csv"
for n in 512 1024; do
  for rm in 1 2 4; do
    for rn in 1 2 4; do
      "$BIN" --impl registers --m "$n" --n "$n" --k "$n" --tile 16 \
        --reg-m "$rm" --reg-n "$rn" --warmup 3 --repeats 10 \
        --csv "$RES/registers_grid.csv"
    done
  done
done
python3 "$ROOT/scripts/summarize.py" "$RES/registers_grid.csv" \
  --output "$RES/registers_grid_summary.csv"

echo '[6/7] rectangular and beta != 0'
"$BIN" --impl cpu,cublas,naive,tiled,registers --m 1024 --n 768 --k 512 \
  --alpha 1.25 --beta -0.5 --tile 16 --reg-m 2 --reg-n 2 \
  --warmup 3 --repeats 10 --csv "$RES/rect_beta.csv"
python3 "$ROOT/scripts/summarize.py" "$RES/rect_beta.csv" \
  --output "$RES/rect_beta_summary.csv"

echo '[7/7] summary of core series'
python3 "$ROOT/scripts/summarize.py" "$RES/core/raw.csv" \
  --output "$RES/summary.csv"
python3 "$ROOT/scripts/plot_results.py" "$RES/core/summary.csv" \
  --out "$RES/core/plots"
python3 "$ROOT/results/plot_results.py"
echo 'Done.'
