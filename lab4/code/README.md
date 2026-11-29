# ЛР4. Двумерная свёртка на GPU

[Отчёт](../report.md) · [PDF](../report.pdf) · [Реализация](student/direct_conv.cu) · [Основной замер](results/timings.csv)

Один CUDA-поток вычисляет один выходной элемент. Результат сравнивается с cuDNN IMPLICIT_GEMM в режиме FP32 на четырёх формах из задания.

## Сборка и проверки

Запускайте команды из каталога `lab4/code`. Нужны CMake 3.24+, CUDA Toolkit, совместимые cuDNN и компилятор, GoogleTest. Если cuDNN обнаруживается автоматически, уберите аргумент `-DCUDNN_ROOT`. Для GTX 860M из отчёта используется архитектура 50, CUDA 12.9, cuDNN 8.9.7 и g++-14. Точная команда для этой машины приведена в отчёте.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=native -DCUDNN_ROOT="$CUDNN_ROOT"
cmake --build build -j4
./build/device_info
ctest --test-dir build --output-on-failure
./build/bench_conv --warmup 3 --repeats 10 --threads 256 \
  --csv results/timings_new.csv
```

В результате записываются медианы в миллисекундах и отношение времени Direct к cuDNN. Путь `timings_new.csv` сохраняет опубликованные данные.

Проверка общих функций без CUDA и cuDNN:

```bash
cmake -S . -B build-host -DLAB4_CPU_ONLY=ON
cmake --build build-host -j4
ctest --test-dir build-host --output-on-failure
```
