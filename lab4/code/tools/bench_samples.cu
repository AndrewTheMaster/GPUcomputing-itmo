#include "lab4/conv.hpp"
#include "lab4/gpu.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
    std::filesystem::path csv = "results/samples.csv";
    int runs = 10;
    int warmup = 3;
    int repeats = 10;
    int threads = 256;
    bool help = false;
};

void usage()
{
    std::cout
        << "Usage: bench_samples [--csv PATH] [--runs N] [--warmup N]\n"
        << "                     [--repeats N] [--threads N]\n\n"
        << "Writes one row per individual CUDA Events sample for Direct Convolution\n"
        << "and cuDNN. Defaults: 10 runs, 3 warmups, 10 samples per run, 256 threads.\n"
        << "Default CSV: results/samples.csv.\n";
}

int integer(const std::string& value, const std::string& option, int minimum)
{
    int parsed = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size() ||
        parsed < minimum) {
        throw std::invalid_argument(option + " expects an integer >= " +
                                    std::to_string(minimum));
    }
    return parsed;
}

Options parse(int argc, char** argv)
{
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            options.help = true;
        } else if (arg == "--csv" || arg == "--runs" || arg == "--warmup" ||
                   arg == "--repeats" || arg == "--threads") {
            if (++i == argc) {
                throw std::invalid_argument("Missing value for " + arg);
            }
            const std::string value = argv[i];
            if (arg == "--csv") {
                if (value.empty()) {
                    throw std::invalid_argument("CSV path is empty");
                }
                options.csv = value;
            } else if (arg == "--runs") {
                options.runs = integer(value, arg, 1);
            } else if (arg == "--warmup") {
                options.warmup = integer(value, arg, 0);
            } else if (arg == "--repeats") {
                options.repeats = integer(value, arg, 1);
            } else {
                options.threads = integer(value, arg, 1);
            }
        } else {
            throw std::invalid_argument("Unknown option: " + arg);
        }
    }
    return options;
}

void write_row(std::ofstream& file, const lab4::ConvCase& test, const Options& options,
               int run, int repeat, const char* implementation, float sample_ms,
               float max_abs_error)
{
    const auto& s = test.shape;
    file << '"' << test.name << '"' << ',' << s.n << ',' << s.c << ',' << s.h << ','
         << s.w << ',' << s.k << ',' << s.r << ',' << s.s << ',' << s.out_h() << ','
         << s.out_w() << ',' << options.threads << ',' << options.warmup << ','
         << options.repeats << ',' << run << ',' << repeat << ','
         << implementation << ',' << sample_ms << ',' << max_abs_error << '\n';
}

void check_result(const lab4::GpuCase& gpu, const std::vector<float>& expected,
                  const std::string& name)
{
    const auto check = lab4::compare(gpu.student_result(), expected);
    if (!check.ok) {
        throw std::runtime_error("Student check failed for " + name + ": " + check.message);
    }
}

} // namespace

int main(int argc, char** argv)
{
    try {
        const Options options = parse(argc, argv);
        if (options.help) {
            usage();
            return 0;
        }

        std::cout << lab4::GpuCase::device_info() << '\n'
                  << "Runs: " << options.runs
                  << ", warmups per run: " << options.warmup
                  << ", samples per run: " << options.repeats
                  << ", threads: " << options.threads << '\n';

        if (!options.csv.parent_path().empty()) {
            std::filesystem::create_directories(options.csv.parent_path());
        }
        std::ofstream file(options.csv);
        if (!file) {
            throw std::runtime_error("Cannot open CSV: " + options.csv.string());
        }
        file << "case,n,c,h,w,k,r,s,p,q,threads,warmup,repeats,run,repeat,"
                "implementation,sample_ms,max_abs_error\n";
        file << std::setprecision(9);

        for (const auto& test : lab4::benchmark_cases()) {
            lab4::GpuCase gpu(test.shape, lab4::make_inputs(test.shape));
            gpu.reference();
            const auto expected = gpu.reference_result();
            gpu.student(options.threads);
            check_result(gpu, expected, test.name);

            for (int run = 1; run <= options.runs; ++run) {
                std::vector<float> direct;
                std::vector<float> cudnn;
                // Меняем порядок реализаций между прогонами, чтобы медленный
                // дрейф частоты/температуры не благоприятствовал одной из них.
                if (run % 2 != 0) {
                    direct = gpu.measure_student(options.threads, options.warmup,
                                                 options.repeats);
                    cudnn = gpu.measure_reference(options.warmup, options.repeats);
                } else {
                    cudnn = gpu.measure_reference(options.warmup, options.repeats);
                    direct = gpu.measure_student(options.threads, options.warmup,
                                                 options.repeats);
                }
                check_result(gpu, expected, test.name);
                const auto check = lab4::compare(gpu.student_result(), expected);
                const float error = check.max_abs_error;

                if (direct.size() != static_cast<std::size_t>(options.repeats) ||
                    cudnn.size() != static_cast<std::size_t>(options.repeats)) {
                    throw std::runtime_error("Unexpected sample count from GpuCase");
                }
                for (int i = 0; i < options.repeats; ++i) {
                    write_row(file, test, options, run, i + 1, "direct",
                              direct[static_cast<std::size_t>(i)], error);
                    write_row(file, test, options, run, i + 1, "cudnn",
                              cudnn[static_cast<std::size_t>(i)], 0.0f);
                }
                std::cout << test.name << " run " << run << '/' << options.runs << '\n';
            }
        }
        file.close();
        if (!file) {
            throw std::runtime_error("Cannot finish writing CSV: " + options.csv.string());
        }
        std::cout << "Samples written to " << options.csv.string() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "bench_samples failed: " << error.what() << '\n';
        return 1;
    }
}
