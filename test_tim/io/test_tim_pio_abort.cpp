// Cases in which TIM::pio must abort the run, one per invocation:
//   test_tim_pio_abort <case> [I/O type]
// ctest passes a case when its output holds the expected abort message. A case
// that does not abort prints "NO ABORT", which ctest counts as a failure. A
// case that cannot run here prints "SKIPPED". When TIM_ABORT_TEST_LOG is set,
// each rank writes its output to $TIM_ABORT_TEST_LOG.rank<r> instead.
// Run on 2 or more MPI ranks.

#include <mpi.h>
#include <pio.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "io/tim_pio.hpp"

namespace tp = TIM::pio;

namespace {

int rank_ = 0;
int nranks = 1;

int finish(const char* outcome, const std::string& what) {
    if (rank_ == 0) {
        std::printf("%s: %s\n", outcome, what.c_str());
        std::fflush(stdout);
    }
    MPI_Finalize();
    return outcome == std::string("SKIPPED") ? 0 : 1;
}

struct IoKind {
    const char* name;
    tp::IoType type;
    tp::FileFormat format;
    int pio_type;
};

const std::vector<IoKind> kAllKinds = {
    {"pnetcdf", tp::IoType::PnetCDF, tp::FileFormat::Cdf2, PIO_IOTYPE_PNETCDF},
    {"netcdf", tp::IoType::NetCDFSerial, tp::FileFormat::Cdf2, PIO_IOTYPE_NETCDF},
    {"netcdf4c", tp::IoType::NetCDF4Serial, tp::FileFormat::NetCDF4, PIO_IOTYPE_NETCDF4C},
    {"netcdf4p", tp::IoType::NetCDF4Parallel, tp::FileFormat::NetCDF4, PIO_IOTYPE_NETCDF4P},
};

// A file with a float variable f(i), a double variable d(time, i) holding one
// record, and a double variable q(n, i), with each compute rank holding 3
// values of i.
struct Setup {
    tp::IoSystemId io_system;
    tp::FileId file;
    tp::VarId f, d, q;
    tp::DecompId write_double, read_double;
    std::vector<std::int64_t> map;
    std::vector<int> dims{3 * nranks};

    explicit Setup(const double wait_limit_s = 300.0) {
        io_system = tp::init_io_system(MPI_COMM_WORLD, {1, 1, tp::Rearranger::Box, wait_limit_s});
        for (int n = 1; n <= 3; ++n) {
            map.push_back(3 * rank_ + n);
        }
        write_double = tp::init_decomp(io_system, tp::DataType::Double, dims, map);
        read_double = tp::init_read_decomp(io_system, tp::DataType::Double, dims, map);
        file = tp::create_file(io_system, "pio_abort_np" + std::to_string(nranks) + ".nc", tp::FileFormat::Cdf2,
                               tp::IoType::NetCDFSerial);
        const tp::DimId time = tp::define_record_dimension(file, "time");
        const tp::DimId i = tp::define_dimension(file, "i", dims[0]);
        f = tp::define_variable(file, "f", tp::DataType::Float, std::vector{i});
        d = tp::define_variable(file, "d", tp::DataType::Double, std::vector{time, i});
        q = tp::define_variable(file, "q", tp::DataType::Double, std::vector{tp::define_dimension(file, "n", 2), i});
        tp::end_define(file);
        tp::write_distributed(d, write_double, 0, std::vector<double>(3, 1.0));
    }
};

// A failed write while buffered data is flushed. The file lives in /dev/shm,
// where the limit on file size holds (on Lustre it does not).
int flush_failure(const std::string& kind_name) {
    const IoKind* kind = nullptr;
    for (const IoKind& k : kAllKinds) {
        if (kind_name == k.name) {
            kind = &k;
        }
    }
    if (kind == nullptr || PIOc_iotype_available(kind->pio_type) == 0) {
        return finish("SKIPPED", "this PIO build has no " + kind_name);
    }
    const std::string dir = "/dev/shm/tim_pio_abort_" + std::to_string(getuid());
    mkdir(dir.c_str(), 0700);
    MPI_Barrier(MPI_COMM_WORLD);
    struct stat info {};
    int usable = stat(dir.c_str(), &info) == 0 ? 1 : 0;

    const tp::IoSystemId io_system =
        tp::init_io_system(MPI_COMM_WORLD, {nranks > 1 ? 2 : 1, 1, tp::Rearranger::Box, 300.0});
    const int per_rank = 250000;  // 2 MB of doubles on each compute rank
    std::vector<std::int64_t> map;
    for (int n = 1; n <= per_rank; ++n) {
        map.push_back(static_cast<std::int64_t>(rank_) * per_rank + n);
    }
    const std::vector<int> dims{per_rank * nranks};
    const tp::DecompId decomp = tp::init_decomp(io_system, tp::DataType::Double, dims, map);
    const std::string path = dir + "/flush_" + kind_name + "_np" + std::to_string(nranks) + ".nc";
    const tp::FileId file = tp::create_file(io_system, path, kind->format, kind->type);
    const tp::VarId v =
        tp::define_variable(file, "v", tp::DataType::Double, std::vector{tp::define_dimension(file, "i", dims[0])});
    tp::end_define(file);

    // Limit files to 1 MiB, and check that the limit holds here.
    std::signal(SIGXFSZ, SIG_IGN);
    rlimit limit{};
    getrlimit(RLIMIT_FSIZE, &limit);
    limit.rlim_cur = 1 << 20;
    if (setrlimit(RLIMIT_FSIZE, &limit) != 0) {
        usable = 0;
    }
    const std::string control = dir + "/control_" + std::to_string(rank_);
    if (std::FILE* h = std::fopen(control.c_str(), "wb")) {
        const std::vector<char> zeros(4 << 20);
        if (std::fwrite(zeros.data(), 1, zeros.size(), h) == zeros.size() && std::fflush(h) == 0) {
            usable = 0;
        }
        std::fclose(h);
        std::remove(control.c_str());
    }
    MPI_Allreduce(MPI_IN_PLACE, &usable, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (usable == 0) {
        return finish("SKIPPED", "the limit on file size does not hold in " + dir);
    }

    tp::write_distributed(v, decomp, std::nullopt, std::vector<double>(per_rank, 7.0));
    tp::sync_file(file);
    tp::close_file(file);
    return finish("NO ABORT", "flush_failure " + kind_name);
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    // ctest runs the cases through run_abort_test.cmake, which prints these
    // files when the run ends. Output written to a file survives MPI_Abort,
    // while the MPI launcher may drop output that is still on its way to it.
    if (const char* log = std::getenv("TIM_ABORT_TEST_LOG")) {
        const std::string path = std::string(log) + ".rank" + std::to_string(rank_);
        if (std::freopen(path.c_str(), "w", stderr) == nullptr || dup2(fileno(stderr), STDOUT_FILENO) < 0) {
            std::printf("NO ABORT: cannot write %s\n", path.c_str());
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        std::setvbuf(stderr, nullptr, _IONBF, 0);
        std::setvbuf(stdout, nullptr, _IONBF, 0);
    }
    const std::string c = argc > 1 ? argv[1] : "";
    const int last = nranks - 1;

    if (c == "flush_failure") {
        return flush_failure(argc > 2 ? argv[2] : "");
    }
    if (c == "missing_io_type") {
        for (const IoKind& k : kAllKinds) {
            if (PIOc_iotype_available(k.pio_type) == 0) {
                const tp::IoSystemId io_system = tp::init_io_system(MPI_COMM_WORLD, {});
                tp::create_file(io_system, "pio_abort_missing.nc", k.format, k.type);
                return finish("NO ABORT", c);
            }
        }
        return finish("SKIPPED", "this PIO build has every I/O type");
    }
    if (c == "box_too_large") {
        // Each compute rank lists x entries, all for the one I/O rank, and x is
        // just over 2^28 / (nranks - 1). The indices from all compute ranks but
        // the last then reach 2 GiB. On 4 ranks each map takes about 0.7 GiB.
        if (nranks < 2) {
            return finish("SKIPPED", "the case needs two ranks or more");
        }
        const tp::IoSystemId io_system = tp::init_io_system(MPI_COMM_WORLD, {});
        const std::int64_t per_rank = (std::int64_t{1} << 28) / (nranks - 1) + 1;
        std::vector<std::int64_t> map(static_cast<std::size_t>(per_rank));
        for (std::int64_t n = 0; n < per_rank; ++n) {
            map[static_cast<std::size_t>(n)] = rank_ * per_rank + n + 1;
        }
        tp::init_decomp(io_system, tp::DataType::Double, std::vector<int>{static_cast<int>(per_rank * nranks)}, map);
        return finish("NO ABORT", c);
    }
    if (c == "fill_not_int" || c == "fill_beyond_float") {
        const tp::IoSystemId io_system = tp::init_io_system(MPI_COMM_WORLD, {});
        const tp::FileId file =
            tp::create_file(io_system, "pio_abort_" + c + ".nc", tp::FileFormat::Cdf2, tp::IoType::NetCDFSerial);
        const tp::DimId i = tp::define_dimension(file, "i", 3);
        if (c == "fill_not_int") {
            tp::define_variable(file, "v", tp::DataType::Int, std::vector{i}, -1e34);
        } else {
            tp::define_variable(file, "v", tp::DataType::Float, std::vector{i}, 1e39);
        }
        return finish("NO ABORT", c);
    }
    if (c == "repeated_write_index") {
        const tp::IoSystemId io_system = tp::init_io_system(MPI_COMM_WORLD, {});
        const std::vector<std::int64_t> map{1, 3 * rank_ + 2, 1};  // repeated on one compute rank and across them
        tp::init_decomp(io_system, tp::DataType::Double, std::vector<int>{3 * nranks}, map);
        return finish("NO ABORT", c);
    }

    const bool checked = c.rfind("collective_", 0) == 0;
    Setup s(checked ? 3.0 : 300.0);
    if (c == "wrong_type") {
        tp::write_distributed(s.f, s.write_double, std::nullopt, std::vector<double>(3, 2.0));
    } else if (c == "read_only_write") {
        tp::write_distributed(s.d, s.read_double, 0, std::vector<double>(3, 2.0));
    } else if (c == "short_buffer") {
        tp::write_distributed(s.d, s.write_double, 1, std::vector<double>(rank_ == last ? 2 : 3, 2.0));
        tp::sync_file(s.file);
    } else if (c == "record_on_fixed_dimension") {
        tp::write_distributed(s.q, s.write_double, 0, std::vector<double>(3, 2.0));
    } else if (c == "record_past_end") {
        std::vector<double> out(3);
        tp::read_distributed(s.d, s.read_double, 5, out);
    } else if (c == "region_past_end") {
        std::vector<float> out(2);
        tp::read_region(s.f, std::vector<std::int64_t>{s.dims[0] - 1}, std::vector<std::int64_t>{2}, out);
    } else if (c == "closed_file") {
        tp::close_file(s.file);
        tp::sync_file(s.file);
    } else if (c == "free_io_system_with_open_file") {
        tp::free_io_system(s.io_system);
    } else if (c == "collective_skip") {
        // The last compute rank skips the sync and waits elsewhere.
        if (rank_ == last) {
            MPI_Barrier(MPI_COMM_WORLD);
        }
        tp::sync_file(s.file);
    } else if (c == "collective_different") {
        if (rank_ == last) {
            tp::close_file(s.file);
        } else {
            tp::sync_file(s.file);
        }
    } else if (c == "collective_region_type") {
        // The same region of f, read into float on the last compute rank and
        // into double on the others.
        const std::vector<std::int64_t> start{0}, count{2};
        if (rank_ == last) {
            std::vector<float> out(2);
            tp::read_region(s.f, start, count, out);
        } else {
            std::vector<double> out(2);
            tp::read_region(s.f, start, count, out);
        }
    } else {
        return finish("NO ABORT", "unknown case '" + c + "'");
    }
    return finish("NO ABORT", c);
}
