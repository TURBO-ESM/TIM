// Tests of TIM::pio against PIO, for every I/O type this PIO build has.
// They run on any number of MPI ranks.

#include <gtest/gtest.h>
#include <mpi.h>
#include <pio.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "io/tim_pio.hpp"

namespace tp = TIM::pio;

namespace {

using Extent = std::vector<std::int64_t>;

int my_rank() {
    int r = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
    return r;
}

int n_ranks() {
    int n = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &n);
    return n;
}

// An I/O type, with a file format it can write.
struct Kind {
    tp::IoType type;
    tp::FileFormat format;
    int pio_type;
    std::string name;
};

// The I/O types of this PIO build. Serial netCDF is always there.
std::vector<Kind> kinds() {
    const std::vector<Kind> all = {
        {tp::IoType::PnetCDF, tp::FileFormat::Cdf5, PIO_IOTYPE_PNETCDF, "pnetcdf"},
        {tp::IoType::NetCDFSerial, tp::FileFormat::Cdf2, PIO_IOTYPE_NETCDF, "netcdf"},
        {tp::IoType::NetCDF4Serial, tp::FileFormat::NetCDF4, PIO_IOTYPE_NETCDF4C, "netcdf4c"},
        {tp::IoType::NetCDF4Parallel, tp::FileFormat::NetCDF4, PIO_IOTYPE_NETCDF4P, "netcdf4p"},
    };
    std::vector<Kind> found;
    std::copy_if(all.begin(), all.end(), std::back_inserter(found),
                 [](const Kind& k) { return PIOc_iotype_available(k.pio_type) != 0; });
    return found;
}

// A file name of its own for each test, tag and rank count, since ctest runs
// tests side by side in one directory.
std::string path_for(const std::string& tag) {
    return std::string("pio_") + ::testing::UnitTest::GetInstance()->current_test_info()->name() + "_" + tag + "_np" +
           std::to_string(n_ranks()) + ".nc";
}

tp::IoSystemId make_io_system(const MPI_Comm comm = MPI_COMM_WORLD, const tp::Rearranger r = tp::Rearranger::Box) {
    int n = 0;
    MPI_Comm_size(comm, &n);
    return tp::init_io_system(comm, {.n_io_ranks = std::min(n, 2), .io_rank_stride = 1, .rearranger = r});
}

// The distributed test array: nk levels of nj rows of ni points. The first w
// compute ranks hold rows, and with two or more compute ranks the last holds
// nothing. Compute rank r writes rows r + w and r. No compute rank writes the
// last row, so it holds the fill value.
struct Layout {
    int nk = 2;
    int ni = 4;
    int w = std::max(n_ranks() - 1, 1);
    int nj = 2 * w + 1;

    std::vector<int> dims() const { return {nk, nj, ni}; }
    std::int64_t entry(const int k, const int j, const int i) const {
        return (static_cast<std::int64_t>(k) * nj + j) * ni + i + 1;
    }
    bool in_last_row(const std::int64_t entry) const { return (entry - 1) / ni % nj == nj - 1; }
    void add_row(std::vector<std::int64_t>& map, const int k, const int j) const {
        for (int i = 0; i < ni; ++i) {
            map.push_back(entry(k, j, i));
        }
    }
    // Row r + w, a skipped entry, then row r: not increasing, and dropping
    // right after the 0.
    std::vector<std::int64_t> write_map() const {
        std::vector<std::int64_t> map;
        for (int k = 0; k < nk && my_rank() < w; ++k) {
            add_row(map, k, my_rank() + w);
            map.push_back(0);
            add_row(map, k, my_rank());
        }
        return map;
    }
    // Row r, a skipped entry, (k, r, 0) a second time, the next compute
    // rank's row r + 1, and the last row, which every compute rank reads.
    std::vector<std::int64_t> read_map() const {
        std::vector<std::int64_t> map;
        for (int k = 0; k < nk && my_rank() < w; ++k) {
            add_row(map, k, my_rank());
            map.push_back(0);
            map.push_back(entry(k, my_rank(), 0));
            add_row(map, k, (my_rank() + 1) % w);
            add_row(map, k, nj - 1);
        }
        return map;
    }
};

double value(const std::int64_t entry, const int record) { return static_cast<double>(entry) + 100.0 * record; }

template <class T>
std::vector<T> values_for(const std::vector<std::int64_t>& map, const int record) {
    std::vector<T> x;
    for (const std::int64_t e : map) {
        x.push_back(e == 0 ? T(-1) : static_cast<T>(value(e, record)));
    }
    return x;
}

constexpr double kUntouched = -5.0;

// Checks what a read through `map` returned: the last row holds `fill`. The
// elements whose map entry is 0 hold unspecified values.
template <class T>
void expect_read(const Layout& layout, const std::vector<std::int64_t>& map, const std::vector<T>& got,
                 const int record, const T fill) {
    ASSERT_EQ(got.size(), map.size());
    for (std::size_t n = 0; n < map.size(); ++n) {
        if (map[n] != 0) {
            const T want = layout.in_last_row(map[n]) ? fill : static_cast<T>(value(map[n], record));
            ASSERT_EQ(got[n], want) << "map entry " << n << " = " << map[n] << ", record " << record;
        }
    }
}

void expect_same_attributes(const std::vector<tp::Attribute>& a, const std::vector<tp::Attribute>& b) {
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t n = 0; n < a.size(); ++n) {
        EXPECT_EQ(a[n].name, b[n].name);
        EXPECT_TRUE(a[n].value == b[n].value) << "attribute " << a[n].name;
    }
}

void expect_same_header(const tp::FileHeader& a, const tp::FileHeader& b) {
    ASSERT_EQ(a.dimensions.size(), b.dimensions.size());
    for (std::size_t d = 0; d < a.dimensions.size(); ++d) {
        EXPECT_EQ(a.dimensions[d].name, b.dimensions[d].name);
        EXPECT_EQ(a.dimensions[d].length, b.dimensions[d].length) << a.dimensions[d].name;
        EXPECT_EQ(a.dimensions[d].is_record, b.dimensions[d].is_record) << a.dimensions[d].name;
    }
    ASSERT_EQ(a.variables.size(), b.variables.size());
    for (std::size_t v = 0; v < a.variables.size(); ++v) {
        EXPECT_EQ(a.variables[v].name, b.variables[v].name);
        EXPECT_EQ(a.variables[v].type, b.variables[v].type) << a.variables[v].name;
        EXPECT_EQ(a.variables[v].dims, b.variables[v].dims) << a.variables[v].name;
        expect_same_attributes(a.variables[v].attributes, b.variables[v].attributes);
    }
    expect_same_attributes(a.attributes, b.attributes);
}

}  // namespace

// Every map case the staggered reads depend on, in one pass: a read map that
// repeats an index on one compute rank and across compute ranks, maps that are
// not increasing, a 0 followed by a smaller entry, a vertical dimension, a
// record dimension, float and double data, holes filled with _FillValue or
// the default fill value, a compute rank that holds nothing, a float variable
// read into double, and both rearrangers for the write decomposition.
TEST(Pio, DistributedRoundTripCoversEveryMapCase) {
    const Layout layout;
    const std::vector<int> dims = layout.dims();
    const std::vector<std::int64_t> wmap = layout.write_map();
    const std::vector<std::int64_t> rmap = layout.read_map();
    ASSERT_FALSE(kinds().empty());
    for (const Kind& kind : kinds()) {
        for (const tp::Rearranger rearranger : {tp::Rearranger::Box, tp::Rearranger::Subset}) {
            const std::string tag = kind.name + (rearranger == tp::Rearranger::Box ? "_box" : "_subset");
            SCOPED_TRACE(tag);
            const tp::IoSystemId io_system = make_io_system(MPI_COMM_WORLD, rearranger);
            const tp::DecompId write_double = tp::init_decomp(io_system, tp::DataType::Double, dims, wmap);
            const tp::DecompId write_float = tp::init_decomp(io_system, tp::DataType::Float, dims, wmap);
            const tp::DecompId read_double = tp::init_read_decomp(io_system, tp::DataType::Double, dims, rmap);
            const tp::DecompId read_float = tp::init_read_decomp(io_system, tp::DataType::Float, dims, rmap);

            const std::string path = path_for(tag);
            const tp::FileId out = tp::create_file(io_system, path, kind.format, kind.type);
            const tp::DimId time = tp::define_record_dimension(out, "time");
            const tp::DimId k = tp::define_dimension(out, "k", layout.nk);
            const tp::DimId j = tp::define_dimension(out, "j", layout.nj);
            const tp::DimId i = tp::define_dimension(out, "i", layout.ni);
            const std::vector<tp::DimId> by_record{time, k, j, i}, by_level{k, j, i};
            const tp::VarId d = tp::define_variable(out, "d", tp::DataType::Double, by_record, -9.0);
            const tp::VarId f = tp::define_variable(out, "f", tp::DataType::Float, by_level, -7.0);
            const tp::VarId g = tp::define_variable(out, "g", tp::DataType::Float, by_level);
            tp::end_define(out);
            for (const int record : {0, 1}) {
                tp::write_distributed(d, write_double, record, values_for<double>(wmap, record));
            }
            tp::write_distributed(f, write_float, std::nullopt, values_for<float>(wmap, 0));
            tp::write_distributed(g, write_float, std::nullopt, values_for<float>(wmap, 0));
            EXPECT_EQ(tp::header(out).dimensions[0].length, 2);
            tp::close_file(out);

            const std::optional<tp::FileId> in = tp::open_file(io_system, path, tp::Access::Read, kind.type);
            ASSERT_TRUE(in);
            EXPECT_EQ(tp::header(*in).dimensions[0].length, 2);
            for (const int record : {0, 1}) {
                std::vector<double> got(rmap.size(), kUntouched);
                tp::read_distributed(*tp::find_variable(*in, "d"), read_double, record, got);
                expect_read(layout, rmap, got, record, -9.0);
            }
            std::vector<float> got_float(rmap.size(), kUntouched);
            tp::read_distributed(*tp::find_variable(*in, "f"), read_float, std::nullopt, got_float);
            expect_read(layout, rmap, got_float, 0, -7.0f);
            std::vector<double> got_double(rmap.size(), kUntouched);
            tp::read_distributed(*tp::find_variable(*in, "f"), read_double, std::nullopt, got_double);
            expect_read(layout, rmap, got_double, 0, -7.0);
            std::vector<float> got_default(rmap.size(), kUntouched);
            tp::read_distributed(*tp::find_variable(*in, "g"), read_float, std::nullopt, got_default);
            expect_read(layout, rmap, got_default, 0, NC_FILL_FLOAT);
            tp::close_file(*in);

            for (const tp::DecompId decomp : {write_double, write_float, read_double, read_float}) {
                tp::free_decomp(decomp);
            }
            tp::free_io_system(io_system);
        }
    }
}

// PIO buffers distributed writes and loses them if their decomposition is
// freed first. free_decomp() syncs the file first.
TEST(Pio, FreeingADecompositionKeepsItsBufferedWrites) {
    const Layout layout;
    const std::vector<int> dims = layout.dims();
    const std::vector<std::int64_t> wmap = layout.write_map();
    for (const Kind& kind : kinds()) {
        SCOPED_TRACE(kind.name);
        const tp::IoSystemId io_system = make_io_system();
        const std::string path = path_for(kind.name);
        const tp::DecompId write = tp::init_decomp(io_system, tp::DataType::Double, dims, wmap);
        const tp::FileId out = tp::create_file(io_system, path, kind.format, kind.type);
        const std::vector<tp::DimId> by_level{tp::define_dimension(out, "k", layout.nk),
                                              tp::define_dimension(out, "j", layout.nj),
                                              tp::define_dimension(out, "i", layout.ni)};
        const tp::VarId v = tp::define_variable(out, "v", tp::DataType::Double, by_level, -9.0);
        tp::end_define(out);
        tp::write_distributed(v, write, std::nullopt, values_for<double>(wmap, 0));
        tp::free_decomp(write);
        tp::close_file(out);

        const tp::DecompId read = tp::init_decomp(io_system, tp::DataType::Double, dims, wmap);
        const std::optional<tp::FileId> in = tp::open_file(io_system, path, tp::Access::Read, kind.type);
        ASSERT_TRUE(in);
        std::vector<double> got(wmap.size(), kUntouched);
        tp::read_distributed(*tp::find_variable(*in, "v"), read, std::nullopt, got);
        expect_read(layout, wmap, got, 0, -9.0);
        tp::close_file(*in);
        tp::free_decomp(read);
        tp::free_io_system(io_system);
    }
}

// Within one open file, reads see the buffered writes before them, and of two
// overlapping writes the later one wins. Many records are written before the
// first sync. The file keeps, for each variable, one block that holds all of
// its buffered writes, so a read of an early record and a write into the gap
// between two earlier writes must still find the overlap.
TEST(Pio, ReadsAndOverlappingWritesInOneOpenFile) {
    const Layout layout;
    const std::vector<int> dims = layout.dims();
    const std::vector<std::int64_t> wmap = layout.write_map();
    constexpr int kRecords = 20;
    for (const Kind& kind : kinds()) {
        SCOPED_TRACE(kind.name);
        const tp::IoSystemId io_system = make_io_system();
        const tp::DecompId decomp = tp::init_decomp(io_system, tp::DataType::Double, dims, wmap);
        const tp::FileId file = tp::create_file(io_system, path_for(kind.name), kind.format, kind.type);
        const std::vector<tp::DimId> by_record{
            tp::define_record_dimension(file, "time"), tp::define_dimension(file, "k", layout.nk),
            tp::define_dimension(file, "j", layout.nj), tp::define_dimension(file, "i", layout.ni)};
        const tp::VarId v = tp::define_variable(file, "v", tp::DataType::Double, by_record, -9.0);
        const tp::VarId g =
            tp::define_variable(file, "g", tp::DataType::Double, std::vector{tp::define_dimension(file, "x", 9)});
        tp::end_define(file);
        const auto expect_record = [&](const int record, const int written_as) {
            std::vector<double> got(wmap.size(), kUntouched);
            tp::read_distributed(v, decomp, record, got);
            expect_read(layout, wmap, got, written_as, -9.0);
        };

        for (int record = 0; record < kRecords; ++record) {
            tp::write_distributed(v, decomp, record, values_for<double>(wmap, record));
        }
        // Row 0 of level 0 of record 0, still buffered, written over by a
        // region, and then half of it again.
        const int ni = layout.ni;
        tp::write_region(v, Extent{0, 0, 0, 0}, Extent{1, 1, 1, ni}, std::vector<double>(ni, 99.0));
        tp::write_region(v, Extent{0, 0, 0, 0}, Extent{1, 1, 1, ni / 2}, std::vector<double>(ni / 2, 98.0));
        std::vector<double> all(static_cast<std::size_t>(layout.nk * layout.nj * ni));
        tp::read_region(v, Extent{0, 0, 0, 0}, Extent{1, layout.nk, layout.nj, ni}, all);
        for (int n = 0; n < static_cast<int>(all.size()); ++n) {
            double want = layout.in_last_row(n + 1) ? -9.0 : value(n + 1, 0);
            if (n < ni) {
                want = 2 * n < ni ? 98.0 : 99.0;
            }
            ASSERT_EQ(all[static_cast<std::size_t>(n)], want) << "element " << n;
        }
        expect_record(3, 3);
        // Record 3 again, with the values of record 7, after a later record.
        tp::write_distributed(v, decomp, kRecords, values_for<double>(wmap, kRecords));
        tp::write_distributed(v, decomp, 3, values_for<double>(wmap, 7));
        expect_record(3, 7);
        expect_record(kRecords, kRecords);

        // Two regions with a gap between them, then the gap.
        tp::write_region(g, Extent{0}, Extent{3}, std::vector<double>(3, 1.0));
        tp::write_region(g, Extent{6}, Extent{3}, std::vector<double>(3, 3.0));
        tp::write_region(g, Extent{3}, Extent{3}, std::vector<double>(3, 2.0));
        std::vector<double> got_g(9);
        tp::read_region(g, Extent{0}, Extent{9}, got_g);
        EXPECT_EQ(got_g, (std::vector<double>{1, 1, 1, 2, 2, 2, 3, 3, 3}));
        tp::close_file(file);
        tp::free_decomp(decomp);
        tp::free_io_system(io_system);
    }
}

// Regions of int, float and double variables, a scalar, records added by a
// region write, a part of a variable, and a float variable read into double.
TEST(Pio, RegionsRoundTrip) {
    for (const Kind& kind : kinds()) {
        SCOPED_TRACE(kind.name);
        const tp::IoSystemId io_system = make_io_system();
        const std::string path = path_for(kind.name);
        const tp::FileId out = tp::create_file(io_system, path, kind.format, kind.type);
        const tp::DimId time = tp::define_record_dimension(out, "time");
        const tp::DimId j = tp::define_dimension(out, "j", 3);
        const tp::DimId i = tp::define_dimension(out, "i", 4);
        const tp::VarId n = tp::define_variable(out, "n", tp::DataType::Int, std::vector{i});
        const tp::VarId a = tp::define_variable(out, "a", tp::DataType::Float, std::vector{j, i});
        const tp::VarId r = tp::define_variable(out, "r", tp::DataType::Double, std::vector{time, i});
        const tp::VarId s = tp::define_variable(out, "s", tp::DataType::Double, std::vector<tp::DimId>{});
        tp::end_define(out);
        tp::write_region(n, Extent{0}, Extent{4}, std::vector<int>{1, 2, 3, 4});
        std::vector<float> a_values(12);
        for (int x = 0; x < 12; ++x) {
            a_values[x] = static_cast<float>(x);
        }
        tp::write_region(a, Extent{0, 0}, Extent{3, 4}, a_values);
        tp::write_region(a, Extent{1, 1}, Extent{2, 2}, std::vector<float>{-1, -2, -3, -4});
        a_values[5] = -1;   // (1, 1)
        a_values[6] = -2;   // (1, 2)
        a_values[9] = -3;   // (2, 1)
        a_values[10] = -4;  // (2, 2)
        for (int record = 0; record < 3; ++record) {
            tp::write_region(r, Extent{record, 0}, Extent{1, 4}, std::vector<double>(4, 10.0 * record));
        }
        EXPECT_EQ(tp::header(out).dimensions[0].length, 3);
        tp::write_region(s, Extent{}, Extent{}, std::vector<double>{3.5});
        tp::close_file(out);

        const std::optional<tp::FileId> in = tp::open_file(io_system, path, tp::Access::Read, kind.type);
        ASSERT_TRUE(in);
        std::vector<int> got_n(4);
        tp::read_region(*tp::find_variable(*in, "n"), Extent{0}, Extent{4}, got_n);
        EXPECT_EQ(got_n, (std::vector<int>{1, 2, 3, 4}));
        std::vector<float> got_a(12);
        tp::read_region(*tp::find_variable(*in, "a"), Extent{0, 0}, Extent{3, 4}, got_a);
        EXPECT_EQ(got_a, a_values);
        std::vector<double> got_part(2);
        tp::read_region(*tp::find_variable(*in, "a"), Extent{2, 2}, Extent{1, 2}, got_part);
        EXPECT_EQ(got_part, (std::vector<double>{a_values[10], a_values[11]}));
        std::vector<double> got_r(8);
        tp::read_region(*tp::find_variable(*in, "r"), Extent{1, 0}, Extent{2, 4}, got_r);
        EXPECT_EQ(got_r, (std::vector<double>{10, 10, 10, 10, 20, 20, 20, 20}));
        std::vector<double> got_s(1);
        tp::read_region(*tp::find_variable(*in, "s"), Extent{}, Extent{}, got_s);
        EXPECT_EQ(got_s[0], 3.5);
        tp::close_file(*in);
        tp::free_io_system(io_system);
    }
}

// The header read at open equals the one built while defining, with
// attributes of every type, empty ones included, after the file is reopened to
// add a record. Compute rank 0 reads the header and sends it to the other
// compute ranks, so this also tests that broadcast. A missing file, dimension
// or variable gives an empty optional.
TEST(Pio, HeaderSurvivesReopening) {
    for (const Kind& kind : kinds()) {
        SCOPED_TRACE(kind.name);
        const tp::IoSystemId io_system = make_io_system();
        const std::string path = path_for(kind.name);
        const tp::FileId out = tp::create_file(io_system, path, kind.format, kind.type);
        const tp::DimId x = tp::define_dimension(out, "x", 5);
        const tp::DimId time = tp::define_record_dimension(out, "time");
        const tp::VarId v = tp::define_variable(out, "v", tp::DataType::Double, std::vector{time, x}, 1e20);
        tp::put_attribute(v, "units", std::string("m s-1"));
        tp::put_attribute(v, "flags", std::vector<int>{1, 2, 3});
        tp::put_attribute(v, "range", std::vector<float>{-1.5f, 1.5f});
        tp::put_attribute(v, "scale", std::vector<double>{0.5});
        tp::put_attribute(out, "title", std::string("pio test"));
        tp::put_attribute(out, "version", std::vector<int>{7});
        tp::put_attribute(out, "empty_text", std::string());
        tp::put_attribute(v, "empty_ints", std::vector<int>{});
        tp::define_variable(out, "scalar", tp::DataType::Int, std::vector<tp::DimId>{});
        tp::end_define(out);
        tp::write_region(v, Extent{0, 0}, Extent{1, 5}, std::vector<double>(5, 1.0));
        tp::FileHeader written = tp::header(out);
        tp::close_file(out);

        // Without an I/O type, open_file() picks one for the file's format.
        const std::optional<tp::FileId> append = tp::open_file(io_system, path, tp::Access::Write);
        ASSERT_TRUE(append);
        expect_same_header(tp::header(*append), written);
        tp::write_region(*tp::find_variable(*append, "v"), Extent{1, 0}, Extent{1, 5}, std::vector<double>(5, 2.0));
        tp::close_file(*append);

        const std::optional<tp::FileId> in = tp::open_file(io_system, path, tp::Access::Read, kind.type);
        ASSERT_TRUE(in);
        written.dimensions[1].length = 2;
        expect_same_header(tp::header(*in), written);
        EXPECT_EQ(tp::find_dimension(*in, "time"), (tp::DimId{*in, 1}));
        EXPECT_EQ(tp::find_variable(*in, "v"), (tp::VarId{*in, 0}));
        EXPECT_FALSE(tp::find_dimension(*in, "y"));
        EXPECT_FALSE(tp::find_variable(*in, "w"));
        std::vector<double> got(10);
        tp::read_region(*tp::find_variable(*in, "v"), Extent{0, 0}, Extent{2, 5}, got);
        EXPECT_EQ(got, (std::vector<double>{1, 1, 1, 1, 1, 2, 2, 2, 2, 2}));
        tp::close_file(*in);
        EXPECT_FALSE(tp::open_file(io_system, path + ".missing", tp::Access::Read));
        tp::free_io_system(io_system);
    }
}

// Each compute rank in turn reads a file alone while the others wait, and
// keeps it open across a collective open and read of the same file.
TEST(Pio, OneComputeRankReadsAlone) {
    for (const Kind& kind : kinds()) {
        SCOPED_TRACE(kind.name);
        const tp::IoSystemId io_system = make_io_system();
        const std::string path = path_for(kind.name);
        const tp::FileId out = tp::create_file(io_system, path, kind.format, kind.type);
        const std::vector<tp::DimId> grid{tp::define_dimension(out, "j", 2), tp::define_dimension(out, "i", 3)};
        const tp::VarId lon = tp::define_variable(out, "lon", tp::DataType::Double, grid);
        const tp::VarId lat = tp::define_variable(out, "lat", tp::DataType::Float, grid);
        const tp::VarId nx = tp::define_variable(out, "nx", tp::DataType::Int, std::vector<tp::DimId>{});
        tp::put_attribute(lon, "units", std::string("degrees_east"));
        tp::end_define(out);
        tp::write_region(lon, Extent{0, 0}, Extent{2, 3}, std::vector<double>{0, 1, 2, 3, 4, 5});
        tp::write_region(lat, Extent{0, 0}, Extent{2, 3}, std::vector<float>{6, 7, 8, 9, 10, 11});
        tp::write_region(nx, Extent{}, Extent{}, std::vector<int>{3});
        const tp::FileHeader written = tp::header(out);
        tp::close_file(out);

        for (int r = 0; r < n_ranks(); ++r) {
            std::optional<tp::AloneFileId> alone;
            if (my_rank() == r) {
                EXPECT_FALSE(tp::open_file_alone(path + ".missing"));
                alone = tp::open_file_alone(path);
                ASSERT_TRUE(alone);
                expect_same_header(tp::header(*alone), written);
                EXPECT_FALSE(tp::find_variable(*alone, "missing"));
                std::vector<double> got_lon(3), got_lat(2);
                std::vector<int> got_nx(1);
                tp::read_region_alone(*tp::find_variable(*alone, "lon"), Extent{1, 0}, Extent{1, 3}, got_lon);
                tp::read_region_alone(*tp::find_variable(*alone, "lat"), Extent{0, 1}, Extent{2, 1}, got_lat);
                tp::read_region_alone(*tp::find_variable(*alone, "nx"), Extent{}, Extent{}, got_nx);
                EXPECT_EQ(got_lon, (std::vector<double>{3, 4, 5}));
                EXPECT_EQ(got_lat, (std::vector<double>{7, 10}));
                EXPECT_EQ(got_nx[0], 3);
            }
            const std::optional<tp::FileId> in = tp::open_file(io_system, path, tp::Access::Read, kind.type);
            ASSERT_TRUE(in);
            std::vector<double> got(6);
            tp::read_region(*tp::find_variable(*in, "lon"), Extent{0, 0}, Extent{2, 3}, got);
            EXPECT_EQ(got, (std::vector<double>{0, 1, 2, 3, 4, 5}));
            tp::close_file(*in);
            if (alone) {
                tp::close_file_alone(*alone);
            }
            MPI_Barrier(MPI_COMM_WORLD);
        }
        tp::free_io_system(io_system);
    }
}

// I/O systems on the halves of the communicator coexist with one on all of it,
// and a new I/O system works after every I/O system was freed.
TEST(Pio, IoSystemsCoexistAndComeBack) {
    MPI_Comm half = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, my_rank() % 2, my_rank(), &half);
    for (int round = 0; round < 2; ++round) {
        const auto path_of = [round](const int half_number) {
            return path_for("half" + std::to_string(half_number) + "_" + std::to_string(round));
        };
        const tp::IoSystemId all = make_io_system();
        const tp::IoSystemId mine = make_io_system(half);
        const tp::FileId out =
            tp::create_file(mine, path_of(my_rank() % 2), tp::FileFormat::Cdf2, tp::IoType::NetCDFSerial);
        const tp::VarId v = tp::define_variable(out, "v", tp::DataType::Int, std::vector<tp::DimId>{});
        tp::end_define(out);
        tp::write_region(v, Extent{}, Extent{}, std::vector<int>{my_rank() % 2 + 10 * round});
        tp::close_file(out);
        MPI_Barrier(MPI_COMM_WORLD);
        for (int h = 0; h < std::min(n_ranks(), 2); ++h) {
            const std::optional<tp::FileId> in =
                tp::open_file(all, path_of(h), tp::Access::Read, tp::IoType::NetCDFSerial);
            ASSERT_TRUE(in);
            std::vector<int> got(1);
            tp::read_region(*tp::find_variable(*in, "v"), Extent{}, Extent{}, got);
            tp::close_file(*in);
            EXPECT_EQ(got[0], h + 10 * round);
        }
        tp::free_io_system(mine);
        tp::free_io_system(all);
    }
    MPI_Comm_free(&half);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    MPI_Init(&argc, &argv);
    const int result = RUN_ALL_TESTS();
    MPI_Finalize();
    return result;
}
