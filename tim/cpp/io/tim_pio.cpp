/**
 * @file tim_pio.cpp
 * @brief Implementation of TIM::pio: the tables of I/O systems,
 * decompositions and files, the checks made before each PIO call, and the
 * calls themselves. How failures become aborts, and how open_file() sends a
 * file's header to every compute rank, are in the internal tim_pio_errors and
 * tim_pio_broadcast files.
 */

#include "io/tim_pio.hpp"

#include <pio.h>
#include <sys/stat.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "core/tim_abort.hpp"
#include "io/tim_pio_broadcast.hpp"
#include "io/tim_pio_errors.hpp"

namespace TIM::pio {

namespace {

// Where, fail(), check() and the guards around PIO calls, from tim_pio_errors,
// and broadcast_found_file(), from tim_pio_broadcast.
using namespace detail;

// --- the tables of I/O systems, decompositions and files ------------------------------------------------------

// A table holds the records of one kind of object, such as the open files,
// and finds a record by its id. The id is the record's position in the table.
// Freeing a record empties its slot and releases its memory, and the slot is
// never used again. So an id kept after its object was freed finds an empty
// slot, and the caller gets an error rather than some other object.
// Each record is allocated on its own, so a reference to a record stays valid
// while other records are added.
template <class Record>
class Table {
  public:
    // Adds a record and returns its id.
    int add(Record record) {
        slots_.push_back(std::make_unique<Record>(std::move(record)));
        return static_cast<int>(slots_.size()) - 1;
    }
    // The record with this id, or nullptr when it was freed or never made.
    Record* find(const int id) {
        if (id < 0 || id >= static_cast<int>(slots_.size())) {
            return nullptr;
        }
        return slots_[static_cast<std::size_t>(id)].get();
    }
    // The record with this id, which the caller knows is live: for example,
    // the I/O system of a live file.
    Record& get(const int id) { return *slots_[static_cast<std::size_t>(id)]; }
    void remove(const int id) { slots_[static_cast<std::size_t>(id)].reset(); }
    // Calls f(record) for each live record.
    template <class F>
    void for_each(F f) {
        for (const auto& slot : slots_) {
            if (slot) {
                f(*slot);
            }
        }
    }
    // The number of live records for which pred(record) is true.
    template <class Pred>
    int count_if(Pred pred) const {
        int n = 0;
        for (const auto& slot : slots_) {
            n += (slot && pred(*slot)) ? 1 : 0;
        }
        return n;
    }
    // The number of live records.
    int count() const {
        return count_if([](const Record&) { return true; });
    }

  private:
    std::vector<std::unique_ptr<Record>> slots_;
};

struct IoSystemRecord {
    int pio = -1;                   // PIO's id of the I/O system.
    MPI_Comm comm = MPI_COMM_NULL;  // A copy of the communicator, for this file's own messages.
    int rank = 0;                   // This compute rank's rank in comm.
    int size = 0;                   // The number of compute ranks.
    int n_io_ranks = 1;
    Rearranger rearranger = Rearranger::Box;
    double wait_limit_s = 0.0;
    int n_files_made = 0;    // Files ever opened or created; numbers them alike on every compute rank.
    int n_decomps_made = 0;  // The same for decompositions.
};

struct DecompRecord {
    int io_system = -1;  // Index in the I/O system table.
    int pio = -1;        // PIO's id of the decomposition.
    DataType type = DataType::Other;
    bool read_only = false;
    std::vector<int> dims;
    std::int64_t map_length = 0;
    int serial = 0;  // Its number among the I/O system's decompositions.
};

// A block of a variable: start[d] to start[d] + count[d] - 1 along each
// dimension d. A scalar variable's block has no dimensions.
struct Block {
    std::vector<std::int64_t> start, count;

    // Whether the block holds no elements, because some count is 0.
    bool empty() const {
        return std::any_of(count.begin(), count.end(), [](const std::int64_t c) { return c == 0; });
    }
    // Whether the two blocks share an element.
    bool overlaps(const Block& other) const {
        for (std::size_t d = 0; d < start.size(); ++d) {
            if (start[d] + count[d] <= other.start[d] || other.start[d] + other.count[d] <= start[d]) {
                return false;
            }
        }
        return !empty() && !other.empty();
    }
    // Grows the block to the smallest one that also holds other.
    void cover(const Block& other) {
        for (std::size_t d = 0; d < start.size(); ++d) {
            const std::int64_t end = std::max(start[d] + count[d], other.start[d] + other.count[d]);
            start[d] = std::min(start[d], other.start[d]);
            count[d] = end - start[d];
        }
    }
};

struct FileRecord {
    int io_system = -1;  // Index in the I/O system table.
    int pio = -1;        // PIO's id of the file.
    std::string path;
    IoType io_type = IoType::NetCDFSerial;
    bool writable = false;
    bool define_mode = false;
    FileHeader header;
    std::vector<int> pending_decomps;  // Decompositions with writes that may not be in the file yet.
    // For each variable with writes that may not be in the file yet, the
    // smallest block that holds them all. One block per variable keeps the
    // overlap check fast however many writes there are before a sync.
    std::unordered_map<int, Block> pending_writes;
    int serial = 0;  // Its number among the I/O system's files.
};

struct AloneFileRecord {
    int pio = -1;
    std::string path;
    FileHeader header;
};

struct Tables {
    Table<IoSystemRecord> io_systems;
    Table<DecompRecord> decomps;
    Table<FileRecord> files;
    Table<AloneFileRecord> alone_files;
    // A PIO I/O system on MPI_COMM_SELF for the _alone functions. It lives from the
    // first init_io_system() on this compute rank to the last free_io_system().
    int self_io_system = -1;
    // TIM's PIO I/O systems, oldest first. PIO numbers a new I/O system by its
    // position in a list of every I/O system in the process, other PIO users'
    // included. Freeing one before a newer one would give the next new I/O system
    // a number still in use. So when a newer one exists on any compute rank of an
    // I/O system, TIM holds back PIO's free of it until MPI_Finalize: PIO frees it
    // with collective MPI calls, and MPI_Finalize is the next point that all those
    // compute ranks reach together.
    std::vector<int> pio_io_systems;
};

Tables& tables() {
    static Tables t;
    return t;
}

// --- the collective-call check -------------------------------------------------------

// The signature of a collective call, for the collective-call check: a hash
// of the operation's name and its arguments. Compute ranks that make the same
// call with the same arguments get the same signature, so a rank with a
// different signature made a different call or passed different arguments.
class Signature {
  public:
    explicit Signature(const Where& where) { add(where.op); }
    Signature& add(std::string_view s) {
        add(static_cast<std::int64_t>(s.size()));
        for (const char c : s) {
            mix(static_cast<unsigned char>(c));
        }
        return *this;
    }
    Signature& add(const std::int64_t x) {
        for (int b = 0; b < 8; ++b) {
            mix(static_cast<unsigned char>(static_cast<std::uint64_t>(x) >> (8 * b)));
        }
        return *this;
    }
    Signature& add(const std::span<const std::int64_t> xs) {
        add(static_cast<std::int64_t>(xs.size()));
        for (const std::int64_t x : xs) {
            add(x);
        }
        return *this;
    }
    std::uint64_t value() const { return value_; }

  private:
    void mix(const unsigned char byte) { value_ = (value_ ^ byte) * 0x100000001b3ULL; }  // FNV-1a
    std::uint64_t value_ = 0xcbf29ce484222325ULL;
};

// Aborts unless every compute rank of the I/O system makes this call with the same
// signature. A nonblocking allreduce of (s, ~s) with MPI_MAX gives (m, ~m)
// exactly when all s are equal. Waiting on it with a time limit turns a
// compute rank that never arrives into an abort.
void check_collective([[maybe_unused]] const IoSystemRecord& io_system, [[maybe_unused]] const Where& where,
                      [[maybe_unused]] const Signature& signature) {
#ifdef TIM_IO_CHECK_COLLECTIVE
    const std::uint64_t in[2] = {signature.value(), ~signature.value()};
    std::uint64_t out[2] = {0, 0};
    MPI_Request request = MPI_REQUEST_NULL;
    MPI_Iallreduce(in, out, 2, MPI_UINT64_T, MPI_MAX, io_system.comm, &request);
    const double start = MPI_Wtime();
    int done = 0;
    while (MPI_Test(&request, &done, MPI_STATUS_IGNORE) == MPI_SUCCESS && done == 0) {
        if (MPI_Wtime() - start > io_system.wait_limit_s) {
            char seconds[32] = {};
            std::snprintf(seconds, sizeof seconds, "%g", io_system.wait_limit_s);
            fail(where, "compute rank " + std::to_string(io_system.rank) + " waited " + seconds +
                            " s for the other compute ranks of the I/O system. A compute rank skipped this call, or is "
                            "stuck before it.");
        }
    }
    if (out[0] != ~out[1]) {
        fail(where, "compute rank " + std::to_string(io_system.rank) +
                        " is in this call, but another compute rank of the I/O system made a different call or "
                        "passed different arguments.");
    }
#endif
}

// --- conversions -----------------------------------------------------------------

int pio_io_type(const IoType t) {
    switch (t) {
        case IoType::PnetCDF:
            return PIO_IOTYPE_PNETCDF;
        case IoType::NetCDFSerial:
            return PIO_IOTYPE_NETCDF;
        case IoType::NetCDF4Serial:
            return PIO_IOTYPE_NETCDF4C;
        case IoType::NetCDF4Parallel:
            return PIO_IOTYPE_NETCDF4P;
    }
    return PIO_IOTYPE_NETCDF;
}

const char* io_type_name(const IoType t) {
    switch (t) {
        case IoType::PnetCDF:
            return "IoType::PnetCDF";
        case IoType::NetCDFSerial:
            return "IoType::NetCDFSerial";
        case IoType::NetCDF4Serial:
            return "IoType::NetCDF4Serial";
        case IoType::NetCDF4Parallel:
            return "IoType::NetCDF4Parallel";
    }
    return "an unknown IoType";
}

bool available(const IoType t) { return PIOc_iotype_available(pio_io_type(t)) != 0; }

const char* type_name(const DataType t) {
    switch (t) {
        case DataType::Int:
            return "int";
        case DataType::Float:
            return "float";
        case DataType::Double:
            return "double";
        case DataType::Other:
            break;
    }
    return "a type these functions do not read or write";
}

nc_type nc_type_of(const DataType t) {
    switch (t) {
        case DataType::Int:
            return PIO_INT;
        case DataType::Float:
            return PIO_FLOAT;
        case DataType::Double:
            return PIO_DOUBLE;
        case DataType::Other:
            break;
    }
    return NC_NAT;
}

DataType data_type_of(const nc_type t) {
    switch (t) {
        case NC_INT:
            return DataType::Int;
        case NC_FLOAT:
            return DataType::Float;
        case NC_DOUBLE:
            return DataType::Double;
        default:
            return DataType::Other;
    }
}

template <class T>
constexpr DataType data_type_of() {
    if constexpr (std::is_same_v<T, int>) {
        return DataType::Int;
    } else if constexpr (std::is_same_v<T, float>) {
        return DataType::Float;
    } else {
        static_assert(std::is_same_v<T, double>);
        return DataType::Double;
    }
}

// Whether a buffer of type `buffer` may hold the values of a variable of type
// `var`. Reading may widen float to double.
bool types_fit(const DataType var, const DataType buffer, const bool write) {
    return var == buffer || (!write && var == DataType::Float && buffer == DataType::Double);
}

std::string list(const std::vector<std::int64_t>& xs) {
    std::string s = "(";
    for (std::size_t n = 0; n < xs.size(); ++n) {
        s += (n == 0 ? "" : ", ") + std::to_string(xs[n]);
    }
    return s + ")";
}

// --- table lookups ---------------------------------------------------------------

IoSystemRecord& live_io_system(const IoSystemId id, const Where& where) {
    IoSystemRecord* record = tables().io_systems.find(id.value);
    if (record == nullptr) {
        fail(where, "I/O system " + std::to_string(id.value) + " is not live: it was freed, or never made.");
    }
    return *record;
}

DecompRecord& live_decomp(const DecompId id, const Where& where) {
    DecompRecord* record = tables().decomps.find(id.value);
    if (record == nullptr) {
        fail(where, "decomposition " + std::to_string(id.value) + " is not live: it was freed, or never made.");
    }
    return *record;
}

FileRecord& open_file_record(const FileId id, const Where& where) {
    FileRecord* record = tables().files.find(id.value);
    if (record == nullptr) {
        fail(where, "file " + std::to_string(id.value) + " is not open: it was closed, or never opened.");
    }
    return *record;
}

AloneFileRecord& open_alone_record(const AloneFileId id, const Where& where) {
    AloneFileRecord* record = tables().alone_files.find(id.value);
    if (record == nullptr) {
        fail(where, "file " + std::to_string(id.value) + " opened alone is not open: it was closed, or never opened.");
    }
    return *record;
}

const Variable& variable_of(const FileHeader& header, const int index, const Where& where) {
    if (index < 0 || index >= static_cast<int>(header.variables.size())) {
        fail(where, "the file has no variable " + std::to_string(index) + ".");
    }
    return header.variables[index];
}

// --- PIO I/O systems ---------------------------------------------------------------

// The PIO I/O system numbers k << 16 checked for reuse: far more I/O systems than one
// process holds.
constexpr int kMaxCheckedIoSystems = 64;

int make_pio_iosystem(const MPI_Comm comm, const int n_io_ranks, const int stride, const int rearranger,
                      const FlowControl& to_io_ranks, const FlowControl& from_io_ranks, const Where& where) {
    // TIM frees its PIO I/O systems from the end of PIO's list (see
    // Tables::pio_io_systems), but another user of PIO in this process may not.
    // Check that PIO did not give the new I/O system a number still in use.
    bool in_use[kMaxCheckedIoSystems + 1] = {};
    for (int k = 1; k <= kMaxCheckedIoSystems; ++k) {
        PIOc_iosystem_is_active(k << 16, &in_use[k]);
    }
    int id = -1;
    check(PIOc_Init_Intracomm(comm, n_io_ranks, stride, 0, rearranger, &id), where, "PIOc_Init_Intracomm");
    const int k = id >> 16;
    if (k >= 1 && k <= kMaxCheckedIoSystems && in_use[k]) {
        fail(where,
             "PIO gave the new I/O system the number of an I/O system still in use. Another user of PIO in this "
             "process freed an I/O system other than its newest.");
    }
    check(PIOc_set_iosystem_error_handling(id, PIO_RETURN_ERROR, nullptr), where, "PIOc_set_iosystem_error_handling");
    // Set the flow control of data sent to the I/O ranks (when writing) and
    // from them (when reading). Each decomposition copies these settings when
    // it is made, so they are set first.
    check(PIOc_set_rearr_opts(id, PIO_REARR_COMM_P2P, PIO_REARR_COMM_FC_2D_ENABLE, to_io_ranks.handshake,
                              to_io_ranks.nonblocking_send, to_io_ranks.max_pending, from_io_ranks.handshake,
                              from_io_ranks.nonblocking_send, from_io_ranks.max_pending),
          where, "PIOc_set_rearr_opts");
    tables().pio_io_systems.push_back(id);
    return id;
}

// Whether PIO holds an I/O system made after the one numbered id.
bool pio_has_newer(const int id) {
    for (int k = (id >> 16) + 1; k <= kMaxCheckedIoSystems; ++k) {
        bool active = false;
        PIOc_iosystem_is_active(k << 16, &active);
        if (active) {
            return true;
        }
    }
    return false;
}

// Free a PIO I/O system made by make_pio_iosystem() over comm, or hold it until
// MPI_Finalize (see Tables::pio_io_systems). Collective over comm, so that its
// compute ranks all decide alike.
void free_pio_iosystem(const int id, const MPI_Comm comm, const Where& where) {
    int newer = pio_has_newer(id) ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &newer, 1, MPI_INT, MPI_MAX, comm);
    if (newer == 0) {
        check(PIOc_free_iosystem(id), where, "PIOc_free_iosystem");
        std::erase(tables().pio_io_systems, id);
    }
}

// Free the held PIO I/O systems, newest first, so that compute ranks shared by
// two of them free those in the same order.
void free_held_pio_iosystems() {
    std::vector<int>& list = tables().pio_io_systems;
    while (!list.empty()) {
        check(PIOc_free_iosystem(list.back()), Where{"MPI_Finalize"}, "PIOc_free_iosystem");
        list.pop_back();
    }
}

// --- headers -----------------------------------------------------------------------

AttributeValue read_attribute(const int ncid, const int varid, const char* name, const Where& where) {
    nc_type type = NC_NAT;
    PIO_Offset len = 0;
    check(PIOc_inq_att(ncid, varid, name, &type, &len), where, "PIOc_inq_att");
    const auto n = static_cast<std::size_t>(len);
    switch (type) {
        case NC_CHAR: {
            std::string s(n, '\0');
            if (n > 0) {
                check(PIOc_get_att_text(ncid, varid, name, s.data()), where, "PIOc_get_att_text");
            }
            while (!s.empty() && s.back() == '\0') {
                s.pop_back();
            }
            return s;
        }
        case NC_BYTE:
        case NC_UBYTE:
        case NC_SHORT:
        case NC_USHORT:
        case NC_INT: {
            std::vector<int> x(n);
            if (n > 0) {
                check(PIOc_get_att_int(ncid, varid, name, x.data()), where, "PIOc_get_att_int");
            }
            return x;
        }
        case NC_FLOAT: {
            std::vector<float> x(n);
            if (n > 0) {
                check(PIOc_get_att_float(ncid, varid, name, x.data()), where, "PIOc_get_att_float");
            }
            return x;
        }
        case NC_UINT:
        case NC_INT64:
        case NC_UINT64:
        case NC_DOUBLE: {
            std::vector<double> x(n);
            if (n > 0) {
                check(PIOc_get_att_double(ncid, varid, name, x.data()), where, "PIOc_get_att_double");
            }
            return x;
        }
        default:
            return std::monostate{};
    }
}

std::vector<Attribute> read_attributes(const int ncid, const int varid, const int n_attributes, const Where& where) {
    std::vector<Attribute> attributes;
    for (int a = 0; a < n_attributes; ++a) {
        char name[PIO_MAX_NAME + 1] = {};
        check(PIOc_inq_attname(ncid, varid, a, name), where, "PIOc_inq_attname");
        attributes.push_back({name, read_attribute(ncid, varid, name, where)});
    }
    return attributes;
}

// Reads a header through the self I/O system, so it communicates with nobody.
FileHeader read_header(const int ncid, const Where& where) {
    int n_dims = 0, n_vars = 0, n_attributes = 0, unlimited = -1;
    check(PIOc_inq(ncid, &n_dims, &n_vars, &n_attributes, &unlimited), where, "PIOc_inq");
    int n_unlimited = 0;
    check(PIOc_inq_unlimdims(ncid, &n_unlimited, nullptr), where, "PIOc_inq_unlimdims");
    std::vector<int> unlimited_ids(static_cast<std::size_t>(n_unlimited));
    if (n_unlimited > 0) {
        check(PIOc_inq_unlimdims(ncid, &n_unlimited, unlimited_ids.data()), where, "PIOc_inq_unlimdims");
    }
    FileHeader header;
    for (int d = 0; d < n_dims; ++d) {
        char name[PIO_MAX_NAME + 1] = {};
        PIO_Offset length = 0;
        check(PIOc_inq_dim(ncid, d, name, &length), where, "PIOc_inq_dim");
        const bool is_record = std::find(unlimited_ids.begin(), unlimited_ids.end(), d) != unlimited_ids.end();
        header.dimensions.push_back({name, static_cast<std::int64_t>(length), is_record});
    }
    for (int v = 0; v < n_vars; ++v) {
        int n_var_dims = 0, n_var_attributes = 0;
        check(PIOc_inq_varndims(ncid, v, &n_var_dims), where, "PIOc_inq_varndims");
        check(PIOc_inq_varnatts(ncid, v, &n_var_attributes), where, "PIOc_inq_varnatts");
        char name[PIO_MAX_NAME + 1] = {};
        nc_type type = NC_NAT;
        std::vector<int> dims(static_cast<std::size_t>(n_var_dims) + 1);
        check(PIOc_inq_var(ncid, v, name, &type, nullptr, dims.data(), nullptr), where, "PIOc_inq_var");
        dims.resize(static_cast<std::size_t>(n_var_dims));
        header.variables.push_back(
            {name, data_type_of(type), std::move(dims), read_attributes(ncid, v, n_var_attributes, where)});
    }
    header.attributes = read_attributes(ncid, PIO_GLOBAL, n_attributes, where);
    return header;
}

// Whether a file exists. An error other than "no such file" counts as present,
// so that opening the file reports the error.
bool file_exists(const std::string& path) {
    struct stat info {};
    return ::stat(path.c_str(), &info) == 0 || errno != ENOENT;
}

int open_through_self(const std::string& path, const Where& where) {
    int ncid = -1;
    int io_type = PIO_IOTYPE_NETCDF;
    check(PIOc_openfile2(tables().self_io_system, &ncid, &io_type, path.c_str(), PIO_NOWRITE), where, "PIOc_openfile2");
    return ncid;
}

int abort_if_io_system_alive(MPI_Comm /*comm*/, int /*keyval*/, void* /*value*/, void* /*extra*/) {
    if (const int n = tables().io_systems.count(); n > 0) {
        TIM::abort("TIM::pio: MPI_Finalize was called while " + std::to_string(n) +
                   " I/O system(s) still alive. Free every I/O system before MPI_Finalize.");
    }
    free_held_pio_iosystems();
    return MPI_SUCCESS;
}

void register_finalize_check() {
    static bool set = false;
    if (!set) {
        int keyval = MPI_KEYVAL_INVALID;
        MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, abort_if_io_system_alive, &keyval, nullptr);
        MPI_Comm_set_attr(MPI_COMM_SELF, keyval, nullptr);
        set = true;
    }
}

int self_io_system(const Where& where) {
    if (tables().self_io_system < 0) {
        fail(where, "this compute rank has no I/O system. Call init_io_system() first.");
    }
    return tables().self_io_system;
}

// --- checks on data calls ---------------------------------------------------------

// Checks a region against a variable and a buffer, and returns its start and
// count for PIO.
std::pair<std::vector<PIO_Offset>, std::vector<PIO_Offset>> check_region(const FileHeader& header, const Variable& var,
                                                                         const Extents start, const Extents count,
                                                                         const std::size_t buffer_length,
                                                                         const DataType buffer_type,
                                                                         const std::size_t element_size,
                                                                         const bool write, const Where& where) {
    if (!types_fit(var.type, buffer_type, write)) {
        fail(where, std::string("the variable holds ") + type_name(var.type) + " values, and the buffer holds " +
                        type_name(buffer_type) + " values.");
    }
    const std::size_t n_dims = var.dims.size();
    if (start.size() != n_dims || count.size() != n_dims) {
        fail(where, "the variable has " + std::to_string(n_dims) + " dimensions, but start has " +
                        std::to_string(start.size()) + " entries and count has " + std::to_string(count.size()) + ".");
    }
    std::vector<PIO_Offset> pio_start(n_dims + 1, 0), pio_count(n_dims + 1, 1);
    std::int64_t n = 1;
    for (std::size_t d = 0; d < n_dims; ++d) {
        const Dimension& dim = header.dimensions[static_cast<std::size_t>(var.dims[d])];
        const bool may_grow = write && dim.is_record;
        if (start[d] < 0 || count[d] < 1 || (!may_grow && start[d] + count[d] > dim.length)) {
            fail(where, "the region starts at " + list({start.begin(), start.end()}) + " with count " +
                            list({count.begin(), count.end()}) + ", which does not fit dimension '" + dim.name +
                            "' of length " + std::to_string(dim.length) + ".");
        }
        pio_start[d] = start[d];
        pio_count[d] = count[d];
        n *= count[d];
    }
    if (static_cast<std::int64_t>(buffer_length) != n) {
        fail(where, "the region holds " + std::to_string(n) + " values, but the buffer has " +
                        std::to_string(buffer_length) + ".");
    }
    // PIO sends a region in one message with an int byte count.
    if (n > INT_MAX / static_cast<std::int64_t>(element_size)) {
        fail(where, "the region holds " + std::to_string(n) + " values, which is 2 GiB or more.");
    }
    return {std::move(pio_start), std::move(pio_count)};
}

// After writing up to index `end` of a variable's first dimension, grows that
// dimension when it is the record dimension.
void grow_record(FileHeader& header, const Variable& var, const std::int64_t end) {
    if (!var.dims.empty()) {
        Dimension& first = header.dimensions[static_cast<std::size_t>(var.dims[0])];
        if (first.is_record) {
            first.length = std::max(first.length, end);
        }
    }
}

int get_region(const int ncid, const int varid, const PIO_Offset* start, const PIO_Offset* count, int* out) {
    return PIOc_get_vara_int(ncid, varid, start, count, out);
}
int get_region(const int ncid, const int varid, const PIO_Offset* start, const PIO_Offset* count, float* out) {
    return PIOc_get_vara_float(ncid, varid, start, count, out);
}
int get_region(const int ncid, const int varid, const PIO_Offset* start, const PIO_Offset* count, double* out) {
    return PIOc_get_vara_double(ncid, varid, start, count, out);
}
int put_region(const int ncid, const int varid, const PIO_Offset* start, const PIO_Offset* count, const int* in) {
    return PIOc_put_vara_int(ncid, varid, start, count, in);
}
int put_region(const int ncid, const int varid, const PIO_Offset* start, const PIO_Offset* count, const float* in) {
    return PIOc_put_vara_float(ncid, varid, start, count, in);
}
int put_region(const int ncid, const int varid, const PIO_Offset* start, const PIO_Offset* count, const double* in) {
    return PIOc_put_vara_double(ncid, varid, start, count, in);
}

// Writes all buffered data of a file.
void sync(FileRecord& file, const Where& where) {
    const CurrentCall current(where);
    const int pio_iosystem = tables().io_systems.get(file.io_system).pio;
    check(with_aborting_handler(pio_iosystem, [&] { return PIOc_sync(file.pio); }), where, "PIOc_sync");
    file.pending_decomps.clear();
    file.pending_writes.clear();
}

// PIO keeps some writes in buffers, and its reads look only in the file. When
// PIO empties the buffers, the writes reach the file in an order that can
// differ from the order of the calls. So a read or write that overlaps a
// buffered write first syncs the file: reads then see earlier writes, and
// later writes win. PIO has no public call that only empties its buffers, so
// this syncs the whole file. The pending block of a variable can be larger
// than its writes, so this sometimes syncs when it need not, but it never
// misses an overlap. Every compute rank holds the same pending blocks, so the
// syncs match.
void sync_if_overlapping(FileRecord& file, const int var, const Block& block, const Where& where) {
    const auto pending = file.pending_writes.find(var);
    if (pending != file.pending_writes.end() && pending->second.overlaps(block)) {
        sync(file, where);
    }
}

// Notes a write that may stay in a buffer until the next sync.
void add_pending_write(FileRecord& file, const int var, const Block& block) {
    if (block.empty()) {
        return;
    }
    const auto [pending, added] = file.pending_writes.try_emplace(var, block);
    if (!added) {
        pending->second.cover(block);
    }
}

template <class T>
void region(const VarId id, const Extents start, const Extents count, T* data, const std::size_t length,
            const bool write) {
    const Where at_file{write ? "write_region" : "read_region"};
    FileRecord& file = open_file_record(id.file, at_file);
    const Variable& var = variable_of(file.header, id.index, at_file);
    const Where where{at_file.op, file.path, var.name};
    if (file.define_mode) {
        fail(where, "the file is in define mode. Call end_define() first.");
    }
    if (write && !file.writable) {
        fail(where, "the file is open to read only.");
    }
    auto [pio_start, pio_count] =
        check_region(file.header, var, start, count, length, data_type_of<T>(), sizeof(T), write, where);
    IoSystemRecord& io_system = tables().io_systems.get(file.io_system);
    check_collective(io_system, where,
                     Signature(where)
                         .add(file.serial)
                         .add(id.index)
                         .add(static_cast<std::int64_t>(data_type_of<T>()))
                         .add(start)
                         .add(count));
    const Block block{{start.begin(), start.end()}, {count.begin(), count.end()}};
    sync_if_overlapping(file, id.index, block, where);
    T scratch{};
    T* buffer = length > 0 ? data : &scratch;
    const CurrentCall current(where);
    if (write) {
        if (file.io_type == IoType::PnetCDF) {
            add_pending_write(file, id.index, block);  // PIO buffers region writes only with PnetCDF.
        }
        check(put_region(file.pio, id.index, pio_start.data(), pio_count.data(), buffer), where, "PIOc_put_vara");
        if (!start.empty()) {
            grow_record(file.header, var, start[0] + count[0]);
        }
    } else {
        check(get_region(file.pio, id.index, pio_start.data(), pio_count.data(), buffer), where, "PIOc_get_vara");
    }
}

template <class T>
void region_alone(const AloneVarId id, const Extents start, const Extents count, T* out, const std::size_t length) {
    const Where at_file{"read_region_alone"};
    AloneFileRecord& file = open_alone_record(id.file, at_file);
    const Variable& var = variable_of(file.header, id.index, at_file);
    const Where where{at_file.op, file.path, var.name};
    auto [pio_start, pio_count] =
        check_region(file.header, var, start, count, length, data_type_of<T>(), sizeof(T), false, where);
    T scratch{};
    check(get_region(file.pio, id.index, pio_start.data(), pio_count.data(), length > 0 ? out : &scratch), where,
          "PIOc_get_vara");
}

template <class T>
void distributed(const VarId id, const DecompId decomp_id, const std::optional<int> record, T* data,
                 const std::size_t length, const bool write) {
    const Where at_file{write ? "write_distributed" : "read_distributed"};
    FileRecord& file = open_file_record(id.file, at_file);
    const Variable& var = variable_of(file.header, id.index, at_file);
    const Where where{at_file.op, file.path, var.name};
    DecompRecord& decomp = live_decomp(decomp_id, where);
    IoSystemRecord& io_system = tables().io_systems.get(file.io_system);
    if (decomp.io_system != file.io_system) {
        fail(where, "the decomposition and the file belong to different I/O systems.");
    }
    if (file.define_mode) {
        fail(where, "the file is in define mode. Call end_define() first.");
    }
    if (write && !file.writable) {
        fail(where, "the file is open to read only.");
    }
    if (write && decomp.read_only) {
        fail(where, "the decomposition is from init_read_decomp(), which allows reading only.");
    }
    if (data_type_of<T>() != decomp.type) {
        fail(where, std::string("the buffer holds ") + type_name(data_type_of<T>()) +
                        " values, and the decomposition is for " + type_name(decomp.type) + " values.");
    }
    if (!types_fit(var.type, decomp.type, write)) {
        fail(where, std::string("the variable holds ") + type_name(var.type) +
                        " values, and the decomposition is for " + type_name(decomp.type) + " values.");
    }
    if (static_cast<std::int64_t>(length) != decomp.map_length) {
        fail(where, "the buffer of compute rank " + std::to_string(io_system.rank) + " has " + std::to_string(length) +
                        " elements, but its map has " + std::to_string(decomp.map_length) + ".");
    }

    // The variable's dimensions: the decomposition's, or the record dimension
    // followed by them. PIO keeps a record index on the variable, and buffers
    // writes of variables with and without a record dimension apart, so a
    // record on any other dimension would break later calls.
    std::vector<std::int64_t> var_lengths, decomp_lengths(decomp.dims.begin(), decomp.dims.end());
    for (const int d : var.dims) {
        var_lengths.push_back(file.header.dimensions[static_cast<std::size_t>(d)].length);
    }
    const std::size_t extra = var_lengths.size() - std::min(var_lengths.size(), decomp_lengths.size());
    const bool same_dims = var_lengths.size() >= decomp_lengths.size() && extra <= 1 &&
                           std::equal(decomp_lengths.begin(), decomp_lengths.end(), var_lengths.begin() + extra);
    const bool first_is_record =
        !var.dims.empty() && file.header.dimensions[static_cast<std::size_t>(var.dims[0])].is_record;
    if (!same_dims || first_is_record != (extra == 1)) {
        fail(where, "the variable's dimensions are " + list(var_lengths) + ", and the decomposition's are " +
                        list(decomp_lengths) +
                        ". They must be equal, or the variable must have the record dimension in front of them.");
    }
    if (extra == 1 && !record) {
        fail(where, "the variable has a record dimension, so a record is needed.");
    }
    if (extra == 0 && record) {
        fail(where, "a record was given, but the variable has the decomposition's dimensions.");
    }
    if (record && (*record < 0 || (!write && *record >= var_lengths[0]))) {
        fail(where, "record " + std::to_string(*record) + " is outside the variable's " +
                        std::to_string(var_lengths[0]) + " records.");
    }
    // PnetCDF in PIO 2.6.8 fails on 2 GiB or more on one I/O rank.
    std::int64_t n_global = 1;
    for (const int d : decomp.dims) {
        n_global *= d;
    }
    if (file.io_type == IoType::PnetCDF &&
        n_global / io_system.n_io_ranks > INT_MAX / static_cast<std::int64_t>(sizeof(T))) {
        fail(where,
             "each I/O rank would handle 2 GiB or more of this variable, which PIO cannot do with "
             "IoType::PnetCDF. Use more I/O ranks.");
    }

    check_collective(io_system, where,
                     Signature(where).add(file.serial).add(id.index).add(decomp.serial).add(record.value_or(-1)));
    Block block{std::vector<std::int64_t>(var_lengths.size(), 0), var_lengths};
    if (record) {
        block.start[0] = *record;
        block.count[0] = 1;
    }
    sync_if_overlapping(file, id.index, block, where);
    T scratch{};
    T* buffer = length > 0 ? data : &scratch;
    const CurrentCall current(where);
    if (record) {
        check(PIOc_setframe(file.pio, id.index, *record), where, "PIOc_setframe");
    }
    if (write) {
        // PIO copies the values and does not change them.
        check(PIOc_write_darray(file.pio, id.index, decomp.pio, static_cast<PIO_Offset>(length), buffer, nullptr),
              where, "PIOc_write_darray");
        if (std::find(file.pending_decomps.begin(), file.pending_decomps.end(), decomp_id.value) ==
            file.pending_decomps.end()) {
            file.pending_decomps.push_back(decomp_id.value);
        }
        add_pending_write(file, id.index, block);
        if (record) {
            grow_record(file.header, var, *record + 1);
        }
    } else {
        check(PIOc_read_darray(file.pio, id.index, decomp.pio, static_cast<PIO_Offset>(length), buffer), where,
              "PIOc_read_darray");
    }
}

// A position in the global array, as an index along each dimension.
std::string global_index(std::int64_t position, const std::vector<int>& dims) {
    std::vector<std::int64_t> index(dims.size());
    for (std::size_t d = dims.size(); d-- > 0;) {
        index[d] = position % dims[d];
        position /= dims[d];
    }
    return list(index);
}

// Aborts if two map entries, on one compute rank or on two, list the same
// position. Each compute rank checks one block of positions: the others send
// it their entries in that block, and it sorts them and looks for neighbors
// that are equal.
void check_unique(const IoSystemRecord& io_system, const std::int64_t n_global, const std::vector<int>& dims,
                  const std::span<const std::int64_t> map, const Where& where) {
    const std::int64_t block = (n_global + io_system.size - 1) / io_system.size;
    const auto owner = [block](const std::int64_t entry) { return static_cast<int>((entry - 1) / block); };
    std::vector<int> send_counts(static_cast<std::size_t>(io_system.size), 0);
    for (const std::int64_t entry : map) {
        if (entry > 0) {
            ++send_counts[static_cast<std::size_t>(owner(entry))];
        }
    }
    std::vector<int> send_starts(send_counts.size(), 0);
    for (std::size_t r = 1; r < send_counts.size(); ++r) {
        send_starts[r] = send_starts[r - 1] + send_counts[r - 1];
    }
    std::vector<std::int64_t> sent(map.size());
    std::vector<int> next = send_starts;
    for (const std::int64_t entry : map) {
        if (entry > 0) {
            sent[static_cast<std::size_t>(next[static_cast<std::size_t>(owner(entry))]++)] = entry;
        }
    }
    std::vector<int> receive_counts(send_counts.size(), 0);
    MPI_Alltoall(send_counts.data(), 1, MPI_INT, receive_counts.data(), 1, MPI_INT, io_system.comm);
    std::vector<int> receive_starts(receive_counts.size(), 0);
    std::int64_t n_received = 0;
    for (std::size_t r = 0; r < receive_counts.size(); ++r) {
        if (n_received > INT_MAX) {
            fail(where, "the maps list more than INT_MAX positions in one block, too many to check for repeats.");
        }
        receive_starts[r] = static_cast<int>(n_received);
        n_received += receive_counts[r];
    }
    std::vector<std::int64_t> received(static_cast<std::size_t>(n_received) + 1);
    MPI_Alltoallv(sent.data(), send_counts.data(), send_starts.data(), MPI_INT64_T, received.data(),
                  receive_counts.data(), receive_starts.data(), MPI_INT64_T, io_system.comm);
    received.pop_back();
    std::sort(received.begin(), received.end());
    const auto repeat = std::adjacent_find(received.begin(), received.end());
    if (repeat != received.end()) {
        fail(where, "the maps list the global element " + global_index(*repeat - 1, dims) + " (map entry " +
                        std::to_string(*repeat) + ") more than once. Only init_read_decomp() allows that.");
    }
}

DecompId make_decomp(const IoSystemId io_system_id, const DataType type, const std::span<const int> dims,
                     const std::span<const std::int64_t> map, const bool read_only, const Where& where) {
    IoSystemRecord& io_system = live_io_system(io_system_id, where);
    if (type != DataType::Float && type != DataType::Double) {
        fail(where, std::string("a decomposition is for float or double values, not ") + type_name(type) + ".");
    }
    if (dims.empty()) {
        fail(where, "a decomposition needs at least one dimension.");
    }
    std::int64_t n_global = 1;
    for (const int d : dims) {
        if (d < 1 || n_global > INT64_MAX / d) {
            fail(where, "the dimension lengths must be positive, and their product must fit in 64 bits.");
        }
        n_global *= d;
    }
    if (map.size() > static_cast<std::size_t>(INT_MAX)) {
        fail(where, "the map of compute rank " + std::to_string(io_system.rank) + " has more than INT_MAX entries.");
    }
    std::int64_t listed = 0;  // The entries other than 0.
    for (std::size_t n = 0; n < map.size(); ++n) {
        if (map[n] < 0 || map[n] > n_global) {
            fail(where, "map entry " + std::to_string(n) + " of compute rank " + std::to_string(io_system.rank) +
                            " is " + std::to_string(map[n]) + ", outside 0 to " + std::to_string(n_global) + ".");
        }
        listed += map[n] != 0 ? 1 : 0;
    }
    // PIO's box rearranger sends each I/O rank the listed entries in its block
    // of the array, in one MPI_Alltoallw whose displacements count bytes in an
    // int. An I/O rank places the indices from each compute rank after those
    // from the compute ranks before it, so PIO crashes when the indices from
    // all but the last of them reach 2 GiB. Some I/O rank receives at least
    // total / n_io_ranks entries, and the last compute rank sends it at most
    // max_listed, so the crash is certain when the difference reaches 2^28.
    // This aborts only then. PIO can crash below that bound, because it may
    // use fewer I/O ranks than asked for, with uneven blocks, and does not
    // expose them. The send displacements are int bytes too, but they count
    // only a compute rank's entries for earlier I/O ranks, which also depends
    // on the blocks, so they are not checked.
    std::vector<std::int64_t> lengths(dims.begin(), dims.end());
    check_collective(io_system, where, Signature(where).add(static_cast<std::int64_t>(type)).add(lengths));
    if (!read_only && io_system.rearranger == Rearranger::Box) {
        constexpr std::int64_t kMaxBoxIndices = INT_MAX / static_cast<std::int64_t>(sizeof(PIO_Offset));
        std::int64_t total = 0;
        std::int64_t max_listed = 0;
        MPI_Allreduce(&listed, &total, 1, MPI_INT64_T, MPI_SUM, io_system.comm);
        MPI_Allreduce(&listed, &max_listed, 1, MPI_INT64_T, MPI_MAX, io_system.comm);
        const std::int64_t per_io_rank = (total + io_system.n_io_ranks - 1) / io_system.n_io_ranks;
        if (per_io_rank - max_listed > kMaxBoxIndices) {
            fail(where, "the maps list " + std::to_string(total) + " entries, at most " + std::to_string(max_listed) +
                            " on one compute rank. With " + std::to_string(io_system.n_io_ranks) +
                            " I/O ranks, PIO's box rearranger would place indices at an offset of 2 GiB or more "
                            "in an I/O rank's receive buffer, which it cannot do. Use more I/O ranks, or "
                            "Rearranger::Subset.");
        }
    }
    if (!read_only) {
        check_unique(io_system, n_global, {dims.begin(), dims.end()}, map, where);
    }

    std::vector<PIO_Offset> pio_map(map.begin(), map.end());
    const PIO_Offset no_entries = 0;
    const PIO_Offset* map_data = pio_map.empty() ? &no_entries : pio_map.data();  // PIO rejects a null map.
    const int rearranger = read_only || io_system.rearranger == Rearranger::Subset ? PIO_REARR_SUBSET : PIO_REARR_BOX;
    int ioid = -1;
    if (read_only) {
        check(
            PIOc_InitDecomp_ReadOnly(io_system.pio, nc_type_of(type), static_cast<int>(dims.size()), dims.data(),
                                     static_cast<int>(pio_map.size()), map_data, &ioid, &rearranger, nullptr, nullptr),
            where, "PIOc_InitDecomp_ReadOnly");
    } else {
        check(PIOc_InitDecomp(io_system.pio, nc_type_of(type), static_cast<int>(dims.size()), dims.data(),
                              static_cast<int>(pio_map.size()), map_data, &ioid, &rearranger, nullptr, nullptr),
              where, "PIOc_InitDecomp");
    }
    return DecompId{tables().decomps.add({io_system_id.value,
                                          ioid,
                                          type,
                                          read_only,
                                          {dims.begin(), dims.end()},
                                          static_cast<std::int64_t>(map.size()),
                                          io_system.n_decomps_made++})};
}

FileId add_file(IoSystemRecord& io_system, const IoSystemId io_system_id, const int ncid, const std::string& path,
                const IoType io_type, const bool writable, const bool define_mode, FileHeader header) {
    return FileId{tables().files.add({io_system_id.value,
                                      ncid,
                                      path,
                                      io_type,
                                      writable,
                                      define_mode,
                                      std::move(header),
                                      {},
                                      {},
                                      io_system.n_files_made++})};
}

FileRecord& file_in_define_mode(const FileId id, const Where& where) {
    FileRecord& file = open_file_record(id, where);
    if (!file.define_mode) {
        fail({where.op, file.path}, "the file is not in define mode.");
    }
    return file;
}

void put_attribute_on(FileRecord& file, const int varid, std::vector<Attribute>& attributes, const std::string& name,
                      const AttributeValue& value, const Where& where) {
    if (std::holds_alternative<std::monostate>(value)) {
        fail(where, "attribute '" + name + "' has no value.");
    }
    Signature signature(where);
    signature.add(file.serial).add(varid).add(name).add(static_cast<std::int64_t>(value.index()));
    std::visit(
        [&signature](const auto& x) {
            if constexpr (!std::is_same_v<std::decay_t<decltype(x)>, std::monostate>) {
                signature.add(std::string_view(reinterpret_cast<const char*>(x.data()), x.size() * sizeof(x[0])));
            }
        },
        value);
    check_collective(tables().io_systems.get(file.io_system), where, signature);

    const auto length = [](const auto& x) { return static_cast<PIO_Offset>(x.size()); };
    const char* n = name.c_str();
    int rc = PIO_NOERR;
    if (const auto* s = std::get_if<std::string>(&value)) {
        rc = PIOc_put_att_text(file.pio, varid, n, length(*s), s->c_str());
    } else if (const auto* i = std::get_if<std::vector<int>>(&value)) {
        const int none = 0;
        rc = PIOc_put_att_int(file.pio, varid, n, PIO_INT, length(*i), i->empty() ? &none : i->data());
    } else if (const auto* f = std::get_if<std::vector<float>>(&value)) {
        const float none = 0;
        rc = PIOc_put_att_float(file.pio, varid, n, PIO_FLOAT, length(*f), f->empty() ? &none : f->data());
    } else if (const auto* d = std::get_if<std::vector<double>>(&value)) {
        const double none = 0;
        rc = PIOc_put_att_double(file.pio, varid, n, PIO_DOUBLE, length(*d), d->empty() ? &none : d->data());
    }
    check(rc, where, "PIOc_put_att");
    const auto same =
        std::find_if(attributes.begin(), attributes.end(), [&](const Attribute& a) { return a.name == name; });
    if (same != attributes.end()) {
        same->value = value;
    } else {
        attributes.push_back({name, value});
    }
}

}  // namespace

// --- I/O systems -------------------------------------------------------------------

IoSystemId init_io_system(const MPI_Comm comm, const IoSystemOptions& options) {
    const Where where{"init_io_system"};
    IoSystemRecord io_system;
    MPI_Comm_size(comm, &io_system.size);
    // Without a number of I/O ranks, one for every 4 compute ranks, rounded
    // down and capped at 32, with at least 1, and no more than fit at the
    // stride if one is given.
    constexpr int kComputeRanksPerIoRank = 4;
    constexpr int kMaxDefaultIoRanks = 32;
    int default_n_io_ranks = std::clamp(io_system.size / kComputeRanksPerIoRank, 1, kMaxDefaultIoRanks);
    if (options.io_rank_stride && *options.io_rank_stride >= 1) {
        default_n_io_ranks = std::min(default_n_io_ranks, (io_system.size - 1) / *options.io_rank_stride + 1);
    }
    const int n_io_ranks = options.n_io_ranks.value_or(default_n_io_ranks);
    const int stride = options.io_rank_stride.value_or(std::max(1, io_system.size / std::max(1, n_io_ranks)));
    if (n_io_ranks < 1 || stride < 1 || static_cast<std::int64_t>(n_io_ranks - 1) * stride >= io_system.size) {
        fail(where, std::to_string(n_io_ranks) + " I/O ranks with stride " + std::to_string(stride) +
                        " do not fit in " + std::to_string(io_system.size) + " compute ranks.");
    }
    for (const FlowControl* flow : {&options.to_io_ranks, &options.from_io_ranks}) {
        if (flow->max_pending < -1) {
            fail(where, "max_pending is " + std::to_string(flow->max_pending) + "; it must be -1 or more.");
        }
    }
    if (!(options.wait_limit_s > 0.0)) {
        fail(where, "wait_limit_s must be positive.");
    }
    MPI_Comm_dup(comm, &io_system.comm);
    MPI_Comm_rank(io_system.comm, &io_system.rank);
    io_system.n_io_ranks = n_io_ranks;
    io_system.rearranger = options.rearranger;
    io_system.wait_limit_s = options.wait_limit_s;
    Signature signature(where);
    signature.add(n_io_ranks).add(stride).add(static_cast<std::int64_t>(options.rearranger));
    for (const FlowControl* flow : {&options.to_io_ranks, &options.from_io_ranks}) {
        signature.add(flow->max_pending).add(flow->handshake ? 1 : 0).add(flow->nonblocking_send ? 1 : 0);
    }
    check_collective(io_system, where, signature);
    register_finalize_check();
    Tables& t = tables();
    if (t.io_systems.count() == 0) {
        t.self_io_system = make_pio_iosystem(MPI_COMM_SELF, 1, 1, PIO_REARR_BOX, {}, {}, where);
    }
    io_system.pio = make_pio_iosystem(io_system.comm, n_io_ranks, stride,
                                      options.rearranger == Rearranger::Subset ? PIO_REARR_SUBSET : PIO_REARR_BOX,
                                      options.to_io_ranks, options.from_io_ranks, where);
    return IoSystemId{t.io_systems.add(io_system)};
}

void free_io_system(const IoSystemId id) {
    const Where where{"free_io_system"};
    IoSystemRecord& io_system = live_io_system(id, where);
    check_collective(io_system, where, Signature(where));
    Tables& t = tables();
    const int n_files = t.files.count_if([&](const FileRecord& f) { return f.io_system == id.value; });
    const int n_decomps = t.decomps.count_if([&](const DecompRecord& d) { return d.io_system == id.value; });
    if (n_files > 0 || n_decomps > 0) {
        fail(where, std::to_string(n_files) + " files and " + std::to_string(n_decomps) +
                        " decompositions of the I/O system are still open. Close and free them first.");
    }
    if (t.io_systems.count() == 1 && t.alone_files.count() > 0) {
        fail(where, "a file opened alone is still open on this compute rank. Close it before the last I/O system.");
    }
    free_pio_iosystem(io_system.pio, io_system.comm, where);
    MPI_Comm_free(&io_system.comm);
    t.io_systems.remove(id.value);
    if (t.io_systems.count() == 0) {
        free_pio_iosystem(t.self_io_system, MPI_COMM_SELF, where);
        t.self_io_system = -1;
    }
}

// --- decompositions ----------------------------------------------------------------

DecompId init_decomp(const IoSystemId io_system, const DataType type, const std::span<const int> dims,
                     const std::span<const std::int64_t> map) {
    return make_decomp(io_system, type, dims, map, false, Where{"init_decomp"});
}

DecompId init_read_decomp(const IoSystemId io_system, const DataType type, const std::span<const int> dims,
                          const std::span<const std::int64_t> map) {
    return make_decomp(io_system, type, dims, map, true, Where{"init_read_decomp"});
}

void free_decomp(const DecompId id) {
    const Where where{"free_decomp"};
    DecompRecord& decomp = live_decomp(id, where);
    IoSystemRecord& io_system = tables().io_systems.get(decomp.io_system);
    check_collective(io_system, where, Signature(where).add(decomp.serial));
    // PIO drops buffered writes whose decomposition is freed. Every compute
    // rank of the I/O system holds the same files in the same order, so the syncs
    // match.
    tables().files.for_each([&](FileRecord& file) {
        if (std::find(file.pending_decomps.begin(), file.pending_decomps.end(), id.value) !=
            file.pending_decomps.end()) {
            sync(file, Where{where.op, file.path});
        }
    });
    check(PIOc_freedecomp(io_system.pio, decomp.pio), where, "PIOc_freedecomp");
    tables().decomps.remove(id.value);
}

// --- files ---------------------------------------------------------------------------

std::optional<FileId> open_file(const IoSystemId io_system_id, const std::string& path, const Access access,
                                const std::optional<IoType> io_type) {
    const Where where{"open_file", path};
    IoSystemRecord& io_system = live_io_system(io_system_id, where);
    check_collective(io_system, where,
                     Signature(where)
                         .add(path)
                         .add(static_cast<std::int64_t>(access))
                         .add(io_type ? static_cast<std::int64_t>(*io_type) : -1));

    // The first I/O rank (compute rank 0) reads the header alone and sends it
    // to the other compute ranks, with the file's format, or the news that
    // there is no file.
    std::optional<FoundFile> found;
    if (io_system.rank == 0 && file_exists(path)) {
        const int ncid = open_through_self(path, where);
        found.emplace();
        check(PIOc_inq_format(ncid, &found->format), where, "PIOc_inq_format");
        found->header = read_header(ncid, where);
        check(PIOc_closefile(ncid), where, "PIOc_closefile");
    }
    found = broadcast_found_file(io_system.comm, found, where);
    if (!found) {
        return std::nullopt;
    }
    const int format = found->format;

    const bool netcdf4 = format == NC_FORMAT_NETCDF4 || format == NC_FORMAT_NETCDF4_CLASSIC;
    const IoType parallel = netcdf4 ? IoType::NetCDF4Parallel : IoType::PnetCDF;
    const IoType type = io_type.value_or(available(parallel) ? parallel : IoType::NetCDFSerial);
    if (!available(type)) {
        fail(where, std::string("this PIO build has no ") + io_type_name(type) + ".");
    }
    if ((type == IoType::PnetCDF && netcdf4) ||
        ((type == IoType::NetCDF4Serial || type == IoType::NetCDF4Parallel) && !netcdf4)) {
        fail(where,
             std::string(io_type_name(type)) + " cannot open a file of netCDF format " + std::to_string(format) + ".");
    }
    int ncid = -1;
    int pio_type = pio_io_type(type);
    {
        const CurrentCall current(where);
        const MpiIoHandlerScope handler;
        // PIOc_openfile2 takes the type as given; PIOc_openfile would retry with serial netCDF.
        check(PIOc_openfile2(io_system.pio, &ncid, &pio_type, path.c_str(),
                             access == Access::Write ? PIO_WRITE : PIO_NOWRITE),
              where, "PIOc_openfile2");
    }
    return add_file(io_system, io_system_id, ncid, path, type, access == Access::Write, false,
                    std::move(found->header));
}

FileId create_file(const IoSystemId io_system_id, const std::string& path, const FileFormat format,
                   const std::optional<IoType> io_type) {
    const Where where{"create_file", path};
    IoSystemRecord& io_system = live_io_system(io_system_id, where);
    check_collective(io_system, where,
                     Signature(where)
                         .add(path)
                         .add(static_cast<std::int64_t>(format))
                         .add(io_type ? static_cast<std::int64_t>(*io_type) : -1));
    const bool netcdf4 = format == FileFormat::NetCDF4;
    const IoType parallel = netcdf4 ? IoType::NetCDF4Parallel : IoType::PnetCDF;
    const IoType serial = netcdf4 ? IoType::NetCDF4Serial : IoType::NetCDFSerial;
    const IoType type = io_type.value_or(available(parallel) ? parallel : serial);
    if (!available(type)) {
        fail(where, std::string("this PIO build has no ") + io_type_name(type) + ".");
    }
    if (type != parallel && type != serial) {
        fail(where, std::string(io_type_name(type)) +
                        (netcdf4 ? " cannot write netCDF-4 files." : " cannot write classic netCDF files."));
    }
    const int mode = PIO_CLOBBER | (format == FileFormat::Cdf2   ? PIO_64BIT_OFFSET
                                    : format == FileFormat::Cdf5 ? PIO_64BIT_DATA
                                                                 : 0);
    int ncid = -1;
    int pio_type = pio_io_type(type);
    {
        const CurrentCall current(where);
        const MpiIoHandlerScope handler;
        check(PIOc_createfile(io_system.pio, &ncid, &pio_type, path.c_str(), mode), where, "PIOc_createfile");
    }
    return add_file(io_system, io_system_id, ncid, path, type, true, true, FileHeader{});
}

void end_define(const FileId id) {
    FileRecord& file = file_in_define_mode(id, Where{"end_define"});
    const Where where{"end_define", file.path};
    check_collective(tables().io_systems.get(file.io_system), where, Signature(where).add(file.serial));
    const CurrentCall current(where);
    check(PIOc_enddef(file.pio), where, "PIOc_enddef");
    file.define_mode = false;
}

void sync_file(const FileId id) {
    FileRecord& file = open_file_record(id, Where{"sync_file"});
    const Where where{"sync_file", file.path};
    if (file.define_mode) {
        fail(where, "the file is in define mode. Call end_define() first.");
    }
    check_collective(tables().io_systems.get(file.io_system), where, Signature(where).add(file.serial));
    sync(file, where);
}

void close_file(const FileId id) {
    FileRecord& file = open_file_record(id, Where{"close_file"});
    const Where where{"close_file", file.path};
    IoSystemRecord& io_system = tables().io_systems.get(file.io_system);
    check_collective(io_system, where, Signature(where).add(file.serial));
    {
        const CurrentCall current(where);
        check(with_aborting_handler(io_system.pio, [&] { return PIOc_closefile(file.pio); }), where, "PIOc_closefile");
    }
    tables().files.remove(id.value);
}

const FileHeader& header(const FileId id) { return open_file_record(id, Where{"header"}).header; }

std::optional<DimId> find_dimension(const FileId id, const std::string& name) {
    const auto& dims = open_file_record(id, Where{"find_dimension"}).header.dimensions;
    for (std::size_t d = 0; d < dims.size(); ++d) {
        if (dims[d].name == name) {
            return DimId{id, static_cast<int>(d)};
        }
    }
    return std::nullopt;
}

std::optional<VarId> find_variable(const FileId id, const std::string& name) {
    const auto& vars = open_file_record(id, Where{"find_variable"}).header.variables;
    for (std::size_t v = 0; v < vars.size(); ++v) {
        if (vars[v].name == name) {
            return VarId{id, static_cast<int>(v)};
        }
    }
    return std::nullopt;
}

// --- definitions -------------------------------------------------------------------

namespace {

DimId add_dimension(const FileId id, const std::string& name, const std::int64_t length, const Where& at_file) {
    FileRecord& file = file_in_define_mode(id, at_file);
    const Where where{at_file.op, file.path};
    const bool is_record = length == 0;
    if (is_record && std::any_of(file.header.dimensions.begin(), file.header.dimensions.end(),
                                 [](const Dimension& d) { return d.is_record; })) {
        fail(where, "the file already has a record dimension.");
    }
    check_collective(tables().io_systems.get(file.io_system), where,
                     Signature(where).add(file.serial).add(name).add(length));
    int dimid = -1;
    check(PIOc_def_dim(file.pio, name.c_str(), is_record ? PIO_UNLIMITED : length, &dimid), where, "PIOc_def_dim");
    if (dimid != static_cast<int>(file.header.dimensions.size())) {
        fail(where, "PIO numbered the new dimension " + std::to_string(dimid) + " instead of " +
                        std::to_string(file.header.dimensions.size()) + ".");
    }
    file.header.dimensions.push_back({name, length, is_record});
    return DimId{id, dimid};
}

}  // namespace

DimId define_dimension(const FileId file, const std::string& name, const std::int64_t length) {
    const Where where{"define_dimension"};
    if (length < 1) {
        fail(where, "dimension '" + name + "' has length " + std::to_string(length) + "; lengths must be positive.");
    }
    return add_dimension(file, name, length, where);
}

DimId define_record_dimension(const FileId file, const std::string& name) {
    return add_dimension(file, name, 0, Where{"define_record_dimension"});
}

VarId define_variable(const FileId id, const std::string& name, const DataType type, const std::span<const DimId> dims,
                      const std::optional<double> fill) {
    FileRecord& file = file_in_define_mode(id, Where{"define_variable"});
    const Where where{"define_variable", file.path, name};
    if (nc_type_of(type) == NC_NAT) {
        fail(where, "a variable holds int, float or double values.");
    }
    if (fill) {
        char text[32];
        std::snprintf(text, sizeof text, "%g", *fill);
        // Converting a double outside the range of int to int is undefined,
        // and a fraction would be cut off.
        if (type == DataType::Int && !(*fill >= INT_MIN && *fill <= INT_MAX && *fill == std::trunc(*fill))) {
            fail(where, std::string("the fill value ") + text + " is not a whole number in the range of int.");
        }
        // A finite double beyond the range of float would become infinity.
        if (type == DataType::Float && std::isfinite(*fill) && std::abs(*fill) > std::numeric_limits<float>::max()) {
            fail(where, std::string("the fill value ") + text + " is beyond the range of float.");
        }
    }
    std::vector<int> dimids;
    for (std::size_t d = 0; d < dims.size(); ++d) {
        if (dims[d].file != id || dims[d].index < 0 ||
            dims[d].index >= static_cast<int>(file.header.dimensions.size())) {
            fail(where, "dimension " + std::to_string(d) + " is not a dimension of this file.");
        }
        if (d > 0 && file.header.dimensions[static_cast<std::size_t>(dims[d].index)].is_record) {
            fail(where, "only the first dimension may be the record dimension.");
        }
        dimids.push_back(dims[d].index);
    }
    std::vector<std::int64_t> ids(dimids.begin(), dimids.end());
    check_collective(tables().io_systems.get(file.io_system), where,
                     Signature(where)
                         .add(file.serial)
                         .add(name)
                         .add(static_cast<std::int64_t>(type))
                         .add(ids)
                         .add(fill ? std::bit_cast<std::int64_t>(*fill) : -1));
    int varid = -1;
    check(PIOc_def_var(file.pio, name.c_str(), nc_type_of(type), static_cast<int>(dimids.size()),
                       dimids.empty() ? nullptr : dimids.data(), &varid),
          where, "PIOc_def_var");
    if (varid != static_cast<int>(file.header.variables.size())) {
        fail(where, "PIO numbered the new variable " + std::to_string(varid) + " instead of " +
                        std::to_string(file.header.variables.size()) + ".");
    }
    file.header.variables.push_back({name, type, dimids, {}});
    Variable& var = file.header.variables.back();
    if (fill) {
        // PIO fills the positions that no map lists with the _FillValue attribute.
        int rc = PIO_NOERR;
        switch (type) {
            case DataType::Int: {
                const int value = static_cast<int>(*fill);
                rc = PIOc_put_att_int(file.pio, varid, "_FillValue", PIO_INT, 1, &value);
                var.attributes.push_back({"_FillValue", std::vector<int>{value}});
                break;
            }
            case DataType::Float: {
                const float value = static_cast<float>(*fill);
                rc = PIOc_put_att_float(file.pio, varid, "_FillValue", PIO_FLOAT, 1, &value);
                var.attributes.push_back({"_FillValue", std::vector<float>{value}});
                break;
            }
            default: {
                rc = PIOc_put_att_double(file.pio, varid, "_FillValue", PIO_DOUBLE, 1, &*fill);
                var.attributes.push_back({"_FillValue", std::vector<double>{*fill}});
                break;
            }
        }
        check(rc, where, "PIOc_put_att");
    }
    return VarId{id, varid};
}

void put_attribute(const FileId id, const std::string& name, const AttributeValue& value) {
    FileRecord& file = file_in_define_mode(id, Where{"put_attribute"});
    put_attribute_on(file, PIO_GLOBAL, file.header.attributes, name, value, Where{"put_attribute", file.path});
}

void put_attribute(const VarId id, const std::string& name, const AttributeValue& value) {
    FileRecord& file = file_in_define_mode(id.file, Where{"put_attribute"});
    variable_of(file.header, id.index, Where{"put_attribute", file.path});
    Variable& var = file.header.variables[static_cast<std::size_t>(id.index)];
    put_attribute_on(file, id.index, var.attributes, name, value, Where{"put_attribute", file.path, var.name});
}

// --- distributed data --------------------------------------------------------------

void read_distributed(const VarId var, const DecompId decomp, const std::optional<int> record,
                      const std::span<float> out) {
    distributed(var, decomp, record, out.data(), out.size(), false);
}

void read_distributed(const VarId var, const DecompId decomp, const std::optional<int> record,
                      const std::span<double> out) {
    distributed(var, decomp, record, out.data(), out.size(), false);
}

void write_distributed(const VarId var, const DecompId decomp, const std::optional<int> record,
                       const std::span<const float> in) {
    distributed(var, decomp, record, const_cast<float*>(in.data()), in.size(), true);
}

void write_distributed(const VarId var, const DecompId decomp, const std::optional<int> record,
                       const std::span<const double> in) {
    distributed(var, decomp, record, const_cast<double*>(in.data()), in.size(), true);
}

// --- regions -------------------------------------------------------------------------

void read_region(const VarId var, const Extents start, const Extents count, const std::span<int> out) {
    region(var, start, count, out.data(), out.size(), false);
}
void read_region(const VarId var, const Extents start, const Extents count, const std::span<float> out) {
    region(var, start, count, out.data(), out.size(), false);
}
void read_region(const VarId var, const Extents start, const Extents count, const std::span<double> out) {
    region(var, start, count, out.data(), out.size(), false);
}
void write_region(const VarId var, const Extents start, const Extents count, const std::span<const int> in) {
    region(var, start, count, const_cast<int*>(in.data()), in.size(), true);
}
void write_region(const VarId var, const Extents start, const Extents count, const std::span<const float> in) {
    region(var, start, count, const_cast<float*>(in.data()), in.size(), true);
}
void write_region(const VarId var, const Extents start, const Extents count, const std::span<const double> in) {
    region(var, start, count, const_cast<double*>(in.data()), in.size(), true);
}

// --- one compute rank alone ----------------------------------------------------------

std::optional<AloneFileId> open_file_alone(const std::string& path) {
    const Where where{"open_file_alone", path};
    self_io_system(where);
    if (!file_exists(path)) {
        return std::nullopt;
    }
    const int ncid = open_through_self(path, where);
    return AloneFileId{tables().alone_files.add({ncid, path, read_header(ncid, where)})};
}

void close_file_alone(const AloneFileId id) {
    AloneFileRecord& file = open_alone_record(id, Where{"close_file_alone"});
    check(PIOc_closefile(file.pio), Where{"close_file_alone", file.path}, "PIOc_closefile");
    tables().alone_files.remove(id.value);
}

const FileHeader& header(const AloneFileId id) { return open_alone_record(id, Where{"header"}).header; }

std::optional<AloneVarId> find_variable(const AloneFileId id, const std::string& name) {
    const auto& vars = open_alone_record(id, Where{"find_variable"}).header.variables;
    for (std::size_t v = 0; v < vars.size(); ++v) {
        if (vars[v].name == name) {
            return AloneVarId{id, static_cast<int>(v)};
        }
    }
    return std::nullopt;
}

void read_region_alone(const AloneVarId var, const Extents start, const Extents count, const std::span<int> out) {
    region_alone(var, start, count, out.data(), out.size());
}
void read_region_alone(const AloneVarId var, const Extents start, const Extents count, const std::span<float> out) {
    region_alone(var, start, count, out.data(), out.size());
}
void read_region_alone(const AloneVarId var, const Extents start, const Extents count, const std::span<double> out) {
    region_alone(var, start, count, out.data(), out.size());
}

}  // namespace TIM::pio
