#pragma once
/**
 * @file tim_pio.hpp
 * @brief The functions through which TIM reads and writes netCDF files with
 * PIO. No other TIM library source calls PIO directly.
 */

#include <mpi.h>

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

/// @brief The functions through which TIM reads and writes netCDF files with
/// PIO (ParallelIO).
///
/// Terms used here:
/// - **I/O rank**: one of the compute ranks that PIO picks to read and write
///   files. The other compute ranks send their data to the I/O ranks before a
///   write, and receive it from them after a read.
/// - **I/O system**: a group of compute ranks that open files together, with
///   one or more of them chosen as I/O ranks. init_io_system() makes one from
///   an MPI communicator, and IoSystemOptions says how many I/O ranks there
///   are and which ones. Every decomposition and every file belongs to one
///   I/O system, except a file that one compute rank opens alone with
///   open_file_alone().
/// - **decomposition**: a description of how a global array is split among the
///   compute ranks of an I/O system. For each compute rank, it lists the
///   elements of the global array that the rank's buffer holds. That list is
///   the rank's **map**.
/// - **record**: one index along a variable's first dimension, such as one
///   time level, when it is read or written on its own. The decomposition
///   then describes the variable without that first dimension. Records count
///   from 0.
/// - **region**: a rectangular block of a variable, given by a start index and
///   a length along each dimension.
///
/// Dimensions are listed in netCDF order, the slowest varying first.
///
/// **Who must call.** The name of a function says who calls it:
/// - A function whose name ends in _alone is called by one compute rank, and
///   the other compute ranks take no part.
/// - header(), find_dimension() and find_variable() communicate with nobody,
///   so any compute rank may call them at any time.
/// - Every other function is collective: all compute ranks of the I/O system
///   call it, in the same order, with the same arguments. Only maps and buffers
///   may differ between compute ranks. A compute rank that holds nothing calls
///   with an empty map and an empty buffer.
///
/// Debug builds, and builds configured with TIM_IO_CHECK_COLLECTIVE=ON, check
/// each collective call before it starts. They abort when a compute rank makes
/// a different call or passes different arguments, and when a compute rank
/// waits longer than IoSystemOptions::wait_limit_s for the others.
///
/// **Errors.** A function that cannot do its work aborts the run, and says
/// which operation, file and variable failed, with PIO's message when PIO
/// reported the failure. No function returns an error code. An empty
/// std::optional means only that the file, dimension or variable asked for
/// does not exist.
///
/// **Writes are buffered.** PIO copies the data of write_distributed(), and
/// with IoType::PnetCDF also of write_region(), and writes it later.
/// sync_file() and close_file() write all of it, and so does free_decomp() for
/// the files written through that decomposition. A failed write therefore
/// aborts the run in one of those calls. With the serial I/O types, PIO itself
/// aborts there, and its message does not name the file. A read, or a write,
/// that overlaps buffered data of the same variable first syncs the file, so
/// reads see earlier writes and the later of two writes wins. That sync writes
/// every buffered write of the file, so reading back data that may still be
/// buffered is costly. Writing each variable once per record, in increasing
/// record order, never causes one.
namespace TIM::pio {

/// @brief An I/O system, from init_io_system().
struct IoSystemId {
    int value = -1;  ///< The I/O system's number on this compute rank.
    /// Equal when both name the same I/O system.
    friend bool operator==(const IoSystemId&, const IoSystemId&) = default;
};

/// @brief A decomposition, from init_decomp() or init_read_decomp().
struct DecompId {
    int value = -1;  ///< The decomposition's number on this compute rank.
    /// Equal when both name the same decomposition.
    friend bool operator==(const DecompId&, const DecompId&) = default;
};

/// @brief A file of an I/O system, from open_file() or create_file().
struct FileId {
    int value = -1;  ///< The file's number on this compute rank.
    /// Equal when both name the same file.
    friend bool operator==(const FileId&, const FileId&) = default;
};

/// @brief A file that one compute rank opened alone, from open_file_alone().
struct AloneFileId {
    int value = -1;  ///< The file's number on this compute rank.
    /// Equal when both name the same file.
    friend bool operator==(const AloneFileId&, const AloneFileId&) = default;
};

/// @brief A dimension of a file.
struct DimId {
    FileId file;     ///< The file that holds the dimension.
    int index = -1;  ///< The dimension's position in FileHeader::dimensions.
    /// Equal when both name the same dimension.
    friend bool operator==(const DimId&, const DimId&) = default;
};

/// @brief A variable of a file.
struct VarId {
    FileId file;     ///< The file that holds the variable.
    int index = -1;  ///< The variable's position in FileHeader::variables.
    /// Equal when both name the same variable.
    friend bool operator==(const VarId&, const VarId&) = default;
};

/// @brief A variable of a file that one compute rank opened alone.
struct AloneVarId {
    AloneFileId file;  ///< The file that holds the variable.
    int index = -1;    ///< The variable's position in FileHeader::variables.
    /// Equal when both name the same variable.
    friend bool operator==(const AloneVarId&, const AloneVarId&) = default;
};

/// @brief The type of a variable's values, or of a buffer's.
enum class DataType {
    Int,     ///< 32-bit integer (netCDF int).
    Float,   ///< 32-bit real (netCDF float).
    Double,  ///< 64-bit real (netCDF double).
    Other,   ///< Any other netCDF type. No function here reads or writes data of this type.
};

/// @brief The format of a new file.
enum class FileFormat {
    Cdf2,     ///< Classic netCDF with 64-bit offsets. Each variable must be under 4 GiB.
    Cdf5,     ///< Classic netCDF with 64-bit data, for variables of 4 GiB or more.
    NetCDF4,  ///< netCDF-4, stored as HDF5.
};

/// @brief How PIO's I/O ranks access a file.
enum class IoType {
    PnetCDF,          ///< All I/O ranks use PnetCDF. Classic formats only.
    NetCDFSerial,     ///< The first I/O rank alone uses the netCDF library. Opens any format, creates classic ones.
    NetCDF4Serial,    ///< The first I/O rank alone uses the netCDF library. netCDF-4 only.
    NetCDF4Parallel,  ///< All I/O ranks use parallel netCDF-4. netCDF-4 only.
};

/// @brief Whether an existing file is opened to read only, or to read and write.
enum class Access {
    Read,   ///< Read only.
    Write,  ///< Read and write. The file's definitions cannot change.
};

/// @brief How PIO moves data between compute ranks and I/O ranks.
enum class Rearranger {
    Box,     ///< Each I/O rank handles one block of the global array.
    Subset,  ///< Each I/O rank serves a fixed group of compute ranks.
};

/// @brief A dimension in a file.
struct Dimension {
    std::string name;         ///< The dimension's name.
    std::int64_t length = 0;  ///< Its length. For a record dimension, the number of records so far.
    bool is_record = false;   ///< Whether its length can grow (netCDF's unlimited dimension).
};

/// @brief The value of an attribute.
///
/// Text reads as std::string, without trailing NUL characters. Integers of
/// up to 16 bits and netCDF int read as std::vector<int>. Larger integers
/// (netCDF uint, int64 and uint64) read as std::vector<double>, which holds
/// integers exactly only up to 2^53: larger values lose precision, without a
/// warning. Any other type, such as netCDF-4 strings, reads as std::monostate.
using AttributeValue =
    std::variant<std::monostate, std::string, std::vector<int>, std::vector<float>, std::vector<double>>;

/// @brief An attribute: a named value attached to a file or a variable.
struct Attribute {
    std::string name;      ///< The attribute's name.
    AttributeValue value;  ///< Its value.
};

/// @brief A variable in a file.
struct Variable {
    std::string name;                   ///< The variable's name.
    DataType type = DataType::Other;    ///< The type of its values.
    std::vector<int> dims;              ///< Its dimensions, as positions in FileHeader::dimensions.
    std::vector<Attribute> attributes;  ///< Its attributes, in the file's order.
};

/// @brief Everything a file says about itself, apart from the variables' values.
struct FileHeader {
    std::vector<Dimension> dimensions;  ///< The dimensions, in the file's order.
    std::vector<Variable> variables;    ///< The variables, in the file's order.
    std::vector<Attribute> attributes;  ///< The file's own (global) attributes.
};

/// @brief How the data of reads and writes travels between compute ranks and
/// I/O ranks, in one direction. PIO uses these settings to move the data of
/// distributed reads and writes, and to make a decomposition.
struct FlowControl {
    /// @brief The most messages a compute rank may have pending at once, or
    /// -1 for no limit. With 0, PIO sends all of the data with one
    /// MPI_Alltoallw call instead of point-to-point messages.
    int max_pending = 0;
    /// @brief Whether a sender waits until its receiver says that it is
    /// ready. Used only when max_pending is not 0.
    bool handshake = false;
    /// @brief Whether to send without blocking. Used when max_pending is not 0.
    bool nonblocking_send = false;
};

/// @brief The settings of a new I/O system.
struct IoSystemOptions {
    /// @brief The number of I/O ranks. It must be at least 1 and at most the
    /// number of compute ranks. The default is one I/O rank for every 4
    /// compute ranks, rounded down and capped at 32. With fewer than 4 compute
    /// ranks, it is 1. When only io_rank_stride is given, the default is also
    /// no more than the I/O ranks that fit at that stride.
    std::optional<int> n_io_ranks;
    /// @brief The distance between I/O ranks: compute ranks 0, stride,
    /// 2 * stride, and so on, are the I/O ranks. Without one, the number of
    /// compute ranks divided by the number of I/O ranks, which spreads the I/O
    /// ranks evenly over the compute ranks.
    std::optional<int> io_rank_stride;
    /// @brief The rearranger of decompositions from init_decomp(). Those from
    /// init_read_decomp() always use Rearranger::Subset, because PIO needs it
    /// when compute ranks list the same element.
    Rearranger rearranger = Rearranger::Box;
    /// @brief How data travels from compute ranks to I/O ranks, as in writes.
    FlowControl to_io_ranks;
    /// @brief How data travels from I/O ranks to compute ranks, as in reads.
    FlowControl from_io_ranks;
    /// @brief How many seconds a compute rank waits for the others before the
    /// collective-call check aborts the run. Used only when that check is on.
    double wait_limit_s = 300.0;
};

// --- I/O systems ---------------------------------------------------------------

/// @brief Make an I/O system over a communicator. Collective over @p comm.
///
/// I/O systems may be freed in any order. Every I/O system must be freed
/// before MPI_Finalize, which aborts otherwise.
/// @param comm The compute ranks. init_io_system() keeps its own copy.
/// @param options The I/O ranks and rearranger.
/// @return The new I/O system.
IoSystemId init_io_system(MPI_Comm comm, const IoSystemOptions& options);

/// @brief Free an I/O system. Collective over its compute ranks. Aborts if a
/// file or decomposition of it is still open.
///
/// If a newer PIO I/O system exists on any of its compute ranks, PIO's copy of
/// this one is kept until MPI_Finalize.
/// @param io_system The I/O system to free.
void free_io_system(IoSystemId io_system);

// --- decompositions ------------------------------------------------------------
//
// In both functions, map[n] is 1 plus the position of buffer element n in the
// global array, counted in netCDF order. An entry of 0 means that reads and
// writes through this decomposition skip buffer element n: a read puts no
// value from the file into it, and a write leaves the file without its value.
// A read may still set buffer element n to 0, though: if the map is not
// increasing, PIO reads into a zeroed copy of the buffer and then copies all
// of that copy back. A caller should not rely on buffer element n keeping its
// value.
//
// The map's length is the length of the buffers passed with this
// decomposition. A global position that no compute rank lists is not read,
// and when writing it gets the variable's fill value.

/// @brief Make a decomposition for reading and writing.
///
/// No global position may be listed twice, by one compute rank or by two.
/// Aborts naming the position otherwise.
///
/// With Rearranger::Box, PIO can crash on very large arrays. Each I/O rank
/// receives the 8-byte indices of the listed entries in its block of the
/// array, and PIO crashes when those from all compute ranks but the last reach
/// 2 GiB (2^28 indices). The call aborts when that crash is certain, which is
/// when it would happen even if PIO spread the entries evenly over all the I/O
/// ranks asked for. PIO may use fewer I/O ranks, with uneven blocks, so it can
/// crash below that. For very large arrays, use plenty of I/O ranks or
/// Rearranger::Subset.
/// @param io_system The I/O system that the decomposition belongs to.
/// @param type The type of the buffers: DataType::Float or DataType::Double.
/// @param dims The lengths of the global array's dimensions.
/// @param map This compute rank's map.
/// @return The new decomposition.
DecompId init_decomp(IoSystemId io_system, DataType type, std::span<const int> dims, std::span<const std::int64_t> map);

/// @brief Make a decomposition for reading only. Any number of compute ranks,
/// and any compute rank more than once, may list the same global position.
/// @param io_system The I/O system that the decomposition belongs to.
/// @param type The type of the buffers: DataType::Float or DataType::Double.
/// @param dims The lengths of the global array's dimensions.
/// @param map This compute rank's map.
/// @return The new decomposition.
DecompId init_read_decomp(IoSystemId io_system, DataType type, std::span<const int> dims,
                          std::span<const std::int64_t> map);

/// @brief Free a decomposition. First syncs, in the order they were opened,
/// the files that hold writes through it that are not yet in the file.
/// @param decomp The decomposition to free.
void free_decomp(DecompId decomp);

// --- files ---------------------------------------------------------------------

/// @brief Open an existing file.
///
/// The first I/O rank reads the file's header alone and sends it to the other
/// compute ranks, so header() needs no communication later.
/// @param io_system The I/O system that opens the file.
/// @param path The file's path.
/// @param access Whether to read only, or to read and write.
/// @param io_type How to access the file. Without one, open_file() picks the
/// parallel type for the file's format when PIO has it, and
/// IoType::NetCDFSerial otherwise. Aborts if PIO lacks the type given.
/// @return The open file, or an empty optional when no file is at @p path.
std::optional<FileId> open_file(IoSystemId io_system, const std::string& path, Access access,
                                std::optional<IoType> io_type = std::nullopt);

/// @brief Create a file, replacing any file at @p path. The file starts in
/// define mode, where dimensions, variables and attributes are defined.
/// @param io_system The I/O system that creates the file.
/// @param path The file's path.
/// @param format The file's format.
/// @param io_type How to access the file. Without one, create_file() picks the
/// parallel type for @p format when PIO has it, and the serial type
/// otherwise. Aborts if PIO lacks the type given, or the type cannot write
/// @p format.
/// @return The new file.
FileId create_file(IoSystemId io_system, const std::string& path, FileFormat format,
                   std::optional<IoType> io_type = std::nullopt);

/// @brief End define mode, so that data can be read and written.
/// @param file A file in define mode.
void end_define(FileId file);

/// @brief Write all buffered data of a file to the file.
/// @param file An open file.
void sync_file(FileId file);

/// @brief Write all buffered data of a file, and close it.
/// @param file An open file.
void close_file(FileId file);

/// @brief A file's dimensions, variables and attributes. Not collective.
///
/// The reference stays valid until the file is closed. It grows as
/// definitions are made, and a record dimension's length grows as records
/// are written.
/// @param file An open file.
/// @return The file's header.
const FileHeader& header(FileId file);

/// @brief Find a dimension by name. Not collective.
/// @param file An open file.
/// @param name The dimension's name.
/// @return The dimension, or an empty optional if the file has none of that name.
std::optional<DimId> find_dimension(FileId file, const std::string& name);

/// @brief Find a variable by name. Not collective.
/// @param file An open file.
/// @param name The variable's name.
/// @return The variable, or an empty optional if the file has none of that name.
std::optional<VarId> find_variable(FileId file, const std::string& name);

// --- definitions (in define mode) ----------------------------------------------

/// @brief Define a dimension of fixed length.
/// @param file A file in define mode.
/// @param name The dimension's name.
/// @param length Its length, at least 1.
/// @return The new dimension.
DimId define_dimension(FileId file, const std::string& name, std::int64_t length);

/// @brief Define the record dimension, whose length grows as records are
/// written. A file has at most one.
/// @param file A file in define mode.
/// @param name The dimension's name.
/// @return The new dimension.
DimId define_record_dimension(FileId file, const std::string& name);

/// @brief Define a variable.
/// @param file A file in define mode.
/// @param name The variable's name.
/// @param type The type of its values: Int, Float or Double.
/// @param dims Its dimensions, all of @p file. Only the first may be the
/// record dimension.
/// @param fill The value that a distributed write stores at the global
/// positions no map lists. When given, it is stored as the variable's
/// _FillValue attribute. Without one, those positions get netCDF's default
/// fill value for the type. Elements that no write reaches at all are not
/// filled. For an Int variable, the call aborts unless @p fill is a whole
/// number in the range of int. For a Float variable, @p fill is rounded to the
/// nearest float, and the call aborts when it is finite and beyond the range
/// of float.
/// @return The new variable.
VarId define_variable(FileId file, const std::string& name, DataType type, std::span<const DimId> dims,
                      std::optional<double> fill = std::nullopt);

/// @brief Attach an attribute to a file.
/// @param file A file in define mode.
/// @param name The attribute's name.
/// @param value Its value. std::monostate is not allowed.
void put_attribute(FileId file, const std::string& name, const AttributeValue& value);

/// @brief Attach an attribute to a variable.
/// @param var A variable of a file in define mode.
/// @param name The attribute's name.
/// @param value Its value. std::monostate is not allowed.
void put_attribute(VarId var, const std::string& name, const AttributeValue& value);

// --- distributed data (after define mode) ----------------------------------------
//
// Each compute rank reads or writes the elements its map lists. The buffer's
// length must equal the map's. Its type must be the decomposition's type and
// the variable's type, except that a read may convert a Float variable to a
// Double buffer.
//
// The variable's dimensions must be the decomposition's dimensions, or the
// record dimension followed by them. In the second case, record says which
// record to read or write. Otherwise, record is empty.
//
// To read a slice along another dimension, such as q(3, :, :) of a variable
// q(n, k, i), use a decomposition from init_read_decomp() with all of q's
// dimensions, whose maps list only positions in that slice. Its rearranger,
// Rearranger::Subset, reads only the positions the maps list. With
// Rearranger::Box, the default for init_decomp(), the I/O ranks would read
// and hold all of q, split among them. read_region() can read the slice too,
// but then every compute rank gets all of it, which costs memory for a large
// field.

/// @brief Read a variable, or one record of it, into each compute rank's buffer.
/// @param var The variable.
/// @param decomp A decomposition of the file's I/O system.
/// @param record The record, when the variable has the record dimension in front of the dimensions of @p decomp.
/// @param out The buffer to fill.
void read_distributed(VarId var, DecompId decomp, std::optional<int> record, std::span<float> out);
/// @copydoc read_distributed(VarId, DecompId, std::optional<int>, std::span<float>)
void read_distributed(VarId var, DecompId decomp, std::optional<int> record, std::span<double> out);

/// @brief Write a variable, or one record of it, from each compute rank's
/// buffer. The data is copied, and reaches the file later (see the notes on
/// buffered writes). @p decomp must be from init_decomp().
/// @param var The variable.
/// @param decomp A decomposition of the file's I/O system, for reading and writing.
/// @param record The record, when the variable has the record dimension in front of the dimensions of @p decomp.
/// @param in The values to write.
void write_distributed(VarId var, DecompId decomp, std::optional<int> record, std::span<const float> in);
/// @copydoc write_distributed(VarId, DecompId, std::optional<int>, std::span<const float>)
void write_distributed(VarId var, DecompId decomp, std::optional<int> record, std::span<const double> in);

// --- regions (after define mode) -------------------------------------------------
//
// A region is start[d] to start[d] + count[d] - 1 along each dimension d of the
// variable. The buffer holds the region in netCDF order and its length is the
// product of the counts. A region covering the whole variable reads or writes
// all of it. A region must fit in the variable, apart from a write that adds
// records, and must be smaller than 2 GiB. A read may convert a Float variable
// to a Double buffer; otherwise the types must match.

/// @brief A region's start or count: one entry per dimension of the variable.
using Extents = std::span<const std::int64_t>;

/// @brief Read one region. Every compute rank gets all of it.
/// @param var The variable.
/// @param start The region's first index along each dimension.
/// @param count The region's length along each dimension.
/// @param out The buffer to fill.
void read_region(VarId var, Extents start, Extents count, std::span<int> out);
/// @copydoc read_region(VarId, Extents, Extents, std::span<int>)
void read_region(VarId var, Extents start, Extents count, std::span<float> out);
/// @copydoc read_region(VarId, Extents, Extents, std::span<int>)
void read_region(VarId var, Extents start, Extents count, std::span<double> out);

/// @brief Write one region. Every compute rank passes all of it, with the
/// same values.
/// @param var The variable.
/// @param start The region's first index along each dimension.
/// @param count The region's length along each dimension.
/// @param in The values to write.
void write_region(VarId var, Extents start, Extents count, std::span<const int> in);
/// @copydoc write_region(VarId, Extents, Extents, std::span<const int>)
void write_region(VarId var, Extents start, Extents count, std::span<const float> in);
/// @copydoc write_region(VarId, Extents, Extents, std::span<const int>)
void write_region(VarId var, Extents start, Extents count, std::span<const double> in);

// --- one compute rank alone, reading only ----------------------------------------
//
// These need an I/O system on the calling compute rank, from
// init_io_system(), but take no part in its collective calls. A file opened
// alone may stay open while that compute rank makes collective calls.

/// @brief Open an existing file to read, on this compute rank only.
/// @param path The file's path.
/// @return The open file, or an empty optional when no file is at @p path.
std::optional<AloneFileId> open_file_alone(const std::string& path);

/// @brief Close a file opened alone.
/// @param file The file.
void close_file_alone(AloneFileId file);

/// @brief A file's dimensions, variables and attributes. The reference stays
/// valid until the file is closed.
/// @param file A file opened alone.
/// @return The file's header.
const FileHeader& header(AloneFileId file);

/// @brief Find a variable by name.
/// @param file A file opened alone.
/// @param name The variable's name.
/// @return The variable, or an empty optional if the file has none of that name.
std::optional<AloneVarId> find_variable(AloneFileId file, const std::string& name);

/// @brief Read one region, on this compute rank only. The region rules of
/// read_region() apply.
/// @param var The variable.
/// @param start The region's first index along each dimension.
/// @param count The region's length along each dimension.
/// @param out The buffer to fill.
void read_region_alone(AloneVarId var, Extents start, Extents count, std::span<int> out);
/// @copydoc read_region_alone(AloneVarId, Extents, Extents, std::span<int>)
void read_region_alone(AloneVarId var, Extents start, Extents count, std::span<float> out);
/// @copydoc read_region_alone(AloneVarId, Extents, Extents, std::span<int>)
void read_region_alone(AloneVarId var, Extents start, Extents count, std::span<double> out);

}  // namespace TIM::pio
