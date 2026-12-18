#pragma once
// Internal to TIM::pio, and not installed.
// When open_file() opens a file, only the first I/O rank reads the file's
// header. The code here sends that header and the file's format to the other
// compute ranks. When there is no file at the path, it tells them that instead.

#include <mpi.h>

#include <optional>

#include "io/tim_pio.hpp"
#include "io/tim_pio_errors.hpp"

namespace TIM::pio::detail {

// A file that the first I/O rank opened: its header, and its netCDF format.
// The format is the number PIOc_inq_format gives, such as NC_FORMAT_CLASSIC.
struct FoundFile {
    int format = 0;
    FileHeader header;
};

// Returns rank 0's found on every rank of comm, which must all call this
// together. The other ranks' found is ignored. An empty found means there is
// no file. Aborts if the header is 2 GiB or more, the most MPI_Bcast can send.
std::optional<FoundFile> broadcast_found_file(MPI_Comm comm, const std::optional<FoundFile>& found, const Where& where);

}  // namespace TIM::pio::detail
