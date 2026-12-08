// Internal to TIM::pio: how failures reported by PIO and by MPI-IO become
// aborts. See tim_pio_errors.hpp.

#include "io/tim_pio_errors.hpp"

#include <cstddef>

#include "core/tim_abort.hpp"

namespace TIM::pio::detail {

[[noreturn]] void fail(const Where& where, const std::string& what) {
    std::string msg = "TIM::pio::" + std::string(where.op) + ": " + what;
    if (!where.path.empty()) {
        msg += " (file '" + std::string(where.path) + "'";
        if (!where.var.empty()) {
            msg += ", variable '" + std::string(where.var) + "'";
        }
        msg += ")";
    }
    TIM::abort(msg);
}

void check(const int rc, const Where& where, const std::string_view pio_call) {
    if (rc == PIO_NOERR) {
        return;
    }
    char text[PIO_MAX_NAME + 1] = {};
    PIOc_strerror(rc, text);
    fail(where, std::string(pio_call) + " failed with error " + std::to_string(rc) + ": " + text);
}

namespace {

void mpi_io_failed(MPI_File* /*file*/, int* code, ...) {
    char text[MPI_MAX_ERROR_STRING] = {};
    int length = 0;
    MPI_Error_string(*code, text, &length);
    const std::string what = "MPI-IO failed: " + std::string(text, static_cast<std::size_t>(length));
    if (const auto& call = CurrentCall::active()) {
        fail(*call, what);
    }
    TIM::abort("TIM::pio: " + what);
}

MPI_Errhandler mpi_io_handler() {
    static const MPI_Errhandler handler = [] {
        MPI_Errhandler h = MPI_ERRHANDLER_NULL;
        MPI_File_create_errhandler(mpi_io_failed, &h);
        return h;
    }();
    return handler;
}

}  // namespace

MpiIoHandlerScope::MpiIoHandlerScope() {
    MPI_File_get_errhandler(MPI_FILE_NULL, &saved_);
    MPI_File_set_errhandler(MPI_FILE_NULL, mpi_io_handler());
}

MpiIoHandlerScope::~MpiIoHandlerScope() { MPI_File_set_errhandler(MPI_FILE_NULL, saved_); }

}  // namespace TIM::pio::detail
