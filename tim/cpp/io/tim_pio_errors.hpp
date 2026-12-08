#pragma once
// Internal to TIM::pio, and not installed: how failures reported by PIO and by
// MPI-IO become aborts that name the operation, file and variable.

#include <mpi.h>
#include <pio.h>

#include <optional>
#include <string>
#include <string_view>

namespace TIM::pio::detail {

// Where an error happened, for the abort message: the name of the operation
// in progress, such as "open_file", and the file and variable it works on.
// path is empty when the operation has no file, and var is empty when it has
// no variable. A real path or variable name is never empty, so an empty one
// can only mean "none".
struct Where {
    std::string_view op;
    std::string_view path;
    std::string_view var;
};

// Aborts the run with a message that starts with the operation and ends with
// the file and variable.
[[noreturn]] void fail(const Where& where, const std::string& what);

// Every PIO return code passes through here: anything other than PIO_NOERR
// aborts, with PIO's own text for the code.
void check(int rc, const Where& where, std::string_view pio_call);

// The call that MPI-IO errors are reported against. MPI-IO runs only inside a
// PIO call made by TIM::pio, so a guard is set around each of those.
class CurrentCall {
  public:
    explicit CurrentCall(const Where& where) : saved_(active_) { active_ = where; }
    ~CurrentCall() { active_ = saved_; }
    CurrentCall(const CurrentCall&) = delete;
    CurrentCall& operator=(const CurrentCall&) = delete;

    // The innermost guarded call, or empty outside every guard.
    static const std::optional<Where>& active() { return active_; }

  private:
    static inline std::optional<Where> active_;
    std::optional<Where> saved_;
};

// PIO 2.6.8 drops some MPI-IO errors from PnetCDF and parallel netCDF-4, such
// as a failed write while flushing buffered data: every call returns success
// and the file is wrong. A file takes the error handler set on MPI_FILE_NULL
// when it is opened, so while this guard lives, MPI_FILE_NULL carries a
// handler that aborts through fail() with the current call. Set it while PIO
// opens or creates a file; the file keeps the handler until it is closed. The
// guard then restores the handler that was there before, without freeing it:
// freeing a predefined handler is an error in some MPI libraries.
class MpiIoHandlerScope {
  public:
    MpiIoHandlerScope();
    ~MpiIoHandlerScope();
    MpiIoHandlerScope(const MpiIoHandlerScope&) = delete;
    MpiIoHandlerScope& operator=(const MpiIoHandlerScope&) = delete;

  private:
    MPI_Errhandler saved_ = MPI_ERRHANDLER_NULL;
};

// Runs a PIO call that writes buffered data with PIO's aborting error handler.
// With a returning handler, PIOc_sync and PIOc_closefile drop some errors from
// those writes and return success.
template <class Call>
int with_aborting_handler(const int pio_iosystem, Call call) {
    PIOc_set_iosystem_error_handling(pio_iosystem, PIO_INTERNAL_ERROR, nullptr);
    const int rc = call();
    PIOc_set_iosystem_error_handling(pio_iosystem, PIO_RETURN_ERROR, nullptr);
    return rc;
}

}  // namespace TIM::pio::detail
