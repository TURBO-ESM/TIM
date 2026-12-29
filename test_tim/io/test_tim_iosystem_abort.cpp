// Cases in which TIM::IoSystem must abort, one per run:
//   test_tim_iosystem_abort <case>
// ctest looks for the abort message in the output. A case that does not abort
// prints "NO ABORT" instead.

#include <mpi.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include "abort_test_log.hpp"
#include "io/tim_iosystem.hpp"

// Ends the process at once, before live objects make MPI calls.
[[noreturn]] static void no_abort(const std::string& c) {
    std::printf("NO ABORT: %s\n", c.c_str());
    std::_Exit(1);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    write_output_to_log();
    const std::string c = argc > 1 ? argv[1] : "";

    // An I/O system already destroyed must not count.
    if (c == "finalize_with_live_io_system") {
        {
            const TIM::IoSystem before(MPI_COMM_WORLD);
        }
        const TIM::IoSystem alive(MPI_COMM_WORLD);
        MPI_Finalize();
        no_abort(c);
    }
    no_abort("unknown case " + c);
}
