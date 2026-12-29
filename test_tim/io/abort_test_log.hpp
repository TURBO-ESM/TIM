#pragma once
// For the abort-test programs, which run_abort_test.cmake runs. Output written
// to a file survives MPI_Abort; the MPI launcher may drop it.

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include <mpi.h>

// When TIM_ABORT_TEST_LOG is set, send this rank's stdout and stderr,
// unbuffered, to $TIM_ABORT_TEST_LOG.rank<rank>. Call it after MPI_Init.
inline void write_output_to_log() {
    const char* log = std::getenv("TIM_ABORT_TEST_LOG");
    if (log == nullptr) {
        return;
    }
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const std::string path = std::string(log) + ".rank" + std::to_string(rank);
    if (std::freopen(path.c_str(), "w", stderr) == nullptr || dup2(fileno(stderr), STDOUT_FILENO) < 0) {
        std::printf("NO ABORT: cannot write %s\n", path.c_str());
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    std::setvbuf(stdout, nullptr, _IONBF, 0);
}
