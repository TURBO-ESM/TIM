#pragma once
/**
 * @file tim_iosystem.hpp
 * @brief TIM::IoSystem, which makes an I/O system and frees it when destroyed.
 */

#include <mpi.h>

#include "io/tim_pio.hpp"

namespace TIM {

/// @brief Owns one I/O system (the term is defined in TIM::pio): makes it
/// over a communicator, and frees it when destroyed.
///
/// Several may exist at once, on the same communicator or on different ones,
/// e.g., in an ensemble, and they may be destroyed in any order.
///
/// **Destruction is collective.** Every compute rank of the communicator must
/// destroy an IoSystem at the same point of the run, after closing its files
/// and freeing its decompositions. If one compute rank destroys it earlier,
/// the others hang in their next collective call on it.
///
/// **Before MPI_Finalize.** Every IoSystem must be destroyed before
/// MPI_Finalize, which aborts otherwise. When TIM::Runtime owns MPI, that
/// means before the Runtime.
///
/// An IoSystem can be moved but not copied or assigned. Moving leaves the
/// source empty, and destroying an empty IoSystem frees nothing.
class IoSystem {
  public:
    /// @brief Make an I/O system. Collective over @p comm.
    /// @param comm The compute ranks. The I/O system keeps its own copy, so
    /// the caller may free @p comm afterwards.
    /// @param options The I/O ranks, and how data moves between them and the
    /// other compute ranks.
    explicit IoSystem(MPI_Comm comm, const pio::IoSystemOptions& options = {});

    /// @brief Free the I/O system, unless this IoSystem is empty. Collective.
    ~IoSystem();

    /// @brief Take over the I/O system of @p other, which becomes empty.
    /// @param other The IoSystem to move from.
    IoSystem(IoSystem&& other) noexcept;

    IoSystem(const IoSystem&) = delete;
    IoSystem& operator=(const IoSystem&) = delete;
    IoSystem& operator=(IoSystem&&) = delete;

    /// @brief The I/O system, for the TIM::pio functions that take one.
    /// @return Its id. An empty IoSystem returns an id that no I/O system has.
    pio::IoSystemId id() const { return id_; }

  private:
    pio::IoSystemId id_;
};

}  // namespace TIM
