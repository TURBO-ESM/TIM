#pragma once
/**
 * @file tim_coms_infra.hpp
 * @brief Reduction and checksum services of the TIM communication
 *        infrastructure. The C++ analogue of the parts of FMS's mpp_mod that
 *        MOM6's MOM_coms_infra wraps (mpp_pe, mpp_root_pe, mpp_npes, mpp_sum,
 *        mpp_max, mpp_chksum).
 */

#include <optional>

#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>

/// @brief TURBO Infrastructure for MOM (TIM) — the C++ infrastructure layer.
namespace TIM {
    /// @brief The rank of this PE. FMS's mpp_pe.
    /// @return The rank of this PE in the communicator.
    int pe();

    /// @brief The rank of the root PE. FMS's mpp_root_pe.
    /// @return The rank of the root PE, which writes the output files.
    int root_pe();

    /// @brief The number of PEs. FMS's mpp_npes.
    /// @return The number of ranks in the communicator.
    int npes();

    /// @brief Sum an integer across all PEs, in place. FMS's mpp_sum. A
    ///        collective call.
    /// @param value The value. On return, the sum over all PEs.
    void sum(int& value);

    /// @brief Sum each element of a list of 64-bit integers across all PEs,
    ///        in place. FMS's mpp_sum. A collective call. Integer sums are
    ///        exact, so the result does not depend on the order of the
    ///        additions.
    /// @param values The values. On return, the sums over all PEs. Every PE
    ///        must pass the same number of values.
    void sum(amrex::Vector<amrex::Long>& values);

    /// @brief Sum each element of a list of reals across all PEs, in place.
    ///        FMS's mpp_sum. A collective call. The sum is not reproducing:
    ///        its rounding can depend on the number of PEs.
    /// @param values The values. On return, the sums over all PEs. Every PE
    ///        must pass the same number of values.
    void sum(amrex::Vector<amrex::Real>& values);

    /// @brief Take the maximum of each element of a list of reals across all
    ///        PEs, in place. FMS's mpp_max. A collective call.
    /// @param values The values. On return, the maxima over all PEs. Every PE
    ///        must pass the same number of values.
    void max(amrex::Vector<amrex::Real>& values);

    /// @brief Bitwise checksum of a distributed field.
    /// @param bx        Region to compute checksum of.
    /// @param arr       Values to compute checksum of possibly
    ///                  including ghost rows and neighboring data
    /// @param mask      If set, value marking masked elements (compared
    ///                  bitwise) to exclude from the checksum.
    /// @return The global checksum (identical on every rank).
    amrex::Long checksum(amrex::Box const& bx,
                         amrex::Array4<const amrex::Real> const& arr,
                         std::optional<amrex::Real> mask = std::nullopt);
    /// @brief Bitwise checksum of a distributed field.
    /// @param mf        Field to compute checksum of, including however many
    ///                  ghost cells it was allocated with.
    /// @param mask      If set, value marking masked elements (compared
    ///                  bitwise) to exclude from the checksum.
    /// @return The global checksum (identical on every rank).
    amrex::Long checksum(amrex::MultiFab const& mf,
                         std::optional<amrex::Real> mask = std::nullopt);
}  // namespace TIM
