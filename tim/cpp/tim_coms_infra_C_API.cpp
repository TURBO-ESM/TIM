/**
 * @file tim_coms_infra_C_API.cpp
 * @brief C-API translation unit of the TIM reduction and checksum services.
 */

#include "tim_coms_infra_C_API.h"
#include "tim_coms_infra.hpp"
#include "core/tim_abort.hpp"

#include <AMReX_Arena.H>
#include <AMReX_Gpu.H>
#include <AMReX_INT.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include <string>

int64_t tim_chksum_c(const RealArray_C* field_HOST, double* mask_val)
{
    // Default box dimmensions to 1 unless shape overrides.
    int dim_size[3] = {1, 1, 1};
    for (int d = 0; d < field_HOST->dim && d < 3; ++d)
      dim_size[d] = field_HOST->shape[d];

    // Default 4th dimmension to 1 element unless in 4D case
    int ncomp = 1;
    if (field_HOST->dim == 4)
      ncomp = field_HOST->shape[3];

    amrex::Box bx({0, 0, 0},
                  {dim_size[0]-1, dim_size[1]-1, dim_size[2]-1});

    size_t num_points = bx.numPts() * ncomp;

    amrex::Real* device_array = static_cast<amrex::Real*>(amrex::The_Arena()->alloc(num_points * sizeof(amrex::Real)));
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, field_HOST->data, field_HOST->data+num_points, device_array);

    amrex::BaseFab<amrex::Real> non_owning_fab(bx, ncomp, device_array);
    auto array4 = non_owning_fab.array();

    ///-------------------------------------------------
    /// Execute checksum
    ///-------------------------------------------------
    int64_t chksum = mask_val ? TIM::checksum(bx, array4, *mask_val)
                              : TIM::checksum(bx, array4);

    amrex::The_Arena()->free(device_array);

    return chksum;
}

void tim_sum_int_c(int* value)
{
    TIM::sum(*value);
}

// The lists are copied into an amrex::Vector for the TIM call and back. They
// are short (a few values per call in MOM6), and the copy converts between
// the C types and amrex::Long and amrex::Real, whatever their widths.
//
// A negative count is a caller bug. Returning early on it would hang the run
// if only some ranks hit it (they skip the collective the others are in), so
// it aborts. A count of 0 is a valid empty reduction and does nothing.

namespace {

void check_count(const char* caller, int64_t count)
{
    if (count < 0)
        TIM::abort(std::string(caller) + ": negative count " + std::to_string(count));
}

} // namespace

void tim_sum_int64_c(int64_t* values, int64_t count)
{
    check_count("tim_sum_int64_c", count);
    if (count == 0) return;
    amrex::Vector<amrex::Long> list(values, values + count);
    TIM::sum(list);
    for (int64_t n = 0; n < count; ++n) values[n] = static_cast<int64_t>(list[n]);
}

void tim_max_double_c(double* values, int64_t count)
{
    check_count("tim_max_double_c", count);
    if (count == 0) return;
    amrex::Vector<amrex::Real> list(values, values + count);
    TIM::max(list);
    for (int64_t n = 0; n < count; ++n) values[n] = static_cast<double>(list[n]);
}
