#pragma once
/**
 * @file tim_coms_infra_C_API.h
 * @brief C API of the TIM reduction and checksum services (bind(C) surface
 *        for Fortran).
 */

#include <stdint.h>

#include "turbotmp_bridge_c_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/// @brief C entry point for TIM::checksum (FMS mpp_chksum replacement).
/// @param field_HOST Per-rank field data (host, Fortran order).
/// @param mask_val   Value marking masked elements (compared bitwise);
///                   pass NULL for an unmasked checksum.
/// @return The global checksum (identical on every rank).
int64_t tim_chksum_c(const RealArray_C* field_HOST, double* mask_val);

/// @brief C entry point for TIM::sum over one integer (FMS mpp_sum). A
///        collective call over the whole AMReX communicator.
/// @param value The value. On return, the sum over all PEs.
void tim_sum_int_c(int* value);

/// @brief C entry point for TIM::sum over a list of 64-bit integers (FMS
///        mpp_sum). Each element is summed across PEs, in place. A collective
///        call over the whole AMReX communicator. Integer sums are exact, so
///        the result does not depend on the order of the additions.
/// @param values The values (host). On return, the sums over all PEs.
/// @param count  The number of values. Every PE must pass the same count.
///               Nothing is done if it is 0; a negative count aborts.
void tim_sum_int64_c(int64_t* values, int64_t count);

/// @brief C entry point for TIM::max over a list of reals (FMS mpp_max). Each
///        element is reduced across PEs, in place. A collective call over the
///        whole AMReX communicator.
/// @param values The values (host). On return, the maxima over all PEs.
/// @param count  The number of values. Every PE must pass the same count.
///               Nothing is done if it is 0; a negative count aborts.
void tim_max_double_c(double* values, int64_t count);

#ifdef __cplusplus
}
#endif
