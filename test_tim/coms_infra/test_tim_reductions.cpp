// Unit tests for TIM's reductions across PEs (pe, root_pe, npes, sum, max),
// and for their C entry points (tim_sum_int_c, tim_sum_int64_c,
// tim_max_double_c), which the Fortran bindings call.
// The expected values are written in terms of npes(), so the tests pass on
// any rank count. A live runtime is provided by the shared entry point
// (test_tim_main.cpp).

#include <cstdint>

#include <gtest/gtest.h>

#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include "tim_coms_infra.hpp"
#include "tim_coms_infra_C_API.h"

namespace {

TEST(Reductions, RanksAreInRange) {
    EXPECT_GE(TIM::npes(), 1);
    EXPECT_GE(TIM::pe(), 0);
    EXPECT_LT(TIM::pe(), TIM::npes());
    EXPECT_GE(TIM::root_pe(), 0);
    EXPECT_LT(TIM::root_pe(), TIM::npes());
}

TEST(Reductions, ExactlyOneRootPe) {
    int n_root = (TIM::pe() == TIM::root_pe()) ? 1 : 0;
    TIM::sum(n_root);
    EXPECT_EQ(n_root, 1);
}

TEST(Reductions, SumInt) {
    int one = 1;
    TIM::sum(one);
    EXPECT_EQ(one, TIM::npes());
}

TEST(Reductions, SumLongIsElementwise) {
    // Values above 2^53 check that the sum is done in integers, not doubles.
    constexpr amrex::Long big = (amrex::Long{1} << 60) + 1;
    amrex::Vector<amrex::Long> values{1, -2, (TIM::pe() == TIM::root_pe()) ? big : 0};
    TIM::sum(values);
    EXPECT_EQ(values[0], TIM::npes());
    EXPECT_EQ(values[1], -2 * TIM::npes());
    EXPECT_EQ(values[2], big);
}

TEST(Reductions, SumRealIsElementwise) {
    amrex::Vector<amrex::Real> values{0.25, 1.0};
    TIM::sum(values);
    EXPECT_EQ(values[0], 0.25 * TIM::npes());
    EXPECT_EQ(values[1], 1.0 * TIM::npes());
}

TEST(Reductions, MaxRealIsElementwise) {
    using namespace amrex::literals;
    const bool root = (TIM::pe() == TIM::root_pe());
    amrex::Vector<amrex::Real> values{1.0_rt, root ? 5.0_rt : 2.0_rt, root ? -3.0_rt : -1.0_rt};
    TIM::max(values);
    EXPECT_EQ(values[0], 1.0_rt);
    EXPECT_EQ(values[1], 5.0_rt);
    EXPECT_EQ(values[2], TIM::npes() > 1 ? -1.0_rt : -3.0_rt);
}

TEST(Reductions, EmptyListsAreNoOps) {
    amrex::Vector<amrex::Long> longs;
    amrex::Vector<amrex::Real> reals;
    TIM::sum(longs);
    TIM::sum(reals);
    TIM::max(reals);
    EXPECT_TRUE(longs.empty());
    EXPECT_TRUE(reals.empty());
}

TEST(ReductionsCApi, SumInt) {
    int one = 1;
    tim_sum_int_c(&one);
    EXPECT_EQ(one, TIM::npes());
}

TEST(ReductionsCApi, SumInt64IsElementwiseAndStopsAtCount) {
    // Values above 2^53 check that the sum is done in integers, not doubles.
    constexpr std::int64_t big = (std::int64_t{1} << 60) + 1;
    const bool root = (TIM::pe() == TIM::root_pe());
    std::int64_t values[4] = {1, -2, root ? big : 0, 99};
    tim_sum_int64_c(values, 3);  // The last value is not reduced.
    EXPECT_EQ(values[0], TIM::npes());
    EXPECT_EQ(values[1], -2 * TIM::npes());
    EXPECT_EQ(values[2], big);
    EXPECT_EQ(values[3], 99);
}

TEST(ReductionsCApi, MaxDoubleIsElementwiseAndStopsAtCount) {
    const bool root = (TIM::pe() == TIM::root_pe());
    double values[4] = {1.0, root ? 5.0 : 2.0, root ? -3.0 : -1.0, 42.0};
    tim_max_double_c(values, 3);  // The last value is not reduced.
    EXPECT_EQ(values[0], 1.0);
    EXPECT_EQ(values[1], 5.0);
    EXPECT_EQ(values[2], TIM::npes() > 1 ? -1.0 : -3.0);
    EXPECT_EQ(values[3], 42.0);
}

TEST(ReductionsCApi, ZeroCountsAreNoOps) {
    std::int64_t longs[1] = {7};
    double reals[1] = {7.0};
    tim_sum_int64_c(longs, 0);
    tim_max_double_c(reals, 0);
    EXPECT_EQ(longs[0], 7);
    EXPECT_EQ(reals[0], 7.0);
}

// A negative count aborts through TIM::abort (returning early on it would leave
// the other ranks hanging in the collective). That is not checked here: MPI is
// live in this executable, and MPI_Abort from a death test's forked child can
// take down the whole job.

}  // namespace
