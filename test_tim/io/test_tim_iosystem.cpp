// Tests of TIM::IoSystem, and of how TIM::pio passes IoSystemOptions to PIO. They run on any number of MPI ranks.

#include <gtest/gtest.h>
#include <mpi.h>
#include <pio.h>

#include <algorithm>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "io/tim_iosystem.hpp"

// PIO's lookup of an I/O system's record by its id. libpioc exports it, but
// only PIO's internal header declares it.
extern "C" iosystem_desc_t* pio_get_iosystem_from_id(int iosysid);

namespace tp = TIM::pio;

namespace {

int rank = 0;
int n_ranks = 0;

// PIO's record of the only I/O system TIM holds, or null if TIM holds another
// number. PIO numbers I/O systems by their place in a list, after TIM's own
// I/O system for files opened alone.
const iosystem_desc_t* pio_record_of_only_io_system() {
    return pio_get_iosystem_from_id(3 << 16) == nullptr ? pio_get_iosystem_from_id(2 << 16) : nullptr;
}

}  // namespace

// A moved-from IoSystem frees nothing, so the I/O system is freed once.
TEST(IoSystem, MovingLeavesTheSourceEmpty) {
    std::optional<TIM::IoSystem> source(std::in_place, MPI_COMM_WORLD);
    const tp::IoSystemId id = source->id();
    const TIM::IoSystem target(std::move(*source));
    EXPECT_EQ(target.id(), id);
    EXPECT_EQ(source->id(), tp::IoSystemId{});
    source.reset();
    EXPECT_NE(pio_record_of_only_io_system(), nullptr);
}

// I/O systems may be destroyed in any order, here on different communicators,
// with another made in between. In the end PIO holds none of them.
TEST(IoSystem, DestroyedInAnyOrder) {
    MPI_Comm half = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, rank % 2, rank, &half);
    {
        std::optional<TIM::IoSystem> older(std::in_place, half);
        const TIM::IoSystem newer(MPI_COMM_WORLD);
        older.reset();
        const TIM::IoSystem next(MPI_COMM_WORLD);
    }
    MPI_Comm_free(&half);
    EXPECT_EQ(pio_get_iosystem_from_id(1 << 16), nullptr);
}

// Another user of PIO makes an I/O system after TIM's. TIM holds back PIO's
// free of its own while that one is alive, so PIO reuses no number in use.
TEST(IoSystem, SharesPioWithAnotherUser) {
    std::optional<TIM::IoSystem> mine(std::in_place, MPI_COMM_WORLD);
    int theirs = -1;
    ASSERT_EQ(PIOc_Init_Intracomm(MPI_COMM_WORLD, 1, 1, 0, PIO_REARR_BOX, &theirs), PIO_NOERR);
    mine.reset();
    {
        const TIM::IoSystem next(MPI_COMM_WORLD);  // aborts if its number is in use
    }
    ASSERT_EQ(PIOc_free_iosystem(theirs), PIO_NOERR);
    {
        // Making it frees what TIM still holds, so PIO holds only this one.
        const TIM::IoSystem last(MPI_COMM_WORLD);
        EXPECT_NE(pio_record_of_only_io_system(), nullptr);
    }
    EXPECT_EQ(pio_get_iosystem_from_id(1 << 16), nullptr);
}

// PIO gets the I/O ranks and flow control asked for, or the defaults.
TEST(IoSystem, OptionsReachPio) {
    struct Case {
        tp::IoSystemOptions options;
        int n_io_ranks;
        int stride;
    };
    const int n_default = std::clamp(n_ranks / 4, 1, 32);
    const int half = (n_ranks + 1) / 2;
    const std::vector<Case> cases = {
        {{}, n_default, n_ranks / n_default},
        {{.n_io_ranks = half,
          .to_io_ranks = {.max_pending = 64, .handshake = true},
          .from_io_ranks = {.max_pending = -1, .nonblocking_send = true}},
         half,
         n_ranks / half},
        {{.n_io_ranks = half, .io_rank_stride = 1}, half, 1},
    };
    for (const Case& c : cases) {
        const TIM::IoSystem io_system(MPI_COMM_WORLD, c.options);
        const iosystem_desc_t* pio = pio_record_of_only_io_system();
        ASSERT_NE(pio, nullptr);
        ASSERT_EQ(pio->num_iotasks, c.n_io_ranks);
        for (int k = 0; k < c.n_io_ranks; ++k) {
            EXPECT_EQ(pio->ioranks[k], k * c.stride);
        }
        const auto expect_flow = [](const rearr_comm_fc_opt_t& got, const tp::FlowControl& want) {
            EXPECT_EQ(got.max_pend_req, want.max_pending);
            EXPECT_EQ(got.hs, want.handshake);
            EXPECT_EQ(got.isend, want.nonblocking_send);
        };
        expect_flow(pio->rearr_opts.comp2io, c.options.to_io_ranks);
        expect_flow(pio->rearr_opts.io2comp, c.options.from_io_ranks);
    }
}

// An ensemble: each half of the compute ranks writes a file through its own
// I/O system, and two I/O systems on all of them read both files.
TEST(IoSystem, SeveralOnSplitCommunicators) {
    const int n_members = std::min(n_ranks, 2);
    const int member = rank * n_members / n_ranks;
    const auto path_of = [](const int m) {
        return "iosystem_member" + std::to_string(m) + "_np" + std::to_string(n_ranks) + ".nc";
    };
    const TIM::IoSystem all(MPI_COMM_WORLD);
    const TIM::IoSystem all_again(MPI_COMM_WORLD);
    {
        MPI_Comm member_comm = MPI_COMM_NULL;
        MPI_Comm_split(MPI_COMM_WORLD, member, rank, &member_comm);
        const TIM::IoSystem mine(member_comm);
        MPI_Comm_free(&member_comm);  // the I/O system keeps its own copy
        const tp::FileId out = tp::create_file(mine.id(), path_of(member), tp::FileFormat::Cdf2);
        const tp::VarId v = tp::define_variable(out, "v", tp::DataType::Int, std::vector<tp::DimId>{});
        tp::end_define(out);
        tp::write_region(v, {}, {}, std::vector<int>{member + 1});
        tp::close_file(out);
    }
    MPI_Barrier(MPI_COMM_WORLD);
    for (const TIM::IoSystem* reader : {&all, &all_again}) {
        for (int m = 0; m < n_members; ++m) {
            const std::optional<tp::FileId> in = tp::open_file(reader->id(), path_of(m), tp::Access::Read);
            ASSERT_TRUE(in);
            std::vector<int> got(1);
            tp::read_region(*tp::find_variable(*in, "v"), {}, {}, got);
            tp::close_file(*in);
            EXPECT_EQ(got[0], m + 1);
        }
    }
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &n_ranks);
    const int result = RUN_ALL_TESTS();
    MPI_Finalize();
    return result;
}
