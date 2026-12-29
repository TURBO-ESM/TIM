// Tests of TIM::IoSystem, and of how TIM::pio passes IoSystemOptions to PIO. They run on any number of MPI ranks.

#include <gtest/gtest.h>
#include <mpi.h>
#include <pio.h>

#include <algorithm>
#include <cstdio>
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

// The numbers of the PIO I/O systems in this process. PIO numbers them k << 16
// by their place in a list. The lookup needs no MPI, so it works after
// MPI_Finalize.
std::vector<int> pio_io_systems() {
    std::vector<int> ids;
    for (int k = 1; k <= 64; ++k) {
        if (pio_get_iosystem_from_id(k << 16) != nullptr) {
            ids.push_back(k << 16);
        }
    }
    return ids;
}

}  // namespace

// A moved-from IoSystem frees nothing, so the I/O system is freed once.
TEST(IoSystem, MovingLeavesTheSourceEmpty) {
    std::optional<TIM::IoSystem> source(std::in_place, MPI_COMM_WORLD);
    const tp::IoSystemId id = source->id();
    const TIM::IoSystem target(std::move(*source));
    EXPECT_EQ(target.id(), id);
    EXPECT_EQ(source->id(), tp::IoSystemId{});
    const std::vector<int> before = pio_io_systems();
    source.reset();
    EXPECT_EQ(pio_io_systems(), before);
}

// I/O systems may be destroyed in any order. Here a newer one exists only on
// compute rank 0, yet every compute rank keeps PIO's copy of the older one,
// because PIO frees it with collective MPI calls. The next one gets an unused
// number.
TEST(IoSystem, DestroyedInAnyOrder) {
    std::optional<TIM::IoSystem> older(std::in_place, MPI_COMM_WORLD);
    const int older_pio = pio_io_systems().back();
    MPI_Comm first = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, rank == 0 ? 0 : MPI_UNDEFINED, rank, &first);
    std::optional<TIM::IoSystem> newer;
    if (first != MPI_COMM_NULL) {
        newer.emplace(first);
        MPI_Comm_free(&first);
    }
    older.reset();
    EXPECT_NE(pio_get_iosystem_from_id(older_pio), nullptr);
    newer.reset();
    const TIM::IoSystem next(MPI_COMM_WORLD);  // aborts if its number is in use
}

// Another user of PIO makes an I/O system after TIM's. TIM keeps PIO's copy of
// its own until MPI_Finalize, so PIO reuses no number in use.
TEST(IoSystem, SharesPioWithAnotherUser) {
    std::optional<TIM::IoSystem> mine(std::in_place, MPI_COMM_WORLD);
    int theirs = -1;
    ASSERT_EQ(PIOc_Init_Intracomm(MPI_COMM_WORLD, 1, 1, 0, PIO_REARR_BOX, &theirs), PIO_NOERR);
    mine.reset();
    {
        const TIM::IoSystem next(MPI_COMM_WORLD);  // aborts if its number is in use
    }
    ASSERT_EQ(PIOc_free_iosystem(theirs), PIO_NOERR);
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
        {{.io_rank_stride = n_ranks}, 1, n_ranks},
    };
    for (const Case& c : cases) {
        const TIM::IoSystem io_system(MPI_COMM_WORLD, c.options);
        const iosystem_desc_t* pio = pio_get_iosystem_from_id(pio_io_systems().back());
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
    // MPI_Finalize frees the PIO I/O systems that TIM held.
    if (!pio_io_systems().empty()) {
        std::fprintf(stderr, "PIO still holds I/O systems after MPI_Finalize.\n");
        return 1;
    }
    return result;
}
