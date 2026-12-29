/**
 * @file tim_iosystem.cpp
 * @brief Implementation of TIM::IoSystem.
 */

#include "io/tim_iosystem.hpp"

#include <utility>

namespace TIM {

IoSystem::IoSystem(const MPI_Comm comm, const pio::IoSystemOptions& options)
    : id_(pio::init_io_system(comm, options)) {}

IoSystem::~IoSystem() {
    if (id_ != pio::IoSystemId{}) {
        pio::free_io_system(id_);
    }
}

IoSystem::IoSystem(IoSystem&& other) noexcept : id_(std::exchange(other.id_, pio::IoSystemId{})) {}

}  // namespace TIM
