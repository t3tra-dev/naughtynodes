#pragma once

#include <naughtynodes/foundation/budget.hpp>
#include <optional>
#include <vector>

namespace naughtynodes::transition {
struct TransductionResult {
    std::optional<std::vector<std::uint32_t>> output;
    foundation::Usage usage;
};
} // namespace naughtynodes::transition
