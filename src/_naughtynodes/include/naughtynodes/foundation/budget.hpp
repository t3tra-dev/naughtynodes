#pragma once

#include <naughtynodes/foundation/diagnostics.hpp>

#include <cstdint>
#include <limits>
#include <optional>

namespace naughtynodes::foundation {

struct Limits {
    std::optional<std::uint64_t> operations, states, transitions, bytes;
};

class Budget {
public:
    explicit Budget(Limits limits = {}) : limits_(limits) {}
    void step(std::uint64_t count = 1) { add(used_.operations, count, limits_.operations, "operations"); }
    void state() { add(used_.states, 1, limits_.states, "states"); }
    void transition() { add(used_.transitions, 1, limits_.transitions, "transitions"); }
    // Cumulative reported allocations, not an allocator/peak-RSS measurement.
    void allocate(std::uint64_t bytes) { add(used_.bytes, bytes, limits_.bytes, "bytes"); }
    Usage usage() const noexcept { return used_; }
    FailureLocation& location() noexcept { return location_; }

private:
    void add(std::uint64_t& used, std::uint64_t count, std::optional<std::uint64_t> limit, const char* name) {
        const auto bound = limit.value_or(std::numeric_limits<std::uint64_t>::max());
        if (used > bound || count > bound - used) {
            throw ResourceLimit(std::string("Resource budget exceeded: native ") + name + ".", used_, location_);
        }
        used += count;
    }
    Limits limits_;
    Usage used_;
    FailureLocation location_;
};

} // namespace naughtynodes::foundation
