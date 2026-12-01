#pragma once

#include <naughtynodes/foundation/budget.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace naughtynodes::foundation {

// The small arithmetic atom needed by counters and natural weights. Canonical
// signed magnitude, little-endian base 2^32; no Python or external bigint dependency.
class Integer {
public:
    Integer() = default;
    explicit Integer(std::uint32_t value);
    Integer(bool negative, std::vector<std::uint32_t> limbs);
    bool negative() const noexcept { return negative_; }
    bool zero() const noexcept { return limbs_.empty(); }
    const std::vector<std::uint32_t>& limbs() const noexcept { return limbs_; }
    std::uint64_t byte_count() const noexcept { return limbs_.size() * sizeof(std::uint32_t); }
    std::size_t hash() const noexcept { return hash_; }
    bool operator==(const Integer&) const = default;
    Integer copy(Budget&) const;
    int compare(const Integer&, Budget&) const;
    Integer add(const Integer&, Budget&) const;
    Integer subtract(const Integer&, Budget&) const;
    Integer multiply(const Integer&, Budget&) const;

private:
    int magnitude_compare(const Integer&) const noexcept;
    Integer combine(const Integer&, bool subtract, Budget&) const;
    void normalize();
    bool negative_ = false;
    std::vector<std::uint32_t> limbs_;
    std::size_t hash_ = 0;
};

} // namespace naughtynodes::foundation
