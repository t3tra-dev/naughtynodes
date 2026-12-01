#include <naughtynodes/foundation/integer.hpp>

#include <algorithm>
#include <utility>

namespace naughtynodes::foundation {

Integer::Integer(std::uint32_t value) {
    if (value) limbs_.push_back(value);
    normalize();
}
Integer::Integer(bool negative, std::vector<std::uint32_t> limbs)
    : negative_(negative), limbs_(std::move(limbs)) { normalize(); }

void Integer::normalize() {
    while (!limbs_.empty() && !limbs_.back()) limbs_.pop_back();
    if (limbs_.empty()) negative_ = false;
    hash_ = negative_ ? 1 : 0;
    for (auto limb : limbs_) hash_ ^= limb + std::size_t{0x9e3779b9} + (hash_ << 6) + (hash_ >> 2);
}

Integer Integer::copy(Budget& budget) const {
    budget.step(limbs_.size());
    budget.allocate(byte_count());
    return *this;
}

int Integer::magnitude_compare(const Integer& other) const noexcept {
    if (limbs_.size() != other.limbs_.size()) return limbs_.size() < other.limbs_.size() ? -1 : 1;
    for (auto i = limbs_.size(); i > 0; --i)
        if (limbs_[i - 1] != other.limbs_[i - 1]) return limbs_[i - 1] < other.limbs_[i - 1] ? -1 : 1;
    return 0;
}

int Integer::compare(const Integer& other, Budget& budget) const {
    budget.step(std::max(limbs_.size(), other.limbs_.size()));
    if (negative_ != other.negative_) return negative_ ? -1 : 1;
    return (negative_ ? -1 : 1) * magnitude_compare(other);
}

Integer Integer::combine(const Integer& other, bool subtract, Budget& budget) const {
    const auto size = std::max(limbs_.size(), other.limbs_.size());
    budget.step(size);
    const bool other_negative = other.negative_ != subtract;
    if (negative_ == other_negative) {
        budget.allocate((size + 1) * sizeof(std::uint32_t));
        std::vector<std::uint32_t> result(size + 1);
        std::uint64_t carry = 0;
        for (std::size_t i = 0; i < size; ++i) {
            const auto total = carry + (i < limbs_.size() ? limbs_[i] : 0) +
                std::uint64_t{i < other.limbs_.size() ? other.limbs_[i] : 0};
            result[i] = static_cast<std::uint32_t>(total);
            carry = total >> 32;
        }
        result[size] = static_cast<std::uint32_t>(carry);
        return Integer(negative_, std::move(result));
    }
    const auto order = magnitude_compare(other);
    if (!order) return Integer();
    const auto& large = order > 0 ? limbs_ : other.limbs_;
    const auto& small = order > 0 ? other.limbs_ : limbs_;
    budget.allocate(large.size() * sizeof(std::uint32_t));
    std::vector<std::uint32_t> result(large.size());
    std::uint64_t borrow = 0;
    for (std::size_t i = 0; i < large.size(); ++i) {
        const auto part = borrow + std::uint64_t{i < small.size() ? small[i] : 0};
        result[i] = static_cast<std::uint32_t>(std::uint64_t{large[i]} - part);
        borrow = std::uint64_t{large[i]} < part;
    }
    return Integer(order > 0 ? negative_ : other_negative, std::move(result));
}

Integer Integer::add(const Integer& other, Budget& budget) const { return combine(other, false, budget); }
Integer Integer::subtract(const Integer& other, Budget& budget) const { return combine(other, true, budget); }

Integer Integer::multiply(const Integer& other, Budget& budget) const {
    if (zero() || other.zero()) return Integer();
    budget.allocate((limbs_.size() + other.limbs_.size()) * sizeof(std::uint32_t));
    std::vector<std::uint32_t> result(limbs_.size() + other.limbs_.size());
    for (std::size_t i = 0; i < limbs_.size(); ++i) {
        budget.step(other.limbs_.size());
        std::uint64_t carry = 0;
        for (std::size_t j = 0; j < other.limbs_.size(); ++j) {
            // (2^32-1)^2 + (2^32-1) + (2^32-1) fits uint64 exactly.
            const auto total = std::uint64_t{limbs_[i]} * other.limbs_[j] + result[i + j] + carry;
            result[i + j] = static_cast<std::uint32_t>(total);
            carry = total >> 32;
        }
        result[i + other.limbs_.size()] = static_cast<std::uint32_t>(carry);
    }
    return Integer(negative_ != other.negative_, std::move(result));
}

} // namespace naughtynodes::foundation
