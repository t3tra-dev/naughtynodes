#pragma once

#include <naughtynodes/foundation/context.hpp>
#include <naughtynodes/foundation/integer.hpp>

#include <memory>
#include <vector>

namespace naughtynodes::encoded {

struct WeightResult {
    foundation::Integer weight;
    foundation::Usage usage;
};

// Epsilon-free finite control, exact natural weights; duplicate arcs are retained.
class NaturalTable {
public:
    NaturalTable(std::shared_ptr<foundation::Context> context, std::uint32_t domain, std::uint32_t initial,
        std::vector<std::uint64_t> offsets, std::vector<std::uint32_t> targets, std::vector<std::uint32_t> inputs,
        std::vector<foundation::Integer> weights, std::vector<foundation::Integer> finals);
    std::uint64_t identity() const noexcept { return identity_; }
    std::uint64_t context_id() const noexcept { return context_->identity(); }
    std::uint32_t domain_id() const noexcept { return domain_; }
    std::uint64_t state_count() const noexcept { return finals_.size(); }
    std::uint64_t transition_count() const noexcept { return targets_.size(); }
    std::uint64_t byte_count() const noexcept;
    static std::uint64_t storage_size(std::uint32_t states, std::uint32_t transitions, std::uint64_t integer_bytes);
    WeightResult run(const std::vector<std::uint32_t>& word, foundation::Limits limits = {}) const;
private:
    std::shared_ptr<foundation::Context> context_;
    std::uint32_t domain_, domain_size_, initial_;
    std::uint64_t identity_;
    std::vector<std::uint64_t> offsets_;
    std::vector<std::uint32_t> targets_, inputs_;
    std::vector<foundation::Integer> weights_, finals_;
    std::vector<std::uint8_t> sorted_;
};

} // namespace naughtynodes::encoded
