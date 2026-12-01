#pragma once

#include <naughtynodes/foundation/context.hpp>
#include <naughtynodes/transition/transduction.hpp>
#include <memory>

namespace naughtynodes::encoded {
struct TransducerTableStep {
    std::uint32_t state;
    std::optional<std::vector<std::uint32_t>> output;
    foundation::Usage usage;
};
class TransducerTable {
public:
    TransducerTable(std::shared_ptr<foundation::Context> context, std::uint32_t input_domain, std::uint32_t output_domain,
        std::uint32_t initial, std::vector<std::uint64_t> offsets, std::vector<std::uint32_t> targets,
        std::vector<std::uint32_t> inputs, std::vector<std::uint8_t> finals,
        std::vector<std::uint64_t> emission_offsets, std::vector<std::uint32_t> emissions,
        std::vector<std::uint64_t> final_offsets, std::vector<std::uint32_t> final_outputs);
    std::uint64_t identity() const noexcept { return identity_; }
    std::uint64_t context_id() const noexcept { return context_->identity(); }
    std::uint32_t domain_id() const noexcept { return input_; }
    std::uint32_t output_domain_id() const noexcept { return output_; }
    std::uint64_t state_count() const noexcept { return finals_.size(); }
    std::uint64_t transition_count() const noexcept { return targets_.size(); }
    static std::uint64_t storage_size(std::uint64_t states, std::uint64_t transitions, std::uint64_t symbols);
    std::uint64_t byte_count() const noexcept;
    std::uint32_t initial() const noexcept { return initial_; }
    const auto& inputs() const noexcept { return inputs_; }
    const auto& targets() const noexcept { return targets_; }
    const auto& finals() const noexcept { return finals_; }
    const auto& offsets() const noexcept { return offsets_; }
    const auto& emission_offsets() const noexcept { return emission_offsets_; }
    const auto& final_offsets() const noexcept { return final_offsets_; }
    const auto& emissions() const noexcept { return emissions_; }
    const auto& final_outputs() const noexcept { return final_outputs_; }
    transition::TransductionResult run(const std::vector<std::uint32_t>& word, foundation::Limits limits = {}) const;
    TransducerTableStep step(std::uint32_t state, std::uint32_t symbol, foundation::Limits = {}) const;
    transition::TransductionResult terminal(std::uint32_t state, foundation::Limits = {}) const;
private:
    bool advance(std::uint32_t& state, std::optional<std::uint32_t> symbol,
        std::vector<std::uint32_t>& output, foundation::Budget&) const;
    std::shared_ptr<foundation::Context> context_;
    std::uint32_t input_, output_, initial_, domain_size_;
    std::uint64_t identity_;
    std::vector<std::uint64_t> offsets_, emission_offsets_, final_offsets_;
    std::vector<std::uint32_t> targets_, inputs_, emissions_, final_outputs_;
    std::vector<std::uint8_t> finals_;
};
struct TransducerTableResult {
    std::shared_ptr<TransducerTable> table;
    foundation::Usage usage;
};
} // namespace naughtynodes::encoded
