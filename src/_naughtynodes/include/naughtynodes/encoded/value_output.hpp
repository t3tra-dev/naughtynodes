#pragma once

#include <naughtynodes/foundation/context.hpp>
#include <naughtynodes/encoded/scalar.hpp>
#include <memory>
#include <optional>
#include <vector>

namespace naughtynodes::encoded {

struct ValueRule {
    std::uint32_t source, target, guard;
    std::vector<std::uint32_t> updates, emission;
};
struct ValueOutputResult {
    std::optional<std::vector<foundation::Integer>> output;
    foundation::Usage usage;
};

// Real-time word observation over the shared scalar program.
class ValueOutputTable final {
public:
    ValueOutputTable(std::shared_ptr<foundation::Context>, std::uint32_t domain, std::uint32_t initial,
        std::vector<foundation::Integer> fields, bool priority,
        ScalarProgram, std::uint32_t output_kind, std::uint32_t terminal, std::vector<ValueRule>,
        std::vector<std::optional<std::vector<std::uint32_t>>> finals);
    std::uint64_t identity() const noexcept { return identity_; }
    std::uint64_t context_id() const noexcept { return context_->identity(); }
    std::uint32_t domain_id() const noexcept { return domain_; }
    std::uint64_t location_count() const noexcept { return finals_.size(); }
    std::uint64_t transition_count() const noexcept { return rules_.size(); }
    std::uint64_t byte_count() const;
    const ScalarProgram& program() const noexcept { return program_; }
    bool priority() const noexcept { return priority_; }
    std::uint32_t output_kind() const noexcept { return output_kind_; }
    std::uint32_t initial() const noexcept { return initial_; }
    std::uint32_t terminal() const noexcept { return terminal_; }
    const std::vector<foundation::Integer>& fields() const noexcept { return fields_; }
    const std::vector<ValueRule>& rules() const noexcept { return rules_; }
    const std::vector<std::optional<std::vector<std::uint32_t>>>& finals() const noexcept { return finals_; }
    static std::uint64_t storage_size(std::uint64_t fields, std::uint64_t instructions,
        std::uint64_t locations, std::uint64_t rules, std::uint64_t roots, std::uint64_t integer_bytes);
    ValueOutputResult run(const std::vector<foundation::Integer>&, foundation::Limits = {}) const;
private:
    friend class ValueOutputCursor;
    std::optional<std::vector<foundation::Integer>> advance(std::uint32_t& location,
        std::vector<foundation::Integer>& fields, const foundation::Integer* event,
        ScalarEvaluation&, foundation::Budget&) const;
    std::shared_ptr<foundation::Context> context_;
    std::uint64_t identity_;
    std::uint32_t domain_, initial_, terminal_, output_kind_;
    std::vector<foundation::Integer> fields_;
    bool priority_;
    ScalarProgram program_;
    std::vector<ValueRule> rules_;
    std::vector<std::vector<std::uint32_t>> rows_;
    std::vector<std::optional<std::vector<std::uint32_t>>> finals_;
};

// Mutable query state owns its immutable program; failure closes the query.
class ValueOutputCursor final {
public:
    ValueOutputCursor(std::shared_ptr<const ValueOutputTable>, foundation::Limits = {});
    foundation::Usage initial_usage() const noexcept { return initial_usage_; }
    bool closed() const noexcept { return closed_; }
    ValueOutputResult step(const foundation::Integer&, foundation::Limits = {});
    ValueOutputResult finish(foundation::Limits = {});
    void close() noexcept { closed_ = true; fields_.clear(); }
private:
    ValueOutputResult advance(const foundation::Integer*, foundation::Limits);
    std::shared_ptr<const ValueOutputTable> table_;
    std::vector<foundation::Integer> fields_;
    std::uint32_t location_;
    std::uint64_t position_ = 0;
    bool closed_ = false;
    foundation::Usage initial_usage_;
};
}
