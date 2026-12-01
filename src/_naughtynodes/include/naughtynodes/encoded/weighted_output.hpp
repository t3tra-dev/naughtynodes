#pragma once

#include <naughtynodes/foundation/context.hpp>
#include <naughtynodes/foundation/integer.hpp>
#include <memory>
#include <map>
#include <vector>

namespace naughtynodes::encoded {
struct WordWeight {
    std::vector<std::uint32_t> output;
    foundation::Integer weight;
};
struct WeightedOutputArc {
    std::uint32_t input, target;
    std::vector<std::uint32_t> output;
    foundation::Integer weight;
};
struct WeightedOutputResult {
    std::vector<WordWeight> outputs;
    foundation::Usage usage;
};

// Epsilon-free natural-weight transduction; aggregate by (config, output word).
class WeightedOutputTable {
public:
    WeightedOutputTable(std::shared_ptr<foundation::Context>, std::uint32_t domain, std::uint32_t output_domain,
        std::uint32_t initial, std::vector<std::vector<WeightedOutputArc>>, std::vector<std::vector<WordWeight>> finals);
    std::uint64_t identity() const noexcept { return identity_; }
    std::uint64_t context_id() const noexcept { return context_->identity(); }
    std::uint32_t domain_id() const noexcept { return domain_; }
    std::uint32_t output_domain_id() const noexcept { return output_domain_; }
    std::uint32_t initial() const noexcept { return initial_; }
    const std::vector<std::vector<WeightedOutputArc>>& rows() const noexcept { return rows_; }
    const std::vector<std::vector<WordWeight>>& finals() const noexcept { return finals_; }
    std::uint64_t state_count() const noexcept { return rows_.size(); }
    std::uint64_t transition_count() const noexcept;
    std::uint64_t byte_count() const noexcept;
    std::uint64_t terminal_count() const noexcept;
    static std::uint64_t storage_size(std::uint32_t states, std::uint32_t edges,
        std::uint64_t terminals, std::uint64_t symbols, std::uint64_t integer_bytes);
    WeightedOutputResult run(const std::vector<std::uint32_t>&, foundation::Limits = {}) const;
private:
    friend class WeightedOutputView;
    std::shared_ptr<foundation::Context> context_;
    std::uint32_t domain_, output_domain_, width_, initial_;
    std::uint64_t identity_;
    std::vector<std::vector<WeightedOutputArc>> rows_;
    std::vector<std::vector<WordWeight>> finals_;
};

// Flat immutable owners; a query visits only the config tuples it actually needs.
class WeightedOutputView {
public:
    explicit WeightedOutputView(std::vector<std::shared_ptr<const WeightedOutputTable>>);
    std::uint64_t identity() const noexcept { return identity_; }
    std::uint64_t context_id() const noexcept { return factors_.front()->context_id(); }
    std::uint32_t domain_id() const noexcept { return factors_.front()->domain_id(); }
    std::uint32_t output_domain_id() const noexcept { return factors_.back()->output_domain_id(); }
    std::uint64_t byte_count() const noexcept { return sizeof(*this) + factors_.size() * sizeof(factors_[0]); }
    const auto& factors() const noexcept { return factors_; }
    WeightedOutputResult run(const std::vector<std::uint32_t>&, foundation::Limits = {}) const;
private:
    std::uint64_t identity_;
    std::vector<std::shared_ptr<const WeightedOutputTable>> factors_;
};

struct WeightedConfigsResult {
    std::vector<std::uint32_t> configs;
    foundation::Usage usage;
};

// Request-local frontier. Providers supply only the rows requested by the last result.
// Config IDs are dense request-local handles, unrelated to the provider's storage size.
class WeightedOutputCursor {
public:
    explicit WeightedOutputCursor(std::uint32_t output_width) : output_width_(output_width) {}
    WeightedConfigsResult start(std::uint32_t initial, foundation::Limits = {});
    WeightedConfigsResult advance(std::uint32_t label, const std::vector<std::vector<WeightedOutputArc>>&,
                                 foundation::Limits = {});
    WeightedOutputResult finish(const std::vector<std::vector<WordWeight>>&, foundation::Limits = {});
private:
    using Frontier = std::map<std::pair<std::uint32_t, std::vector<std::uint32_t>>, foundation::Integer>;
    void validate(const std::vector<std::uint32_t>&, const foundation::Integer&, foundation::Budget&) const;
    WeightedConfigsResult publish(Frontier, foundation::Budget&);
    std::uint32_t output_width_;
    bool active_ = false;
    Frontier current_;
    std::vector<std::uint32_t> configs_;
};
} // namespace naughtynodes::encoded
