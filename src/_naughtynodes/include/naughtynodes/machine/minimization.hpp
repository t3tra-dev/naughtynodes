#pragma once

#include <naughtynodes/machine/storage.hpp>

namespace naughtynodes::machine {

// A query-owned, validated finite graph, not an IR or a new automaton model.
// All algorithms implement minimum reachable partial Boolean DFA state count.
class DfaMinimization {
public:
    DfaMinimization(std::shared_ptr<FiniteAcceptor> source, foundation::Limits limits = {});
    std::uint64_t state_count() const noexcept { return rows_.size(); }
    std::uint64_t transition_count() const noexcept { return edges_; }
    std::uint32_t alphabet_size() const noexcept { return source_->domain_size(); }
    bool is_acyclic() const noexcept { return order_.size() == rows_.size(); }
    foundation::Usage usage() const noexcept { return usage_; }
    StorageResult hopcroft(foundation::Limits limits = {}) const;
    StorageResult unary(foundation::Limits limits = {}) const;
    StorageResult acyclic(foundation::Limits limits = {}) const;

private:
    struct Arc { std::uint32_t label, target; };
    StorageResult publish(const std::vector<std::uint32_t>& classes, foundation::Budget& budget) const;
    std::shared_ptr<FiniteAcceptor> source_;
    std::vector<std::vector<Arc>> rows_, incoming_;
    std::vector<std::uint8_t> finals_, productive_;
    // Successors precede predecessors; cyclic graphs leave some states unordered.
    std::vector<std::uint32_t> order_;
    std::uint64_t edges_ = 0;
    foundation::Usage usage_;
};

} // namespace naughtynodes::machine
