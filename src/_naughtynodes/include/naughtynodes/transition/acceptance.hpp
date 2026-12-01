#pragma once

#include <naughtynodes/foundation/budget.hpp>

#include <optional>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace naughtynodes::transition {

struct Step {
    std::uint64_t source, target;
    std::optional<std::uint32_t> input;
};

struct AcceptanceResult {
    bool accepted;
    foundation::Usage usage;
};

// The traversal has no storage policy. Machine views and encoded tables provide
// separate, native batch expansion implementations; neither IR imports the other.
template <typename Final, typename Edges>
bool accepts(const std::vector<std::uint32_t>& word, std::uint32_t domain_size, std::uint64_t initial,
             Final is_final, Edges edges, foundation::Budget& budget) {
    budget.step();
    for (std::size_t position = 0; position < word.size(); ++position) {
        budget.location().position = position;
        const auto symbol = word[position];
        budget.step();
        if (symbol >= domain_size) throw foundation::ExecutionError("Symbol is outside the input domain.", budget.usage(), budget.location(), "input-domain");
    }
    budget.location().position.reset();
    using States = std::unordered_set<std::uint64_t>;
    auto insert = [&](States& states, std::uint64_t state) {
        if (states.contains(state)) return false;
        // Report logical records and links, independently of allocator capacity.
        budget.allocate(sizeof(std::uint64_t) + 2 * sizeof(void*));
        states.insert(state);
        return true;
    };
    auto close = [&](States& states) {
        budget.step(states.size());
        budget.allocate(states.size() * sizeof(std::uint64_t));
        std::vector<std::uint64_t> pending(states.begin(), states.end());
        for (std::size_t i = 0; i < pending.size(); ++i) {
            budget.step();
            edges(pending[i], [&](std::optional<std::uint32_t> input, std::uint64_t target) {
                budget.step();
                if (!input && insert(states, target)) {
                    budget.allocate(sizeof(std::uint64_t));
                    pending.push_back(target);
                }
            });
        }
    };
    States active;
    insert(active, initial);
    close(active);
    for (auto symbol : word) {
        budget.step();
        States next;
        for (auto state : active) {
            budget.step();
            edges(state, [&](std::optional<std::uint32_t> input, std::uint64_t target) {
                budget.step();
                if (input && *input == symbol) insert(next, target);
            });
        }
        if (next.empty()) return false;
        close(next);
        active.swap(next);
    }
    for (auto state : active) {
        budget.step();
        if (is_final(state)) return true;
    }
    return false;
}

} // namespace naughtynodes::transition
