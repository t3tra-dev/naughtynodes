#include <naughtynodes/machine/storage.hpp>

#include <algorithm>
#include <deque>
#include <limits>
#include <map>
#include <set>
#include <unordered_map>
#include <utility>

namespace naughtynodes::machine {
namespace {

struct Graph {
    std::vector<std::uint8_t> finals;
    std::vector<TransitionRecord> edges;
};

// Query-local subset construction shared by determinization and equivalence.
// Only reachable epsilon-closed sets and actually occurring input labels are expanded.
class Subsets {
public:
    using Id = std::uint32_t;
    using Configs = std::vector<std::uint64_t>;
    using Row = std::map<std::uint32_t, Id>;

    Subsets(const FiniteAcceptor& source, Query& query) : source_(source), query_(query) {
        intern({source.initial()}); // The initial subset always has ID 0, even for the empty language.
    }
    Subsets(const Subsets&) = delete;
    Subsets& operator=(const Subsets&) = delete;

    std::size_t size() const noexcept { return nodes_.size(); }
    bool final(Id id) const { return nodes_[id].accepting; }
    Id empty() { return intern({}); }

    const Row& row(Id id) {
        auto& node = nodes_[id];
        if (node.row) return *node.row;
        query_.budget.step();
        std::map<std::uint32_t, Configs> destinations;
        for (auto state : *node.configs) {
            query_.budget.step();
            for (const auto& edge : query_.row(source_, state)) {
                query_.budget.step();
                if (edge.input) destinations[*edge.input].push_back(edge.target);
            }
        }
        Row result;
        for (auto& [symbol, seeds] : destinations) {
            query_.budget.step();
            query_.budget.transition();
            result.emplace(symbol, intern(std::move(seeds)));
        }
        // deque preserves references while intern() appends other subsets.
        node.row = std::move(result);
        return *node.row;
    }

private:
    Id intern(Configs seeds) {
        query_.budget.step();
        std::set<std::uint64_t> closed;
        Configs pending;
        auto discover = [&](std::uint64_t state) {
            query_.budget.step();
            if (closed.insert(state).second) pending.push_back(state);
        };
        for (auto state : seeds) discover(state);
        for (std::size_t i = 0; i < pending.size(); ++i) {
            query_.budget.step();
            for (const auto& edge : query_.row(source_, pending[i])) {
                query_.budget.step();
                if (!edge.input) discover(edge.target);
            }
        }
        query_.budget.step(closed.size());
        Configs configs(closed.begin(), closed.end());
        const auto found = ids_.find(configs);
        if (found != ids_.end()) return found->second;
        if (nodes_.size() >= std::numeric_limits<Id>::max()) {
            throw foundation::ResourceLimit("Subset construction exceeds the native state ID space.", query_.budget.usage());
        }
        query_.budget.state();
        bool accepting = false;
        for (auto state : configs) {
            query_.budget.step();
            if (query_.final(source_, state)) { accepting = true; break; }
        }
        const auto id = static_cast<Id>(nodes_.size());
        const auto entry = ids_.emplace(std::move(configs), id).first;
        // The map owns each canonical set once. Its keys remain stable across insertions.
        nodes_.push_back({&entry->first, accepting, {}});
        return id;
    }

    struct Node {
        const Configs* configs;
        bool accepting;
        std::optional<Row> row;
    };
    const FiniteAcceptor& source_;
    Query& query_;
    std::map<Configs, Id> ids_;
    std::deque<Node> nodes_;
};

Graph reachable(const FiniteAcceptor& source, Query& query) {
    Graph graph;
    std::unordered_map<std::uint64_t, StateId> ids;
    std::vector<std::uint64_t> pending;
    auto intern = [&](std::uint64_t state) {
        auto found = ids.find(state);
        if (found != ids.end()) return found->second;
        if (ids.size() >= std::numeric_limits<std::uint32_t>::max()) {
            throw foundation::ResourceLimit("Materialization exceeds the native state ID space.", query.budget.usage());
        }
        query.budget.state();
        const StateId id{static_cast<std::uint32_t>(ids.size())};
        ids.emplace(state, id);
        pending.push_back(state);
        graph.finals.push_back(query.final(source, state));
        return id;
    };
    intern(source.initial());
    for (std::size_t i = 0; i < pending.size(); ++i) {
        query.budget.step();
        const auto state = pending[i];
        for (const auto& edge : query.row(source, state)) {
            query.budget.step();
            const auto target = intern(edge.target);
            query.budget.transition();
            graph.edges.push_back({StateId{static_cast<std::uint32_t>(i)}, target,
                                   edge.input ? std::optional{SymbolId{*edge.input}} : std::nullopt});
        }
    }
    return graph;
}

StorageResult finish(const FiniteAcceptor& source, Graph graph, foundation::Budget& budget) {
    budget.step(graph.finals.size() + graph.edges.size());
    auto usage = budget.usage();
    // The caller accounts for the returned immutable storage by its resource identity.
    // All other temporary/view expansion work remains in usage.
    usage.states -= graph.finals.size();
    usage.transitions -= graph.edges.size();
    auto result = AcceptorStorage::from_records(source.context(), foundation::TypeId{source.domain_id()},
        source.domain_size(), StateId{0}, std::move(graph.finals), std::move(graph.edges));
    return {std::move(result), usage};
}

} // namespace

StorageResult materialize(std::shared_ptr<FiniteAcceptor> source, foundation::Limits limits) {
    if (!source) throw foundation::ExecutionError("Missing finite acceptor.", {});
    if (auto ready = std::dynamic_pointer_cast<AcceptorStorage>(source)) return {ready, {}};
    foundation::Budget budget(limits);
    Query query(budget);
    return finish(*source, reachable(*source, query), budget);
}

StorageResult determinize(std::shared_ptr<FiniteAcceptor> source, foundation::Limits limits) {
    if (!source) throw foundation::ExecutionError("Missing finite acceptor.", {});
    foundation::Budget budget(limits);
    Query query(budget);
    Subsets subsets(*source, query);
    Graph graph;
    for (std::size_t i = 0; i < subsets.size(); ++i) {
        budget.step();
        budget.state();
        const auto state = static_cast<Subsets::Id>(i);
        graph.finals.push_back(subsets.final(state));
        for (const auto& [symbol, target] : subsets.row(state)) {
            budget.step();
            budget.transition();
            graph.edges.push_back({StateId{state}, StateId{target}, SymbolId{symbol}});
        }
    }
    // Missing transitions stay implicit: no explicit rejecting sink is required.
    return finish(*source, std::move(graph), budget);
}

EquivalenceResult equivalent(const FiniteAcceptor& left, const FiniteAcceptor& right, foundation::Limits limits) {
    if (left.context_id() != right.context_id() || left.domain_id() != right.domain_id()) {
        throw foundation::ExecutionError("Equivalence domains and contexts must match.", {});
    }
    foundation::Budget budget(limits);
    Query query(budget);
    Subsets lhs(left, query), rhs(right, query);
    using Pair = std::pair<Subsets::Id, Subsets::Id>;
    struct Node {
        Pair states;
        std::size_t parent;
        std::uint32_t symbol;
    };
    std::map<Pair, std::size_t> visited;
    std::vector<Node> pending;
    auto discover = [&](Pair states, std::size_t parent, std::uint32_t symbol) {
        budget.step();
        if (visited.contains(states)) return;
        budget.state();
        visited.emplace(states, pending.size());
        pending.push_back({states, parent, symbol});
    };
    discover({0, 0}, 0, 0);
    for (std::size_t i = 0; i < pending.size(); ++i) {
        budget.step();
        const auto node = pending[i];
        const auto [l, r] = node.states;
        const bool left_accepts = lhs.final(l), right_accepts = rhs.final(r);
        if (left_accepts != right_accepts) {
            std::vector<std::uint32_t> word;
            for (auto index = i; index != 0; index = pending[index].parent) {
                budget.step();
                word.push_back(pending[index].symbol);
            }
            std::reverse(word.begin(), word.end());
            return {std::move(word), left_accepts, right_accepts, budget.usage()};
        }
        const auto& left_row = lhs.row(l);
        const auto& right_row = rhs.row(r);
        auto a = left_row.begin(), b = right_row.begin();
        while (a != left_row.end() || b != right_row.end()) {
            budget.step();
            budget.transition();
            // The union of outgoing labels suffices; absent on both sides means rejection on both.
            if (b == right_row.end() || (a != left_row.end() && a->first < b->first)) {
                discover({a->second, rhs.empty()}, i, a->first);
                ++a;
            } else if (a == left_row.end() || b->first < a->first) {
                discover({lhs.empty(), b->second}, i, b->first);
                ++b;
            } else {
                discover({a->second, b->second}, i, a->first);
                ++a;
                ++b;
            }
        }
    }
    // Exhaustion, not bounded word sampling, establishes language equivalence.
    return {{}, false, false, budget.usage()};
}


} // namespace naughtynodes::machine
