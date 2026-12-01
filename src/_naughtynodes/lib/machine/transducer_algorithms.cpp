#include <naughtynodes/machine/transducer.hpp>

#include <algorithm>
#include <deque>
#include <limits>
#include <tuple>

namespace naughtynodes::machine {
namespace {
using ConfigId = std::size_t;
constexpr auto missing = std::numeric_limits<ConfigId>::max();

void append(Word& target, const Word& suffix, foundation::Budget& budget) {
    budget.step(suffix.size());
    budget.allocate(sizeof(std::uint32_t) * suffix.size());
    target.insert(target.end(), suffix.begin(), suffix.end());
}
Word copy(const Word& word, foundation::Budget& budget) {
    Word result;
    append(result, word, budget);
    return result;
}
void push(Word& word, std::uint32_t symbol, foundation::Budget& budget) {
    budget.step();
    budget.allocate(sizeof(symbol));
    word.push_back(symbol);
}

struct Advance {
    ConfigId state;
    Word output;
};
struct Arc {
    std::uint32_t label;
    ConfigId target;
    Word output;
};
using Row = std::vector<Arc>;

// Read-only complete-config handles, local to one analysis. A shared definition
// can occur several times with different configs; equal immutable configs may
// share computation. No mutable execution stepper or Cartesian cardinality is
// used. All definition traversal and word propagation are iterative.
class Cursor {
    struct Config {
        const Transducer* source;
        ConfigId left, right;
    };
    using ConfigKey = std::tuple<std::uint64_t, ConfigId, ConfigId>;
    using Action = std::pair<ConfigId, std::optional<std::uint32_t>>;
    struct Cell {
        bool ready = false;
        std::optional<Advance> value;
    };
    using Cache = std::map<Action, Cell>;
    enum class Phase { Start, AwaitLeft, FeedRight, AwaitRight, AwaitTerminal };
    struct Work {
        Cache::iterator cell;
        Action dependency{};
        Phase phase = Phase::Start;
        ConfigId left = 0, right = 0;
        const Word* input = nullptr;
        std::size_t next = 0;
        Word output{};
    };
    foundation::Budget& budget_;
    std::deque<Config> configs_;
    std::map<ConfigKey, ConfigId> ids_;
    std::map<std::uint64_t, ConfigId> initial_;
    Cache cache_;
    std::map<ConfigId, Row> rows_;

    ConfigId intern(const Transducer& source, ConfigId left, ConfigId right = 0) {
        budget_.step();
        const ConfigKey key{source.identity(), left, right};
        if (auto found = ids_.find(key); found != ids_.end())
            return found->second;
        budget_.state();
        budget_.allocate(sizeof(Config) + sizeof(decltype(ids_)::value_type) + 3 * sizeof(void*));
        const auto id = configs_.size();
        configs_.push_back({&source, left, right});
        ids_.emplace(key, id);
        return id;
    }
    Cache::iterator action(Action key) {
        budget_.step();
        if (auto found = cache_.find(key); found != cache_.end())
            return found;
        budget_.allocate(sizeof(Cache::value_type) + 3 * sizeof(void*));
        return cache_.emplace(key, Cell{}).first;
    }
    const std::optional<Advance>& evaluate(Action key) {
        auto result = action(key);
        if (result->second.ready)
            return result->second.value;
        budget_.allocate(sizeof(Work));
        std::deque<Work> pending{{result}};
        while (!pending.empty()) {
            budget_.step();
            auto& work = pending.back();
            const auto [id, event] = work.cell->first;
            const auto& config = configs_[id];
            auto finish = [&](std::optional<Advance> value) {
                work.cell->second = {true, std::move(value)};
                pending.pop_back();
            };
            auto depend = [&](Action next, Phase phase) {
                work.dependency = next;
                work.phase = phase;
                auto cell = action(next);
                if (!cell->second.ready) {
                    budget_.allocate(sizeof(Work));
                    pending.push_back({cell});
                }
            };
            if (work.phase == Phase::Start) {
                if (const auto* table = dynamic_cast<const TransducerStorage*>(config.source)) {
                    const auto q = static_cast<std::uint32_t>(config.left);
                    if (event) {
                        const auto& row = table->row(q);
                        auto edge = row.find(*event);
                        if (edge == row.end()) {
                            finish({});
                            continue;
                        }
                        auto target = intern(*table, table->control().records()[edge->second].target.value);
                        finish(Advance{target, copy(table->emissions()[edge->second], budget_)});
                    } else if (table->control().finals()[q]) {
                        finish(Advance{id, copy(table->final_outputs()[q], budget_)});
                    } else
                        finish({});
                    continue;
                }
                depend({config.left, event}, Phase::AwaitLeft);
            } else if (work.phase == Phase::AwaitLeft) {
                const auto& left = cache_.at(work.dependency).value;
                if (!left) {
                    finish({});
                    continue;
                }
                work.left = left->state;
                work.right = config.right;
                work.input = &left->output;
                work.phase = Phase::FeedRight;
            } else if (work.phase == Phase::FeedRight) {
                if (work.next < work.input->size()) {
                    depend({work.right, (*work.input)[work.next]}, Phase::AwaitRight);
                } else if (!event) {
                    depend({work.right, std::nullopt}, Phase::AwaitTerminal);
                } else {
                    auto target = intern(*config.source, work.left, work.right);
                    finish(Advance{target, std::move(work.output)});
                }
            } else {
                const auto& right = cache_.at(work.dependency).value;
                if (!right) {
                    finish({});
                    continue;
                }
                append(work.output, right->output, budget_);
                if (work.phase == Phase::AwaitTerminal)
                    finish(Advance{id, std::move(work.output)});
                else {
                    work.right = right->state;
                    ++work.next;
                    work.phase = Phase::FeedRight;
                }
            }
        }
        return result->second.value;
    }

  public:
    explicit Cursor(foundation::Budget& budget) : budget_(budget) {}
    ConfigId initial(const Transducer& source) {
        using Work = std::pair<const Transducer*, bool>;
        budget_.allocate(sizeof(Work));
        std::vector<Work> pending{{&source, false}};
        while (!pending.empty()) {
            budget_.step();
            auto [current, expanded] = pending.back();
            pending.pop_back();
            if (initial_.contains(current->identity()))
                continue;
            ConfigId id;
            if (const auto* table = dynamic_cast<const TransducerStorage*>(current)) {
                id = intern(*table, table->initial());
            } else if (const auto* composed = dynamic_cast<const TransducerComposition*>(current)) {
                if (!expanded) {
                    budget_.allocate(3 * sizeof(Work));
                    pending.emplace_back(current, true);
                    pending.emplace_back(composed->right().get(), false);
                    pending.emplace_back(composed->left().get(), false);
                    continue;
                }
                id = intern(*current, initial_.at(composed->left()->identity()),
                            initial_.at(composed->right()->identity()));
            } else
                throw foundation::ExecutionError("Unknown transducer representation.", budget_.usage());
            budget_.allocate(sizeof(decltype(initial_)::value_type) + 3 * sizeof(void*));
            initial_.emplace(current->identity(), id);
        }
        return initial_.at(source.identity());
    }
    const std::optional<Advance>& terminal(ConfigId id) { return evaluate({id, std::nullopt}); }
    const Row& successors(ConfigId id) {
        if (auto found = rows_.find(id); found != rows_.end())
            return found->second;
        auto leaf = id;
        while (!dynamic_cast<const TransducerStorage*>(configs_[leaf].source)) {
            budget_.step();
            leaf = configs_[leaf].left;
        }
        const auto& config = configs_[leaf];
        const auto& table = static_cast<const TransducerStorage&>(*config.source);
        Row row;
        for (const auto& [label, _] : table.row(static_cast<std::uint32_t>(config.left))) {
            const auto& next = evaluate({id, label});
            if (!next)
                continue;
            budget_.transition();
            budget_.allocate(sizeof(Arc));
            row.push_back({label, next->state, copy(next->output, budget_)});
        }
        budget_.allocate(sizeof(decltype(rows_)::value_type) + 3 * sizeof(void*));
        return rows_.emplace(id, std::move(row)).first->second;
    }
    std::optional<Word> run(ConfigId id, const Word& word) {
        Word output;
        for (auto symbol : word) {
            const auto& next = evaluate({id, symbol});
            if (!next)
                return {};
            append(output, next->output, budget_);
            id = next->state;
        }
        const auto& final = terminal(id);
        if (!final)
            return {};
        append(output, final->output, budget_);
        return output;
    }
};

using Delay = std::pair<Word, Word>;
Delay extend(const Delay& before, const Word& left, const Word& right, foundation::Budget& budget) {
    Delay result{copy(before.first, budget), copy(before.second, budget)};
    append(result.first, left, budget);
    append(result.second, right, budget);
    budget.step(result.first.size() + result.second.size());
    std::size_t common = 0;
    while (common < result.first.size() && common < result.second.size() &&
           result.first[common] == result.second[common])
        ++common;
    result.first.erase(result.first.begin(), result.first.begin() + common);
    result.second.erase(result.second.begin(), result.second.begin() + common);
    return result;
}
} // namespace

TransducerStorageResult materialize_transducer(std::shared_ptr<Transducer> source, foundation::Limits limits) {
    if (!source)
        throw foundation::ExecutionError("Missing transducer.", {});
    if (auto storage = std::dynamic_pointer_cast<TransducerStorage>(source))
        return {storage, {}};
    foundation::Budget budget(limits);
    Cursor cursor(budget);
    const auto start = cursor.initial(*source);
    std::map<ConfigId, StateId> ids;
    std::vector<ConfigId> pending;
    std::vector<std::uint8_t> finals;
    std::vector<TransitionRecord> edges;
    std::vector<Word> emissions, final_outputs;
    const auto base = AcceptorStorage::storage_size(0, 0) + TransducerStorage::storage_size(0, 0, 0);
    const auto state_bytes = AcceptorStorage::storage_size(1, 0) + TransducerStorage::storage_size(1, 0, 0) - base;
    const auto edge_bytes = AcceptorStorage::storage_size(0, 1) + TransducerStorage::storage_size(0, 1, 0) - base;
    budget.allocate(base);
    auto intern = [&](ConfigId config) {
        if (auto found = ids.find(config); found != ids.end())
            return found->second;
        if (pending.size() >= std::numeric_limits<std::uint32_t>::max())
            throw foundation::ResourceLimit("Composition exceeds the native state ID space.", budget.usage());
        budget.state();
        budget.allocate(state_bytes + sizeof(ConfigId) + sizeof(decltype(ids)::value_type) + 3 * sizeof(void*));
        StateId id{static_cast<std::uint32_t>(pending.size())};
        ids.emplace(config, id);
        pending.push_back(config);
        return id;
    };
    intern(start);
    for (std::size_t i = 0; i < pending.size(); ++i) {
        budget.step();
        const auto config = pending[i];
        const auto& terminal = cursor.terminal(config);
        finals.push_back(terminal.has_value());
        final_outputs.push_back(terminal ? copy(terminal->output, budget) : Word{});
        for (const auto& arc : cursor.successors(config)) {
            budget.step();
            auto target = intern(arc.target);
            budget.transition();
            budget.allocate(edge_bytes);
            edges.push_back({StateId{static_cast<std::uint32_t>(i)}, target, SymbolId{arc.label}});
            emissions.push_back(copy(arc.output, budget));
        }
    }
    // Structural validation/index construction walks the complete output, already
    // charged incrementally above. Ownership moves the words rather than copying.
    budget.step(finals.size() + edges.size());
    for (const auto& word : emissions)
        budget.step(word.size());
    for (const auto& word : final_outputs)
        budget.step(word.size());
    auto control =
        AcceptorStorage::from_records(source->context(), foundation::TypeId{source->domain_id()},
                                      *source->context()->type(foundation::TypeId{source->domain_id()}).domain_size,
                                      StateId{0}, std::move(finals), std::move(edges));
    auto result = std::make_shared<TransducerStorage>(std::move(control), source->output_domain_id(),
                                                      std::move(emissions), std::move(final_outputs));
    // Includes the published residents. The adapter marks those identities paid;
    // no subtraction hides completed work on success or changes failure accounting.
    return {std::move(result), budget.usage()};
}

TransducerEquivalenceResult equivalent_transducers(std::shared_ptr<Transducer> left, std::shared_ptr<Transducer> right,
                                                   foundation::Limits limits) {
    if (!left || !right || left->context_id() != right->context_id() || left->domain_id() != right->domain_id() ||
        left->output_domain_id() != right->output_domain_id())
        throw foundation::ExecutionError("Transducer equivalence requires matching contexts and domains.", {});
    foundation::Budget budget(limits);
    Cursor cursor(budget);
    const auto initial_left = cursor.initial(*left), initial_right = cursor.initial(*right);
    using Pair = std::pair<ConfigId, ConfigId>;
    struct Edge {
        std::uint32_t label;
        std::size_t target;
        const Word* left;
        const Word* right;
    };
    struct Node {
        Pair states;
        std::size_t parent;
        std::uint32_t symbol;
        Delay delay; // Reduced output along the first (shortest) path to this pair.
        std::vector<Edge> edges;
        std::vector<std::pair<std::size_t, std::uint32_t>> incoming;
        bool final = false;
    };
    std::deque<Node> nodes;
    std::map<Pair, std::size_t> ids;
    const Word empty;
    const Row empty_row;
    auto intern = [&](Pair pair, std::size_t parent, std::uint32_t symbol, const Word& a, const Word& b) {
        if (auto found = ids.find(pair); found != ids.end())
            return found->second;
        budget.state();
        budget.allocate(sizeof(Node) + sizeof(decltype(ids)::value_type) + 3 * sizeof(void*));
        const auto id = nodes.size();
        auto delay = id ? extend(nodes[parent].delay, a, b, budget) : Delay{};
        ids.emplace(pair, id);
        nodes.push_back({pair, parent, symbol, std::move(delay), {}, {}});
        return id;
    };
    auto prefix = [&](std::size_t id) {
        Word word;
        for (; id != 0; id = nodes[id].parent)
            push(word, nodes[id].symbol, budget);
        budget.step(word.size());
        std::reverse(word.begin(), word.end());
        return word;
    };
    auto witness = [&](Word word) {
        auto lhs = cursor.run(initial_left, word), rhs = cursor.run(initial_right, word);
        budget.step((lhs ? lhs->size() : 0) + (rhs ? rhs->size() : 0) + 1);
        if (lhs == rhs)
            throw foundation::ExecutionError("Invalid transducer equivalence witness.", budget.usage());
        return TransducerEquivalenceResult{std::move(word), std::move(lhs), std::move(rhs), budget.usage()};
    };
    intern({initial_left, initial_right}, 0, 0, empty, empty);
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        budget.step();
        auto& node = nodes[i];
        const auto [a, b] = node.states;
        const Word* af = nullptr;
        const Word* bf = nullptr;
        if (a != missing) {
            const auto& value = cursor.terminal(a);
            if (value)
                af = &value->output;
        }
        if (b != missing) {
            const auto& value = cursor.terminal(b);
            if (value)
                bf = &value->output;
        }
        if (bool(af) != bool(bf))
            return witness(prefix(i));
        node.final = af != nullptr;
        if (af) {
            auto final = extend(node.delay, *af, *bf, budget);
            if (!final.first.empty() || !final.second.empty())
                return witness(prefix(i));
        }
        // A terminal counterexample requires no successor expansion at this pair.
        const auto& lhs = a == missing ? empty_row : cursor.successors(a);
        const auto& rhs = b == missing ? empty_row : cursor.successors(b);
        std::size_t l = 0, r = 0;
        while (l < lhs.size() || r < rhs.size()) {
            budget.step();
            budget.transition();
            const auto label = l == lhs.size()   ? rhs[r].label
                               : r == rhs.size() ? lhs[l].label
                                                 : std::min(lhs[l].label, rhs[r].label);
            const auto* x = l < lhs.size() && lhs[l].label == label ? &lhs[l++] : nullptr;
            const auto* y = r < rhs.size() && rhs[r].label == label ? &rhs[r++] : nullptr;
            auto target = intern({x ? x->target : missing, y ? y->target : missing}, i, label, x ? x->output : empty,
                                 y ? y->output : empty);
            budget.allocate(sizeof(Edge) + sizeof(std::pair<std::size_t, std::uint32_t>));
            node.edges.push_back({label, target, x ? &x->output : &empty, y ? &y->output : &empty});
            nodes[target].incoming.emplace_back(i, label);
        }
    }
    // Dead outputs are unobservable. Find a common accepting suffix, then check
    // alternative prefixes/loops against the first path's delay at each pair.
    using Suffix = std::optional<std::pair<std::size_t, std::uint32_t>>;
    budget.allocate(sizeof(Suffix) * nodes.size());
    std::vector<Suffix> suffix(nodes.size());
    std::vector<std::size_t> pending;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        budget.step();
        if (nodes[i].final) {
            budget.allocate(sizeof(std::size_t));
            suffix[i] = {i, 0};
            pending.push_back(i);
        }
    }
    for (std::size_t i = 0; i < pending.size(); ++i) {
        budget.step();
        const auto next = pending[i];
        for (const auto& [previous, symbol] : nodes[next].incoming) {
            budget.step();
            if (!suffix[previous]) {
                budget.allocate(sizeof(std::size_t));
                suffix[previous] = {next, symbol};
                pending.push_back(previous);
            }
        }
    }
    auto complete = [&](Word word, std::size_t id) {
        while (suffix[id]->first != id) {
            push(word, suffix[id]->second, budget);
            id = suffix[id]->first;
        }
        return word;
    };
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        budget.step();
        if (!suffix[i])
            continue;
        for (const auto& edge : nodes[i].edges) {
            budget.step();
            if (!suffix[edge.target])
                continue;
            auto next = extend(nodes[i].delay, *edge.left, *edge.right, budget);
            const auto& saved = nodes[edge.target].delay;
            budget.step(next.first.size() + next.second.size() + saved.first.size() + saved.second.size());
            if (next == saved)
                continue;
            auto word = prefix(i);
            push(word, edge.label, budget);
            word = complete(std::move(word), edge.target);
            auto lhs = cursor.run(initial_left, word), rhs = cursor.run(initial_right, word);
            budget.step((lhs ? lhs->size() : 0) + (rhs ? rhs->size() : 0) + 1);
            if (lhs != rhs)
                return TransducerEquivalenceResult{std::move(word), std::move(lhs), std::move(rhs), budget.usage()};
            return witness(complete(prefix(edge.target), edge.target));
        }
    }
    return {{}, {}, {}, budget.usage()};
}

} // namespace naughtynodes::machine
