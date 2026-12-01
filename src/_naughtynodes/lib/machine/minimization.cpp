#include <naughtynodes/machine/minimization.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <numeric>
#include <unordered_map>

namespace naughtynodes::machine {
namespace {

using Id = std::uint32_t;
constexpr Id absent = std::numeric_limits<Id>::max();

template<class T> void allocate(foundation::Budget& budget, std::uint64_t count) {
    if (count > std::numeric_limits<std::uint64_t>::max() / sizeof(T))
        throw foundation::ResourceLimit("Minimization workspace size overflow.", budget.usage());
    budget.allocate(count * sizeof(T));
}

// Fixed-width radix sorting keeps sparse label grouping independent of the
// declared alphabet size. Small groups use a bounded comparison sort.
template<class T, class Key>
void radix(std::vector<T>& values, Key key, foundation::Budget& budget) {
    if (values.size() < 2) return;
    if (values.size() <= 16) {
        std::sort(values.begin(), values.end(), [&](const T& a, const T& b) {
            budget.step();
            return key(a) < key(b);
        });
        return;
    }
    allocate<T>(budget, values.size());
    std::vector<T> scratch(values.size());
    for (unsigned shift = 0; shift < 64; shift += 8) {
        std::array<std::size_t, 256> offsets{};
        for (const auto& value : values) { budget.step(); ++offsets[(key(value) >> shift) & 255]; }
        std::size_t sum = 0;
        for (auto& count : offsets) { budget.step(); const auto next = sum + count; count = sum; sum = next; }
        for (const auto& value : values) { budget.step(); scratch[offsets[(key(value) >> shift) & 255]++] = value; }
        values.swap(scratch);
    }
}

struct Lexical {
    foundation::Budget* budget;
    bool operator()(const std::vector<Id>& a, const std::vector<Id>& b) const {
        for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
            budget->step();
            if (a[i] != b[i]) return a[i] < b[i];
        }
        budget->step();
        return a.size() < b.size();
    }
};

} // namespace

DfaMinimization::DfaMinimization(std::shared_ptr<FiniteAcceptor> source, foundation::Limits limits)
    : source_(std::move(source)) {
    foundation::Budget budget(limits);
    budget.step();
    if (!source_) throw foundation::ExecutionError("Missing finite acceptor.", budget.usage());
    Query query(budget);
    const auto* table = dynamic_cast<const AcceptorStorage*>(source_.get());
    std::vector<std::vector<std::size_t>> indexed;
    std::vector<Id> dense_ids;
    std::unordered_map<std::uint64_t, Id> view_ids;
    if (table) {
        allocate<std::vector<std::size_t>>(budget, table->state_count());
        allocate<Id>(budget, table->state_count());
        budget.step(table->state_count());
        indexed.resize(table->state_count());
        dense_ids.assign(table->state_count(), absent);
        for (std::size_t i = 0; i < table->records().size(); ++i) {
            budget.step(); allocate<std::size_t>(budget, 1);
            indexed[table->records()[i].source.value].push_back(i);
        }
    }
    std::vector<std::uint64_t> pending;
    auto intern = [&](std::uint64_t original) {
        budget.step();
        if (table) {
            if (dense_ids[original] != absent) return dense_ids[original];
        } else if (auto found = view_ids.find(original); found != view_ids.end()) return found->second;
        if (pending.size() >= absent - 1)
            throw foundation::ResourceLimit("Minimization exceeds the native state ID space.", budget.usage());
        budget.state();
        allocate<std::uint64_t>(budget, 1); allocate<std::uint8_t>(budget, 1);
        allocate<std::vector<Arc>>(budget, 1);
        const auto id = static_cast<Id>(pending.size());
        if (table) dense_ids[original] = id;
        else { budget.allocate(48); view_ids.emplace(original, id); }
        pending.push_back(original);
        rows_.emplace_back();
        finals_.push_back(table ? table->finals()[original] : query.final(*source_, original));
        return id;
    };
    intern(source_->initial());
    for (std::size_t i = 0; i < pending.size(); ++i) {
        budget.step();
        std::vector<Arc> row;
        auto edge = [&](std::optional<Id> label, std::uint64_t target) {
            budget.step();
            if (!label) throw foundation::ExecutionError("Minimization requires epsilon-free transitions.", budget.usage());
            const auto destination = intern(target);
            budget.transition(); allocate<Arc>(budget, 1);
            row.push_back({*label, destination});
        };
        if (table) {
            for (auto index : indexed[pending[i]]) {
                const auto& record = table->records()[index];
                edge(record.input ? std::optional{record.input->value} : std::nullopt, record.target.value);
            }
        } else {
            for (const auto& step : query.row(*source_, pending[i])) edge(step.input, step.target);
        }
        // Unary rows need no sorting, including repeated identical transitions.
        if (alphabet_size() != 1)
            radix(row, [](const Arc& arc) { return static_cast<std::uint64_t>(arc.label); }, budget);
        std::size_t used = 0;
        for (const auto arc : row) {
            budget.step();
            if (used && row[used - 1].label == arc.label) {
                if (row[used - 1].target != arc.target)
                    throw foundation::ExecutionError("Minimization requires deterministic transitions.", budget.usage());
            } else row[used++] = arc;
        }
        row.resize(used);
        edges_ += row.size();
        rows_[i] = std::move(row);
    }
    const auto n = rows_.size();
    allocate<std::vector<Arc>>(budget, n); allocate<Id>(budget, 3 * n);
    allocate<std::uint8_t>(budget, n);
    incoming_.resize(n);
    productive_.assign(n, 0);
    std::vector<Id> degrees(n), live;
    for (Id q = 0; q < n; ++q) {
        budget.step();
        degrees[q] = static_cast<Id>(rows_[q].size());
        if (!degrees[q]) order_.push_back(q);
        if (finals_[q]) { productive_[q] = 1; live.push_back(q); }
        for (const auto& arc : rows_[q]) {
            budget.step(); allocate<Arc>(budget, 1);
            incoming_[arc.target].push_back({arc.label, q});
        }
    }
    for (std::size_t i = 0; i < order_.size(); ++i) {
        budget.step();
        for (const auto& arc : incoming_[order_[i]]) {
            budget.step();
            if (!--degrees[arc.target]) order_.push_back(arc.target);
        }
    }
    for (std::size_t i = 0; i < live.size(); ++i) {
        budget.step();
        for (const auto& arc : incoming_[live[i]]) {
            budget.step();
            if (!productive_[arc.target]) { productive_[arc.target] = 1; live.push_back(arc.target); }
        }
    }
    usage_ = budget.usage();
}

StorageResult DfaMinimization::publish(const std::vector<Id>& classes, foundation::Budget& budget) const {
    const auto n = rows_.size();
    allocate<Id>(budget, 3 * (n + 1));
    std::vector<Id> representatives(n + 1, absent), ids(n + 1, absent), pending;
    for (Id q = 0; q < n; ++q) {
        budget.step();
        if (productive_[q]) representatives[classes[q]] = q;
    }
    std::vector<std::uint8_t> finals;
    std::vector<TransitionRecord> edges;
    auto intern = [&](Id block) {
        budget.step();
        if (ids[block] != absent) return ids[block];
        budget.state(); allocate<std::uint8_t>(budget, 1);
        const auto id = static_cast<Id>(pending.size());
        ids[block] = id;
        pending.push_back(block);
        finals.push_back(finals_[representatives[block]]);
        return id;
    };
    if (!productive_[0]) { budget.state(); allocate<std::uint8_t>(budget, 1); finals.push_back(0); }
    else intern(classes[0]);
    for (std::size_t i = 0; i < pending.size(); ++i) {
        budget.step();
        for (const auto& arc : rows_[representatives[pending[i]]]) {
            budget.step();
            if (!productive_[arc.target]) continue;
            const auto destination = intern(classes[arc.target]);
            budget.transition(); allocate<TransitionRecord>(budget, 1);
            edges.push_back({StateId{static_cast<Id>(i)}, StateId{destination}, SymbolId{arc.label}});
        }
    }
    const auto bytes = AcceptorStorage::storage_size(finals.size(), edges.size());
    budget.allocate(bytes);
    budget.step(finals.size() + edges.size());
    auto usage = budget.usage();
    // Published storage is observed once by the Python snapshot boundary.
    usage.states -= finals.size(); usage.transitions -= edges.size(); usage.bytes -= bytes;
    auto storage = AcceptorStorage::from_records(source_->context(), foundation::TypeId{source_->domain_id()},
        alphabet_size(), StateId{0}, std::move(finals), std::move(edges));
    storage->remember_deterministic();
    return {std::move(storage), usage};
}

StorageResult DfaMinimization::unary(foundation::Limits limits) const {
    foundation::Budget budget(limits);
    budget.step();
    if (alphabet_size() != 1)
        throw foundation::ExecutionError("Unary minimization requires a one-element input domain.", budget.usage());
    const auto n = static_cast<Id>(rows_.size());
    allocate<Id>(budget, 4 * (static_cast<std::uint64_t>(n) + 1));
    allocate<std::uint8_t>(budget, static_cast<std::uint64_t>(n) + 1);
    std::vector<Id> first(n + 1, absent), path, prefix(n + 1), classes(n);
    std::vector<std::uint8_t> bits;
    Id q = 0;
    while (first[q] == absent) {
        budget.step();
        first[q] = static_cast<Id>(path.size()); path.push_back(q);
        bits.push_back(q == n ? 0 : finals_[q]);
        q = q == n || rows_[q].empty() ? n : rows_[q][0].target;
    }
    const auto start = first[q];
    const auto length = static_cast<Id>(path.size()) - start;
    // KMP prefix function: find the least period of the accepting cycle.
    for (Id i = 1; i < length; ++i) {
        budget.step();
        auto j = prefix[i - 1];
        while (j && bits[start + i] != bits[start + j]) { budget.step(); j = prefix[j - 1]; }
        if (bits[start + i] == bits[start + j]) ++j;
        prefix[i] = j;
    }
    Id period = length - prefix[length - 1];
    if (length % period) period = length;
    auto tail = start;
    while (tail && bits[tail - 1] == bits[tail - 1 + period]) { budget.step(); --tail; }
    for (Id i = 0; i < path.size(); ++i) {
        budget.step();
        if (path[i] != n) classes[path[i]] = i < tail ? i : tail + (i - tail) % period;
    }
    return publish(classes, budget);
}

StorageResult DfaMinimization::hopcroft(foundation::Limits limits) const {
    foundation::Budget budget(limits);
    const auto n = static_cast<Id>(rows_.size());
    allocate<Id>(budget, 7 * static_cast<std::uint64_t>(n));
    std::vector<Id> nodes, position(n), block(n, absent), begins, ends, marked(n), touched, waiting;
    // After removing nonproductive states, an absent label is distinguishable
    // from every present label. This initial partition makes definedness uniform
    // inside each block, allowing smaller-half refinement without a dense sink.
    std::map<std::vector<Id>, std::vector<Id>, Lexical> initial{Lexical{&budget}};
    for (Id q = 0; q < n; ++q) {
        budget.step();
        if (!productive_[q]) continue;
        allocate<Id>(budget, rows_[q].size() + 1);
        std::vector<Id> signature{finals_[q]};
        for (const auto& arc : rows_[q]) { budget.step(); if (productive_[arc.target]) signature.push_back(arc.label); }
        auto found = initial.find(signature);
        if (found == initial.end()) {
            budget.allocate(sizeof(decltype(initial)::value_type) + 3 * sizeof(void*));
            found = initial.emplace(std::move(signature), std::vector<Id>{}).first;
        }
        allocate<Id>(budget, 1); found->second.push_back(q);
    }
    Id largest = 0;
    for (const auto& [signature, group] : initial) {
        (void)signature;
        const auto b = static_cast<Id>(begins.size());
        begins.push_back(static_cast<Id>(nodes.size()));
        for (auto q : group) { budget.step(); block[q] = b; position[q] = static_cast<Id>(nodes.size()); nodes.push_back(q); }
        ends.push_back(static_cast<Id>(nodes.size()));
        if (ends[b] - begins[b] > ends[largest] - begins[largest]) largest = b;
    }
    for (Id b = 0; b < begins.size(); ++b) if (b != largest) { allocate<Id>(budget, 1); waiting.push_back(b); }
    while (!waiting.empty()) {
        budget.step();
        const auto splitter = waiting.back(); waiting.pop_back();
        std::vector<Arc> entering;
        // Snapshot incoming edges before splitting any block, including this one.
        for (auto i = begins[splitter]; i < ends[splitter]; ++i) {
            budget.step();
            for (const auto& arc : incoming_[nodes[i]]) {
                budget.step();
                if (productive_[arc.target]) { allocate<Arc>(budget, 1); entering.push_back(arc); }
            }
        }
        radix(entering, [](const Arc& arc) { return static_cast<std::uint64_t>(arc.label); }, budget);
        for (std::size_t first = 0; first < entering.size();) {
            auto last = first;
            while (last < entering.size() && entering[last].label == entering[first].label) {
                budget.step();
                const auto q = entering[last++].target, b = block[q];
                if (!marked[b]) touched.push_back(b);
                const auto slot = begins[b] + marked[b]++;
                const auto other = nodes[slot];
                std::swap(nodes[slot], nodes[position[q]]);
                position[other] = position[q]; position[q] = slot;
            }
            for (auto b : touched) {
                budget.step();
                const auto count = marked[b]; marked[b] = 0;
                if (count == ends[b] - begins[b]) continue;
                const auto middle = begins[b] + count, fresh = static_cast<Id>(begins.size());
                if (count <= ends[b] - middle) {
                    begins.push_back(begins[b]); ends.push_back(middle); begins[b] = middle;
                } else {
                    begins.push_back(middle); ends.push_back(ends[b]); ends[b] = middle;
                }
                // Old block always retains the larger side. A queued old block
                // remains queued; in both cases only the new smaller side is added.
                for (auto i = begins[fresh]; i < ends[fresh]; ++i) { budget.step(); block[nodes[i]] = fresh; }
                allocate<Id>(budget, 1); waiting.push_back(fresh);
            }
            touched.clear(); first = last;
        }
    }
    return publish(block, budget);
}

StorageResult DfaMinimization::acyclic(foundation::Limits limits) const {
    foundation::Budget budget(limits);
    budget.step();
    if (!is_acyclic()) throw foundation::ExecutionError("Acyclic minimization requires an acyclic reachable graph.", budget.usage());
    const auto n = static_cast<Id>(rows_.size());
    allocate<Id>(budget, 3 * static_cast<std::uint64_t>(n));
    allocate<std::vector<Id>>(budget, n);
    allocate<std::vector<Arc>>(budget, n);
    std::vector<Id> classes(n, absent), height(n);
    std::vector<std::vector<Id>> levels(n);
    std::vector<std::vector<Arc>> live(n);
    for (auto q : order_) {
        budget.step();
        if (!productive_[q]) continue;
        for (const auto& arc : rows_[q]) {
            budget.step();
            if (productive_[arc.target]) {
                allocate<Arc>(budget, 1); live[q].push_back(arc);
                height[q] = std::max(height[q], height[arc.target] + 1);
            }
        }
        levels[height[q]].push_back(q);
    }
    Id next = 0;
    struct Group { std::vector<Id> states; std::size_t depth; };
    struct Keyed { std::uint64_t key; Id state; };
    // Bottom-up signature interning via a radix trie. Each state's outgoing
    // signature is visited once; no hash-table or alphabet-ordering assumption.
    for (auto& level : levels) {
        budget.step();
        if (level.empty()) continue;
        allocate<Group>(budget, 1);
        std::vector<Group> pending;
        pending.push_back({std::move(level), 0});
        while (!pending.empty()) {
            budget.step();
            auto group = std::move(pending.back()); pending.pop_back();
            if (group.states.size() == 1) { classes[group.states[0]] = next++; continue; }
            allocate<Keyed>(budget, group.states.size());
            std::vector<Keyed> keys;
            for (auto q : group.states) {
                budget.step();
                std::uint64_t key = 0;
                if (!group.depth) key = finals_[q] + 1;
                else if (group.depth <= live[q].size()) {
                    const auto& arc = live[q][group.depth - 1];
                    key = (static_cast<std::uint64_t>(arc.label) << 32) + classes[arc.target] + 1;
                }
                keys.push_back({key, q});
            }
            radix(keys, [](const Keyed& item) { return item.key; }, budget);
            for (std::size_t first = 0; first < keys.size();) {
                auto last = first + 1;
                while (last < keys.size() && keys[last].key == keys[first].key) { budget.step(); ++last; }
                if (!keys[first].key) {
                    for (auto i = first; i < last; ++i) { budget.step(); classes[keys[i].state] = next; }
                    ++next;
                } else {
                    allocate<Id>(budget, last - first); allocate<Group>(budget, 1);
                    Group following{{}, group.depth + 1};
                    for (auto i = first; i < last; ++i) following.states.push_back(keys[i].state);
                    pending.push_back(std::move(following));
                }
                first = last;
            }
        }
    }
    return publish(classes, budget);
}

StorageResult minimize(std::shared_ptr<FiniteAcceptor> source, foundation::Limits limits) {
    DfaMinimization prepared(std::move(source), limits);
    const auto used = prepared.usage();
    auto remaining = limits;
    if (remaining.operations) *remaining.operations -= used.operations;
    if (remaining.states) *remaining.states -= used.states;
    if (remaining.transitions) *remaining.transitions -= used.transitions;
    if (remaining.bytes) *remaining.bytes -= used.bytes;
    auto sum = [&](foundation::Usage work) {
        work.operations += used.operations; work.states += used.states;
        work.transitions += used.transitions; work.bytes += used.bytes;
        return work;
    };
    try {
        auto result = prepared.hopcroft(remaining);
        result.usage = sum(result.usage);
        return result;
    } catch (const foundation::ResourceLimit& error) {
        throw foundation::ResourceLimit(error.what(), sum(error.usage()), error.location());
    } catch (const foundation::ExecutionError& error) {
        throw foundation::ExecutionError(error.what(), sum(error.usage()), error.location(), error.code());
    }
}

} // namespace naughtynodes::machine
