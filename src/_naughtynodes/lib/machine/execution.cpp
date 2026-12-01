#include <naughtynodes/machine/finite.hpp>

#include <limits>
#include <stdexcept>
#include <utility>

namespace naughtynodes::machine {

FiniteAcceptor::FiniteAcceptor(std::shared_ptr<foundation::Context> context, foundation::TypeId domain, std::uint32_t size)
    : context_(std::move(context)), domain_(domain), domain_size_(size), identity_(foundation::next_identity()) {
    if (!context_) throw std::invalid_argument("A finite acceptor needs a context.");
}

void FiniteAcceptor::require_state(std::uint64_t state) const {
    const auto count = cardinality();
    if (!count || state >= *count) throw foundation::ExecutionError("Unknown state.", {});
}

std::vector<Resident> FiniteAcceptor::residents() const {
    std::map<std::uint64_t, Resident> unique;
    residents_into(unique);
    std::vector<Resident> result;
    for (const auto& [_, resident] : unique) result.push_back(resident);
    return result;
}

void Query::discover(const FiniteAcceptor& source, std::uint64_t state) {
    if (source.is_view() && !states_.contains({source.identity(), state})) {
        budget.state();
        budget.allocate(sizeof(Key) + 3 * sizeof(void*));
        states_.emplace(source.identity(), state);
    }
}

void Query::emit(const FiniteAcceptor& source, std::vector<transition::Step>& row, transition::Step edge) {
    discover(source, edge.target);
    budget.transition();
    budget.allocate(sizeof(transition::Step));
    row.push_back(edge);
}

bool Query::final(const FiniteAcceptor& source, std::uint64_t state) {
    const Key requested{source.identity(), state};
    if (const auto found = finals_.find(requested); found != finals_.end()) return found->second;
    struct Work { const FiniteAcceptor* source; std::uint64_t state; bool expanded; };
    budget.allocate(sizeof(Work));
    std::vector<Work> pending{{&source, state, false}};
    while (!pending.empty()) {
        const auto work = pending.back(); pending.pop_back();
        const Key key{work.source->identity(), work.state};
        if (finals_.contains(key)) continue;
        if (const auto* product = dynamic_cast<const ProductAcceptor*>(work.source); product && !work.expanded) {
            budget.step();
            const auto [left, right] = product->unpack(work.state);
            budget.allocate(3 * sizeof(Work));
            pending.push_back({work.source, work.state, true});
            pending.push_back({&product->right(), right, false});
            pending.push_back({&product->left(), left, false});
        } else {
            budget.step();
            const auto accepted = work.source->final(work.state, *this);
            budget.allocate(sizeof(decltype(finals_)::value_type) + 3 * sizeof(void*));
            finals_.emplace(key, accepted);
        }
    }
    return finals_.at(requested);
}

transition::AcceptanceResult FiniteAcceptor::accepting(std::uint64_t state, foundation::Limits limits) const {
    require_state(state);
    foundation::Budget budget(limits);
    Query query(budget);
    const auto result = query.final(*this, state);
    return {result, budget.usage()};
}

const std::vector<transition::Step>& Query::row(const FiniteAcceptor& source, std::uint64_t state) {
    const Key requested{source.identity(), state};
    if (const auto found = rows_.find(requested); found != rows_.end()) return found->second;
    struct Work { const FiniteAcceptor* source; std::uint64_t state; bool expanded; };
    budget.allocate(sizeof(Work));
    std::vector<Work> pending{{&source, state, false}};
    while (!pending.empty()) {
        const auto work = pending.back(); pending.pop_back();
        const Key key{work.source->identity(), work.state};
        if (rows_.contains(key)) continue;
        if (!work.expanded) {
            budget.step();
            discover(*work.source, work.state);
            if (const auto* product = dynamic_cast<const ProductAcceptor*>(work.source)) {
                const auto [left, right] = product->unpack(work.state);
                budget.allocate(3 * sizeof(Work));
                pending.push_back({work.source, work.state, true});
                pending.push_back({&product->right(), right, false});
                pending.push_back({&product->left(), left, false});
                continue;
            }
        }
        auto row = work.source->successors(work.state, *this);
        budget.allocate(sizeof(decltype(rows_)::value_type) + 3 * sizeof(void*));
        rows_.emplace(key, std::move(row));
    }
    return rows_.at(requested);
}

ExpansionResult FiniteAcceptor::expand(std::uint64_t state, foundation::Limits limits) const {
    require_state(state);
    foundation::Budget budget(limits);
    Query query(budget);
    const auto& result = query.row(*this, state);
    budget.step(result.size());
    budget.allocate(result.size() * sizeof(transition::Step));
    return {result, budget.usage()};
}

std::vector<transition::Step> FiniteAcceptor::transitions(std::uint64_t state) const {
    return expand(state).transitions;
}

transition::AcceptanceResult FiniteAcceptor::run(const std::vector<std::uint32_t>& word, foundation::Limits limits) const {
    foundation::Budget budget(limits);
    Query query(budget);
    query.discover(*this, initial());
    const bool accepted = transition::accepts(word, domain_size_, initial(),
        [&](std::uint64_t state) { return query.final(*this, state); },
        [&](std::uint64_t state, auto visit) {
            for (const auto& edge : query.row(*this, state)) visit(edge.input, edge.target);
        }, budget);
    return {accepted, budget.usage()};
}

namespace {
// Translate a logical rank to opaque handles without recursive descent.
std::uint64_t configuration(const FiniteAcceptor& source, std::uint64_t rank, foundation::Budget& budget) {
    struct Work { const FiniteAcceptor* source; std::uint64_t rank; bool expanded; };
    std::vector<Work> pending{{&source, rank, false}};
    std::vector<std::uint64_t> results;
    while (!pending.empty()) {
        const auto work = pending.back(); pending.pop_back();
        budget.step();
        const auto* product = dynamic_cast<const ProductAcceptor*>(work.source);
        if (!product) { results.push_back(work.rank); continue; }
        if (work.expanded) {
            const auto right = results.back(); results.pop_back();
            const auto left = results.back(); results.pop_back();
            results.push_back(product->intern(left, right, budget));
        } else {
            // The caller has checked the full product cardinality before ranking.
            const auto width = product->right().cardinality().value();
            pending.push_back({work.source, work.rank, true});
            pending.push_back({&product->right(), work.rank % width, false});
            pending.push_back({&product->left(), work.rank / width, false});
        }
    }
    return results.back();
}
} // namespace

DeterminismResult FiniteAcceptor::deterministic(foundation::Limits limits) const {
    foundation::Budget budget(limits);
    Query query(budget);
    std::vector<std::pair<const FiniteAcceptor*, bool>> pending{{this, false}};
    std::map<std::uint64_t, DeterminismResult> checked;
    while (!pending.empty()) {
        const auto [source, expanded] = pending.back(); pending.pop_back();
        if (checked.contains(source->identity())) continue;
        budget.step();
        if (source->known_deterministic()) {
            checked.emplace(source->identity(), DeterminismResult{true, "", {}, {}});
            continue;
        }
        const auto* product = dynamic_cast<const ProductAcceptor*>(source);
        if (product && !expanded) {
            pending.emplace_back(source, true);
            pending.emplace_back(&product->right(), false);
            pending.emplace_back(&product->left(), false);
            continue;
        }
        DeterminismResult result{true, "", {}, {}};
        // Proven operands imply determinism of ALL configurations. A refuted operand
        // does not refute its product: the other operand may suppress ambiguous labels.
        if (!(product && checked.at(product->left().identity()).deterministic &&
                         checked.at(product->right().identity()).deterministic)) {
            const auto count = source->cardinality();
            if (!count) throw foundation::ResourceLimit("Full determinism analysis needs a representable cardinality or proven operands.", budget.usage());
            for (std::uint64_t rank = 0; rank < *count; ++rank) {
                budget.step();
                const auto state = product ? configuration(*source, rank, budget) : rank;
                std::map<std::uint32_t, std::uint64_t> targets;
                for (const auto& edge : query.row(*source, state)) {
                    budget.step();
                    if (!edge.input) { result = {false, "Epsilon transition.", state, {}}; break; }
                    const auto [found, inserted] = targets.emplace(*edge.input, edge.target);
                    if (!inserted && found->second != edge.target) {
                        result = {false, "Multiple successors for the same input.", state, {}}; break;
                    }
                }
                if (!result.deterministic) break;
            }
        }
        if (result.deterministic) source->remember_deterministic();
        checked.emplace(source->identity(), std::move(result));
    }
    auto result = checked.at(identity());
    result.usage = budget.usage();
    return result;
}

namespace {
const FiniteAcceptor& require(const std::shared_ptr<FiniteAcceptor>& source) {
    if (!source) throw std::invalid_argument("A product needs two finite acceptors.");
    return *source;
}
} // namespace

ProductAcceptor::ProductAcceptor(std::shared_ptr<FiniteAcceptor> left, std::shared_ptr<FiniteAcceptor> right)
    : FiniteAcceptor(require(left).context(), foundation::TypeId{require(left).domain_id()}, require(left).domain_size()),
      left_(std::move(left)), right_(std::move(right)) {
    if (context_id() != right_->context_id() || domain_id() != right_->domain_id()) {
        throw std::invalid_argument("Product domains and contexts must match.");
    }
    const auto lhs = left_->cardinality(), rhs = right_->cardinality();
    epsilon_free_ = left_->epsilon_free() && right_->epsilon_free();
    if (lhs && rhs && *rhs && *lhs <= std::numeric_limits<std::uint64_t>::max() / *rhs) count_ = *lhs * *rhs;
    // Construction publishes the initial handle as part of this view's resident
    // storage. Every subsequent extension belongs to a budgeted query.
    configs_.emplace_back(left_->initial(), right_->initial());
    ids_.emplace(configs_.front(), 0);
    if (left_->known_deterministic() && right_->known_deterministic()) remember_deterministic();
}

ProductAcceptor::~ProductAcceptor() {
    std::vector<std::shared_ptr<FiniteAcceptor>> pending;
    if (left_) pending.push_back(std::move(left_));
    if (right_) pending.push_back(std::move(right_));
    while (!pending.empty()) {
        auto current = std::move(pending.back()); pending.pop_back();
        if (current.use_count() != 1) continue;
        if (auto* product = dynamic_cast<ProductAcceptor*>(current.get())) {
            if (product->left_) pending.push_back(std::move(product->left_));
            if (product->right_) pending.push_back(std::move(product->right_));
        }
    }
}

void ProductAcceptor::require_state(std::uint64_t state) const { (void)unpack(state); }

std::pair<std::uint64_t, std::uint64_t> ProductAcceptor::unpack(std::uint64_t state) const {
    const std::lock_guard lock(mutex_);
    if (state >= configs_.size()) throw foundation::ExecutionError("Unknown configuration handle.", {});
    return configs_[state];
}

std::uint64_t ProductAcceptor::intern(std::uint64_t left, std::uint64_t right, foundation::Budget& budget) const {
    const std::lock_guard lock(mutex_);
    const auto pair = std::pair{left, right};
    if (const auto found = ids_.find(pair); found != ids_.end()) return found->second;
    budget.allocate(sizeof(pair) + sizeof(decltype(ids_)::value_type) + 3 * sizeof(void*));
    const auto id = configs_.size();
    configs_.push_back(pair);
    try { ids_.emplace(pair, id); }
    catch (...) { configs_.pop_back(); throw; }
    return id;
}

bool ProductAcceptor::final(std::uint64_t state, Query& query) const {
    const auto [left, right] = unpack(state);
    return query.final(*left_, left) && query.final(*right_, right);
}

void ProductAcceptor::residents_into(std::map<std::uint64_t, Resident>& result) const {
    std::vector<const FiniteAcceptor*> pending{this};
    while (!pending.empty()) {
        const auto* current = pending.back(); pending.pop_back();
        if (const auto* product = dynamic_cast<const ProductAcceptor*>(current)) {
            const std::lock_guard lock(product->mutex_);
            const auto bytes = sizeof(ProductAcceptor) + product->configs_.size() *
                (sizeof(decltype(configs_)::value_type) + sizeof(decltype(ids_)::value_type) + 3 * sizeof(void*));
            if (!result.emplace(product->identity(), Resident{product->identity(), 0, 0, bytes}).second)
                continue;
            pending.push_back(&product->left());
            pending.push_back(&product->right());
        } else current->residents_into(result);
    }
}

std::vector<transition::Step> ProductAcceptor::successors(std::uint64_t state, Query& query) const {
    const auto [left_state, right_state] = unpack(state);
    const auto& left = query.row(*left_, left_state);
    const auto& right = query.row(*right_, right_state);
    std::vector<transition::Step> result;
    std::map<std::uint32_t, std::vector<std::uint64_t>> matching;
    for (const auto& edge : right) {
        query.budget.step();
        if (edge.input) {
            if (!matching.contains(*edge.input)) {
                query.budget.allocate(sizeof(decltype(matching)::value_type) + 3 * sizeof(void*));
                matching.emplace(*edge.input, std::vector<std::uint64_t>{});
            }
            query.budget.allocate(sizeof(std::uint64_t));
            matching.at(*edge.input).push_back(edge.target);
        } else query.emit(*this, result, {state, intern(left_state, edge.target, query.budget), {}});
    }
    for (const auto& edge : left) {
        query.budget.step();
        if (!edge.input) query.emit(*this, result, {state, intern(edge.target, right_state, query.budget), {}});
        else if (const auto peers = matching.find(*edge.input); peers != matching.end()) {
            for (auto target : peers->second) {
                query.budget.step();
                query.emit(*this, result, {state, intern(edge.target, target, query.budget), edge.input});
            }
        }
    }
    return result;
}

} // namespace naughtynodes::machine
