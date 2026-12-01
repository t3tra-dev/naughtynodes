#include <naughtynodes/machine/storage.hpp>

#include <limits>
#include <stdexcept>
#include <utility>

namespace naughtynodes::machine {

AcceptorStorage::AcceptorStorage(std::shared_ptr<foundation::Context> context, foundation::TypeId domain,
                                 std::uint32_t domain_size, StateId initial, std::vector<std::uint8_t> finals,
                                 std::vector<TransitionRecord> transitions)
    : FiniteAcceptor(std::move(context), domain, domain_size),
      initial_(initial), finals_(std::move(finals)),
      transitions_(std::move(transitions)), rows_(finals_.size()) {
    for (std::size_t i = 0; i < transitions_.size(); ++i) {
        rows_[transitions_[i].source.value].push_back(i);
        epsilon_free_ = epsilon_free_ && transitions_[i].input.has_value();
    }
}

std::uint64_t AcceptorStorage::state_count() const noexcept { return finals_.size(); }
std::uint64_t AcceptorStorage::byte_count() const noexcept {
    return storage_size(finals_.size(), transitions_.size());
}
std::uint64_t AcceptorStorage::storage_size(std::uint64_t states, std::uint64_t transitions) noexcept {
    return sizeof(AcceptorStorage) + (1 + sizeof(std::vector<std::size_t>)) * states +
        (sizeof(TransitionRecord) + sizeof(std::size_t)) * transitions;
}
std::optional<std::uint64_t> AcceptorStorage::transition_count() const noexcept { return transitions_.size(); }
std::uint64_t AcceptorStorage::initial() const noexcept { return initial_.value; }

bool AcceptorStorage::final(std::uint64_t state, Query&) const {
    require_state(state);
    return finals_[state] != 0;
}

void AcceptorStorage::residents_into(std::map<std::uint64_t, Resident>& result) const {
    result.emplace(identity_, Resident{identity_, finals_.size(), transitions_.size(), byte_count()});
}

std::vector<transition::Step> AcceptorStorage::successors(std::uint64_t state, Query& query) const {
    require_state(state);
    std::vector<transition::Step> result;
    for (auto index : rows_[state]) {
        query.budget.step();
        const auto& edge = transitions_[index];
        query.budget.allocate(sizeof(transition::Step));
        result.push_back({state, edge.target.value, edge.input ? std::optional{edge.input->value} : std::nullopt});
    }
    return result;
}

std::shared_ptr<AcceptorStorage> AcceptorStorage::from_records(std::shared_ptr<foundation::Context> context,
    foundation::TypeId domain, std::uint32_t domain_size, StateId initial,
    std::vector<std::uint8_t> finals, std::vector<TransitionRecord> transitions) {
    if (!context || finals.empty() || initial.value >= finals.size() ||
        finals.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("Invalid finite acceptor construction.");
    }
    for (auto flag : finals) if (flag > 1) throw std::invalid_argument("Invalid final-state flag.");
    for (const auto& edge : transitions) {
        if (edge.source.value >= finals.size() || edge.target.value >= finals.size() ||
            (edge.input && edge.input->value >= domain_size)) {
            throw std::invalid_argument("Invalid transition reference.");
        }
    }
    return std::shared_ptr<AcceptorStorage>(new AcceptorStorage(std::move(context), domain, domain_size, initial,
                                                               std::move(finals), std::move(transitions)));
}

AcceptorDraft::AcceptorDraft(std::shared_ptr<foundation::Context> context, std::uint32_t domain)
    : context_(std::move(context)), domain_{domain}, owner_(foundation::next_identity()) {
    if (!context_ || !context_->type(domain_).domain_size) {
        throw std::invalid_argument("An acceptor needs a finite symbol domain.");
    }
}

void AcceptorDraft::require_open() const {
    if (!open_) {
        throw std::logic_error("The builder is closed.");
    }
}

void AcceptorDraft::require_state(StateHandle state) const {
    require_open();
    if (state.owner != owner_ || state.state.value >= finals_.size()) {
        throw std::invalid_argument("State belongs to a different builder.");
    }
}

StateHandle AcceptorDraft::state() {
    require_open();
    if (finals_.size() >= std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("State ID space exhausted.");
    }
    StateId id{static_cast<std::uint32_t>(finals_.size())};
    finals_.push_back(0);
    return StateHandle{owner_, id};
}

SymbolHandle AcceptorDraft::symbol(std::uint32_t index) const {
    require_open();
    if (index >= *context_->type(domain_).domain_size) {
        throw std::invalid_argument("Symbol is outside the input domain.");
    }
    return SymbolHandle{context_->identity(), domain_, SymbolId{index}};
}

void AcceptorDraft::set_initial(StateHandle state) {
    require_state(state);
    initial_ = state.state;
}

void AcceptorDraft::set_final(StateHandle state) {
    require_state(state);
    finals_[state.state.value] = 1;
}

void AcceptorDraft::transition(StateHandle source, std::optional<SymbolHandle> input, StateHandle target) {
    require_state(source);
    require_state(target);
    if (input && (input->context != context_->identity() || input->domain != domain_ ||
                  input->symbol.value >= *context_->type(domain_).domain_size)) {
        throw std::invalid_argument("Symbol belongs to a different domain or context.");
    }
    transitions_.push_back(TransitionRecord{source.state, target.state,
                                            input ? std::optional{input->symbol} : std::nullopt});
}

std::shared_ptr<AcceptorStorage> AcceptorDraft::finish() {
    require_open();
    if (!initial_) {
        throw std::invalid_argument("An initial state is required.");
    }
    // Once ownership is transferred, allocation failure must not leave a reusable partial draft.
    open_ = false;
    auto result = std::shared_ptr<AcceptorStorage>(
        new AcceptorStorage(context_, domain_, *context_->type(domain_).domain_size,
                            *initial_, std::move(finals_), std::move(transitions_)));
    return result;
}

void AcceptorDraft::close() noexcept {
    open_ = false;
    finals_.clear();
    transitions_.clear();
}

} // namespace naughtynodes::machine
