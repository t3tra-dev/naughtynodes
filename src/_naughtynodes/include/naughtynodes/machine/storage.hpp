#pragma once

#include <naughtynodes/machine/finite.hpp>

#include <memory>
#include <optional>
#include <vector>

namespace naughtynodes::machine {

using StateId = foundation::Id<struct StateTag>;
using SymbolId = foundation::Id<struct SymbolTag>;

struct StateHandle {
    std::uint64_t owner;
    StateId state;
};

struct SymbolHandle {
    std::uint64_t context;
    foundation::TypeId domain;
    SymbolId symbol;
};

struct TransitionRecord {
    StateId source;
    StateId target;
    std::optional<SymbolId> input;
};

class AcceptorDraft;

// Complete finite relation. No mutable arrays or borrowed pointers are exported.
class AcceptorStorage final : public FiniteAcceptor {
public:
    std::uint64_t state_count() const noexcept;
    std::uint64_t byte_count() const noexcept;
    static std::uint64_t storage_size(std::uint64_t states, std::uint64_t transitions) noexcept;
    std::optional<std::uint64_t> cardinality() const noexcept override { return state_count(); }
    std::optional<std::uint64_t> transition_count() const noexcept override;
    std::uint64_t initial() const noexcept override;
    bool final(std::uint64_t state, Query& query) const override;
    void residents_into(std::map<std::uint64_t, Resident>& result) const override;
    std::vector<transition::Step> successors(std::uint64_t state, Query& query) const override;
    const std::vector<TransitionRecord>& records() const noexcept { return transitions_; }
    const std::vector<std::uint8_t>& finals() const noexcept { return finals_; }
    // Validating boundary for native kernels; never accepts a partial graph.
    static std::shared_ptr<AcceptorStorage> from_records(std::shared_ptr<foundation::Context> context,
        foundation::TypeId domain, std::uint32_t domain_size, StateId initial,
        std::vector<std::uint8_t> finals, std::vector<TransitionRecord> transitions);

private:
    friend class AcceptorDraft;
    AcceptorStorage(std::shared_ptr<foundation::Context> context, foundation::TypeId domain,
                    std::uint32_t domain_size, StateId initial, std::vector<std::uint8_t> finals,
                    std::vector<TransitionRecord> transitions);
    StateId initial_;
    std::vector<std::uint8_t> finals_;
    std::vector<TransitionRecord> transitions_;
    std::vector<std::vector<std::size_t>> rows_;
};

class AcceptorDraft {
public:
    AcceptorDraft(std::shared_ptr<foundation::Context> context, std::uint32_t domain);
    StateHandle state();
    SymbolHandle symbol(std::uint32_t index) const;
    void set_initial(StateHandle state);
    void set_final(StateHandle state);
    void transition(StateHandle source, std::optional<SymbolHandle> input, StateHandle target);
    std::shared_ptr<AcceptorStorage> finish();
    void close() noexcept;

private:
    void require_open() const;
    void require_state(StateHandle state) const;
    std::shared_ptr<foundation::Context> context_;
    foundation::TypeId domain_;
    std::uint64_t owner_;
    bool open_ = true;
    std::optional<StateId> initial_;
    std::vector<std::uint8_t> finals_;
    std::vector<TransitionRecord> transitions_;
};

} // namespace naughtynodes::machine
