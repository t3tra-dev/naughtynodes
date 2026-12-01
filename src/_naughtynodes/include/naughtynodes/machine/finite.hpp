#pragma once

#include <naughtynodes/foundation/context.hpp>
#include <naughtynodes/transition/acceptance.hpp>

#include <map>
#include <atomic>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace naughtynodes::machine {

class Query;
class AcceptorStorage;

struct Resident {
    std::uint64_t identity, states, transitions, bytes;
};

struct ExpansionResult {
    std::vector<transition::Step> transitions;
    foundation::Usage usage;
};

struct DeterminismResult {
    bool deterministic;
    std::string reason;
    std::optional<std::uint64_t> state;
    foundation::Usage usage;
};

struct StorageResult {
    std::shared_ptr<AcceptorStorage> storage;
    foundation::Usage usage;
};

struct EquivalenceResult {
    // nullopt means equivalent; an engaged empty vector witnesses disagreement on epsilon.
    std::optional<std::vector<std::uint32_t>> counterexample;
    bool left_accepts, right_accepts;
    foundation::Usage usage;
};

// Optional finite capability, not the base interface for general transition systems.
class FiniteAcceptor {
public:
    virtual ~FiniteAcceptor() = default;
    std::uint64_t identity() const noexcept { return identity_; }
    std::uint64_t context_id() const noexcept { return context_->identity(); }
    std::uint32_t domain_id() const noexcept { return domain_.value; }
    std::uint32_t domain_size() const noexcept { return domain_size_; }
    std::shared_ptr<foundation::Context> context() const noexcept { return context_; }
    virtual std::optional<std::uint64_t> cardinality() const noexcept = 0;
    virtual std::optional<std::uint64_t> transition_count() const noexcept = 0;
    virtual std::uint64_t initial() const noexcept = 0;
    transition::AcceptanceResult accepting(std::uint64_t state, foundation::Limits limits = {}) const;
    bool epsilon_free() const noexcept { return epsilon_free_; }
    virtual bool final(std::uint64_t state, Query& query) const = 0;
    virtual bool is_view() const noexcept { return false; }
    virtual void residents_into(std::map<std::uint64_t, Resident>& result) const = 0;
    virtual std::vector<transition::Step> successors(std::uint64_t state, Query& query) const = 0;
    std::vector<Resident> residents() const;
    ExpansionResult expand(std::uint64_t state, foundation::Limits limits = {}) const;
    std::vector<transition::Step> transitions(std::uint64_t state) const;
    transition::AcceptanceResult run(const std::vector<std::uint32_t>& word, foundation::Limits limits = {}) const;
    DeterminismResult deterministic(foundation::Limits limits = {}) const;
    bool known_deterministic() const noexcept { return deterministic_.load(); }
    void remember_deterministic() const noexcept { deterministic_.store(true); }

protected:
    FiniteAcceptor(std::shared_ptr<foundation::Context> context, foundation::TypeId domain, std::uint32_t size);
    virtual void require_state(std::uint64_t state) const;
    std::shared_ptr<foundation::Context> context_;
    foundation::TypeId domain_;
    std::uint32_t domain_size_;
    std::uint64_t identity_;
    mutable std::atomic<bool> deterministic_{false};
    bool epsilon_free_ = true;
};

// Query-local caches are discarded on failure. Published views remain immutable.
class Query {
public:
    explicit Query(foundation::Budget& budget) : budget(budget) {}
    const std::vector<transition::Step>& row(const FiniteAcceptor& source, std::uint64_t state);
    bool final(const FiniteAcceptor& source, std::uint64_t state);
    void discover(const FiniteAcceptor& source, std::uint64_t state);
    void emit(const FiniteAcceptor& source, std::vector<transition::Step>& row, transition::Step edge);
    foundation::Budget& budget;

private:
    using Key = std::pair<std::uint64_t, std::uint64_t>;
    std::map<Key, std::vector<transition::Step>> rows_;
    std::map<Key, bool> finals_;
    std::set<Key> states_;
};

class ProductAcceptor final : public FiniteAcceptor {
public:
    ProductAcceptor(std::shared_ptr<FiniteAcceptor> left, std::shared_ptr<FiniteAcceptor> right);
    ~ProductAcceptor() override;
    std::optional<std::uint64_t> cardinality() const noexcept override { return count_; }
    std::optional<std::uint64_t> transition_count() const noexcept override { return {}; }
    std::uint64_t initial() const noexcept override { return 0; }
    bool final(std::uint64_t state, Query& query) const override;
    bool is_view() const noexcept override { return true; }
    void residents_into(std::map<std::uint64_t, Resident>& result) const override;
    std::vector<transition::Step> successors(std::uint64_t state, Query& query) const override;
    const FiniteAcceptor& left() const noexcept { return *left_; }
    const FiniteAcceptor& right() const noexcept { return *right_; }
    std::pair<std::uint64_t, std::uint64_t> unpack(std::uint64_t state) const;
    std::uint64_t intern(std::uint64_t left, std::uint64_t right, foundation::Budget& budget) const;

private:
    void require_state(std::uint64_t state) const override;
    std::shared_ptr<FiniteAcceptor> left_, right_;
    std::optional<std::uint64_t> count_;
    // Identity interning only; rows, final flags and partial graphs remain query-local.
    mutable std::mutex mutex_;
    mutable std::map<std::pair<std::uint64_t, std::uint64_t>, std::uint64_t> ids_;
    mutable std::vector<std::pair<std::uint64_t, std::uint64_t>> configs_;
};

StorageResult materialize(std::shared_ptr<FiniteAcceptor> source, foundation::Limits limits = {});
StorageResult determinize(std::shared_ptr<FiniteAcceptor> source, foundation::Limits limits = {});
StorageResult minimize(std::shared_ptr<FiniteAcceptor> source, foundation::Limits limits = {});
EquivalenceResult equivalent(const FiniteAcceptor& left, const FiniteAcceptor& right, foundation::Limits limits = {});

} // namespace naughtynodes::machine
