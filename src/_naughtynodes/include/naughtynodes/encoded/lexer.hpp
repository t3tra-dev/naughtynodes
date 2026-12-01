#pragma once
#include <naughtynodes/foundation/context.hpp>
#include <naughtynodes/foundation/budget.hpp>
#include <memory>
#include <optional>
#include <vector>
#include <deque>
#include <map>
#include <unordered_set>
#include <mutex>

namespace naughtynodes::encoded {
struct LexToken { std::uint32_t rule; std::uint64_t begin, end; };
struct LexResult {
    std::vector<LexToken> tokens;
    std::optional<std::uint64_t> failure;
    foundation::Usage usage;
};
class LexerTable {
public:
    LexerTable(std::shared_ptr<foundation::Context> context, std::uint32_t domain,
        std::vector<std::uint64_t> offsets, std::vector<std::uint32_t> inputs,
        std::vector<std::uint32_t> targets, std::vector<std::uint32_t> accepting,
        std::vector<std::uint8_t> skip);
    std::uint64_t identity() const noexcept { return identity_; }
    std::uint64_t context_id() const noexcept { return context_->identity(); }
    std::uint32_t domain_id() const noexcept { return domain_; }
    std::uint64_t state_count() const noexcept { return accepting_.size(); }
    std::uint64_t transition_count() const noexcept { return targets_.size(); }
    std::uint64_t rule_count() const noexcept { return skip_.size(); }
    const std::vector<std::uint64_t>& offsets() const noexcept { return offsets_; }
    const std::vector<std::uint32_t>& inputs() const noexcept { return inputs_; }
    const std::vector<std::uint32_t>& targets() const noexcept { return targets_; }
    const std::vector<std::uint32_t>& accepting() const noexcept { return accepting_; }
    const std::vector<std::uint8_t>& skips() const noexcept { return skip_; }
    std::uint64_t byte_count() const noexcept;
    static std::uint64_t storage_size(std::uint32_t states, std::uint64_t edges, std::uint32_t rules);
    LexResult run(const std::vector<std::uint32_t>& word, foundation::Limits limits = {}) const;
private:
    friend class LexerStream;
    std::shared_ptr<foundation::Context> context_;
    std::uint64_t identity_;
    std::uint32_t domain_, size_;
    std::vector<std::uint64_t> offsets_;
    std::vector<std::uint32_t> inputs_, targets_, accepting_;
    std::vector<std::uint8_t> skip_;
};

// Mutable execution continuation, distinct from immutable compiler snapshots.
// A failed feed closes the stream; partially processed input cannot be replayed.
class LexerStream {
public:
    explicit LexerStream(std::shared_ptr<const LexerTable> table);
    LexResult feed(const std::vector<std::uint32_t>& word, bool final = false, foundation::Limits limits = {});
    bool closed() const { std::lock_guard guard(mutex_); return closed_; }
    std::uint64_t position() const { std::lock_guard guard(mutex_); return begin_; }
    std::uint64_t pending_size() const { std::lock_guard guard(mutex_); return pending_.size(); }
private:
    void remember(foundation::Budget& budget);
    void commit(std::vector<LexToken>& tokens, foundation::Budget& budget);
    void advance(std::vector<LexToken>& tokens, foundation::Budget& budget, bool final);
    std::shared_ptr<const LexerTable> table_;
    mutable std::mutex mutex_;
    std::deque<std::uint32_t> pending_;
    std::uint64_t begin_ = 0, cursor_ = 0, accepted_ = 0;
    std::uint32_t state_ = 0, selected_;
    bool closed_ = false;
    std::optional<std::uint64_t> failure_;
    std::vector<std::pair<std::uint32_t, std::uint64_t>> trail_;
    // Known failure at a state/input position remains valid when more input is
    // appended: entries are recorded only at a real failed edge or true EOF.
    std::map<std::uint64_t, std::unordered_set<std::uint32_t>> hopeless_;
};
} // namespace naughtynodes::encoded
