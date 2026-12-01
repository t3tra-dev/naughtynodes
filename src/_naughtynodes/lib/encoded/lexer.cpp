#include <naughtynodes/encoded/lexer.hpp>
#include <naughtynodes/foundation/diagnostics.hpp>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace naughtynodes::encoded {
constexpr auto absent = std::numeric_limits<std::uint32_t>::max();
LexerTable::LexerTable(std::shared_ptr<foundation::Context> context, std::uint32_t domain,
    std::vector<std::uint64_t> offsets, std::vector<std::uint32_t> inputs,
    std::vector<std::uint32_t> targets, std::vector<std::uint32_t> accepting, std::vector<std::uint8_t> skip)
    : context_(std::move(context)), identity_(foundation::next_identity()), domain_(domain), size_(0),
      offsets_(std::move(offsets)), inputs_(std::move(inputs)), targets_(std::move(targets)),
      accepting_(std::move(accepting)), skip_(std::move(skip)) {
    if (!context_) throw std::invalid_argument("Missing lexer context.");
    const auto size = context_->type(foundation::TypeId{domain_}).domain_size;
    if (!size) throw std::invalid_argument("Lexer needs a finite event domain.");
    size_ = *size;
    if (accepting_.empty() || accepting_.size() > absent || skip_.size() > absent ||
        accepting_[0] != absent || offsets_.size() != accepting_.size() + 1 ||
        offsets_.front() != 0 || offsets_.back() != targets_.size() || inputs_.size() != targets_.size() ||
        !std::is_sorted(offsets_.begin(), offsets_.end()))
        throw std::invalid_argument("Invalid lexer CSR or empty-word rule.");
    for (std::size_t state = 0; state < accepting_.size(); ++state) {
        if (accepting_[state] != absent && accepting_[state] >= skip_.size())
            throw std::invalid_argument("Invalid lexer accepting rule.");
        for (auto edge = offsets_[state]; edge < offsets_[state + 1]; ++edge)
            if (inputs_[edge] >= size_ || targets_[edge] >= accepting_.size() ||
                (edge > offsets_[state] && inputs_[edge - 1] >= inputs_[edge]))
                throw std::invalid_argument("Invalid or overlapping lexer transition.");
    }
    for (auto skip : skip_) if (skip > 1) throw std::invalid_argument("Invalid lexer skip flag.");
}
std::uint64_t LexerTable::byte_count() const noexcept {
    return sizeof(*this) + offsets_.size() * 8 + (inputs_.size() + targets_.size() + accepting_.size()) * 4 + skip_.size();
}
std::uint64_t LexerTable::storage_size(std::uint32_t states, std::uint64_t edges, std::uint32_t rules) {
    const auto base = sizeof(LexerTable) + (std::uint64_t{states} + 1) * 8 + std::uint64_t{states} * 4 + rules;
    if (edges > (std::numeric_limits<std::uint64_t>::max() - base) / 8)
        throw std::invalid_argument("Lexer allocation size overflow.");
    return base + edges * 8;
}
LexResult LexerTable::run(const std::vector<std::uint32_t>& word, foundation::Limits limits) const {
    // Synchronous borrowed owner; unlike a public stream this never escapes run.
    LexerStream stream(std::shared_ptr<const LexerTable>(this, [](const LexerTable*) {}));
    return stream.feed(word, true, limits);
}

LexerStream::LexerStream(std::shared_ptr<const LexerTable> table)
    : table_(std::move(table)), selected_(absent) {
    if (!table_) throw std::invalid_argument("Missing lexer table.");
}

void LexerStream::remember(foundation::Budget& budget) {
    for (const auto& [state, position] : trail_) {
        budget.step();
        auto found = hopeless_.find(position);
        if (found == hopeless_.end() || !found->second.contains(state)) {
            budget.allocate(sizeof(std::uint64_t) + sizeof(std::uint32_t) + 2 * sizeof(void*));
            hopeless_[position].insert(state);
        }
    }
    trail_.clear();
}

void LexerStream::commit(std::vector<LexToken>& tokens, foundation::Budget& budget) {
    if (selected_ == absent) {
        failure_ = begin_;
        closed_ = true;
        return;
    }
    if (!table_->skip_[selected_]) {
        budget.allocate(sizeof(LexToken));
        tokens.push_back({selected_, begin_, begin_ + accepted_});
    }
    begin_ += accepted_;
    for (std::uint64_t i = 0; i < accepted_; ++i) { budget.step(); pending_.pop_front(); }
    while (!hopeless_.empty() && hopeless_.begin()->first < begin_) {
        budget.step(hopeless_.begin()->second.size());
        hopeless_.erase(hopeless_.begin());
    }
    state_ = 0; cursor_ = 0; accepted_ = 0; selected_ = absent;
    trail_.clear();
}

void LexerStream::advance(std::vector<LexToken>& tokens, foundation::Budget& budget, bool final) {
    while (!closed_) {
        while (cursor_ < pending_.size()) {
            budget.state(); budget.step();
            const auto position = begin_ + cursor_;
            auto known = hopeless_.find(position);
            if (known != hopeless_.end() && known->second.contains(state_)) {
                remember(budget); commit(tokens, budget);
                if (closed_) return;
                continue;
            }
            budget.allocate(sizeof(std::pair<std::uint32_t, std::uint64_t>));
            trail_.emplace_back(state_, position);
            auto lo = table_->offsets_[state_], hi = table_->offsets_[state_ + 1];
            while (lo < hi) {
                budget.step();
                const auto middle = lo + (hi - lo) / 2;
                if (table_->inputs_[middle] < pending_[cursor_]) lo = middle + 1; else hi = middle;
            }
            if (lo == table_->offsets_[state_ + 1] || table_->inputs_[lo] != pending_[cursor_]) {
                remember(budget); commit(tokens, budget);
                if (closed_) return;
                continue;
            }
            budget.transition();
            state_ = table_->targets_[lo];
            ++cursor_;
            if (table_->accepting_[state_] != absent) {
                selected_ = table_->accepting_[state_]; accepted_ = cursor_; trail_.clear();
            }
            // A leaf has no longer match, even if the current chunk is not final.
            if (table_->offsets_[state_] == table_->offsets_[state_ + 1]) {
                remember(budget); commit(tokens, budget);
                if (closed_) return;
            }
        }
        if (!final || pending_.empty()) return;
        remember(budget); commit(tokens, budget);
    }
}

LexResult LexerStream::feed(const std::vector<std::uint32_t>& word, bool final, foundation::Limits limits) {
    std::lock_guard guard(mutex_);
    foundation::Budget budget(limits);
    try {
        if (closed_) throw foundation::ExecutionError("Lexer stream is closed.", budget.usage());
        if (word.size() > std::numeric_limits<std::uint64_t>::max() - begin_ - pending_.size())
            throw foundation::ExecutionError("Lexer position overflow.", budget.usage());
        for (std::size_t i = 0; i < word.size(); ++i) {
            budget.location().position = begin_ + pending_.size() + i;
            const auto event = word[i];
            budget.step();
            if (event >= table_->size_) throw foundation::ExecutionError("Lexer input is outside its domain.", budget.usage(), budget.location(), "input-domain");
        }
        budget.location().position.reset();
        std::vector<LexToken> tokens;
        for (auto event : word) {
            budget.allocate(sizeof(event));
            pending_.push_back(event);
            advance(tokens, budget, false);
            if (closed_) break;
        }
        if (!closed_) advance(tokens, budget, final);
        if (final) closed_ = true;
        return {std::move(tokens), failure_, budget.usage()};
    } catch (...) {
        closed_ = true;
        throw;
    }
}
} // namespace naughtynodes::encoded
