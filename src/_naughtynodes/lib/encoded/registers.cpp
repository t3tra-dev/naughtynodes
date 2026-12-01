#include <naughtynodes/encoded/registers.hpp>

#include <algorithm>
#include <deque>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <variant>

namespace naughtynodes::encoded {
using foundation::Integer;
using foundation::ExecutionError;
using foundation::Undefined;

RegisterTable::RegisterTable(std::shared_ptr<foundation::Context> context, std::uint32_t domain, std::uint32_t initial,
    std::vector<Integer> counters, RegisterSelection selection, ScalarProgram program, std::uint32_t terminal,
    std::vector<std::uint64_t> offsets, std::vector<std::uint32_t> targets, std::vector<std::uint32_t> guards,
    std::vector<std::uint32_t> updates, std::vector<std::uint8_t> consumes, std::vector<std::uint8_t> finals)
    : context_(std::move(context)), domain_(domain), domain_size_(0), initial_(initial), terminal_(terminal),
      counters_(std::move(counters)), selection_(selection), identity_(foundation::next_identity()),
      program_(std::move(program)), offsets_(std::move(offsets)), targets_(std::move(targets)), guards_(std::move(guards)),
      updates_(std::move(updates)), consumes_(std::move(consumes)), finals_(std::move(finals)) {
    if (!context_) throw std::invalid_argument("Missing register table context.");
    const auto size = context_->type(foundation::TypeId{domain_}).domain_size;
    if (!size) throw std::invalid_argument("Register table requires a finite event domain.");
    domain_size_ = *size;
    const auto maximum = std::numeric_limits<std::uint32_t>::max();
    if (finals_.empty() || finals_.size() > maximum || targets_.size() > maximum ||
        initial_ >= finals_.size() || counters_.size() > maximum ||
        offsets_.size() != finals_.size() + 1 ||
        offsets_.front() != 0 || offsets_.back() != targets_.size() || !std::is_sorted(offsets_.begin(), offsets_.end()) ||
        guards_.size() != targets_.size() || updates_.size() != targets_.size() * counters_.size() ||
        consumes_.size() != targets_.size())
        throw std::invalid_argument("Invalid register CSR layout or initial config.");
    if (selection_ != RegisterSelection::Existential && selection_ != RegisterSelection::Priority &&
        selection_ != RegisterSelection::Unique) throw std::invalid_argument("Unknown register selection.");
    foundation::Budget validation;
    program_.validate_fields(counters_);
    if (!program_.domains()[0].minimum || !program_.domains()[0].maximum ||
        *program_.domains()[0].minimum != Integer(0) || *program_.domains()[0].maximum != Integer(domain_size_).subtract(Integer(1), validation))
        throw std::invalid_argument("Register program must use its finite input domain.");
    program_.require(terminal_, 1);
    for (std::size_t edge = 0; edge < targets_.size(); ++edge) {
        if (targets_[edge] >= finals_.size() || consumes_[edge] > 1)
            throw std::invalid_argument("Invalid register rule references or consumption.");
        program_.require(guards_[edge], 1);
        const auto begin = updates_.begin() + edge * counters_.size();
        program_.validate_updates(std::vector<std::uint32_t>(begin, begin + counters_.size()));
    }
    for (auto final : finals_) if (final > 1) throw std::invalid_argument("Invalid register final flag.");
}

std::uint64_t RegisterTable::byte_count() const noexcept {
    auto bytes = sizeof(*this) + counters_.size() * sizeof(Integer) + program_.byte_count() +
        offsets_.size() * sizeof(std::uint64_t) + targets_.size() * (2 * sizeof(std::uint32_t) + 1) +
        updates_.size() * sizeof(std::uint32_t) + finals_.size();
    for (const auto& value : counters_) bytes += value.byte_count();
    return bytes;
}

std::uint64_t RegisterTable::storage_size(std::uint32_t locations, std::uint32_t transitions,
    std::uint32_t instructions, std::uint64_t integer_bytes, std::uint32_t fields) {
    foundation::Budget size;
    const auto row_bytes = (2 + std::uint64_t{fields}) * sizeof(std::uint32_t) + 1;
    if (transitions && row_bytes > std::numeric_limits<std::uint64_t>::max() / transitions)
        throw std::invalid_argument("Register allocation size overflow.");
    size.allocate(sizeof(RegisterTable));
    size.allocate((std::uint64_t{locations} + 1) * sizeof(std::uint64_t) + locations);
    size.allocate(std::uint64_t{transitions} * row_bytes);
    size.allocate(std::uint64_t{fields} * (sizeof(Integer) + sizeof(std::uint32_t)));
    size.allocate(std::uint64_t{instructions} * (sizeof(ScalarInstruction) + sizeof(std::uint32_t)));
    size.allocate(integer_bytes);
    return size.usage().bytes;
}

transition::AcceptanceResult RegisterTable::run(const std::vector<std::uint32_t>& word, foundation::Limits limits) const {
    foundation::Budget budget(limits);
    for (std::size_t position = 0; position < word.size(); ++position) {
        const auto symbol = word[position];
        budget.location().position = position;
        budget.step();
        if (symbol >= domain_size_) throw ExecutionError("Register input is outside the event domain.", budget.usage(), budget.location(), "input-domain");
    }
    budget.location() = {};
    struct Config {
        std::size_t position;
        std::uint32_t location;
        std::vector<Integer> fields;
        bool operator==(const Config&) const = default;
    };
    struct Hash {
        std::size_t operator()(const Config& config) const noexcept {
            auto hash = (config.position * 0x9e3779b9) ^ (std::size_t{config.location} << 1);
            for (const auto& value : config.fields) hash = hash * 31 + value.hash();
            return hash;
        }
    };
    std::unordered_set<Config, Hash> seen;
    std::deque<const Config*> queue;
    auto enqueue = [&](std::size_t position, std::uint32_t location, const std::vector<Integer>& fields) {
        budget.step();
        budget.allocate(fields.size() * sizeof(Integer));
        Config config{position, location, {}};
        config.fields.reserve(fields.size());
        for (const auto& value : fields) config.fields.push_back(value.copy(budget));
        if (seen.contains(config)) return;
        budget.state();
        budget.allocate(sizeof(Config) + sizeof(const Config*));
        queue.push_back(&*seen.insert(std::move(config)).first);
    };
    enqueue(0, initial_, counters_);
    ScalarEvaluation expressions(program_, budget);
    budget.allocate(targets_.size() * sizeof(std::uint64_t));
    std::vector<std::uint64_t> enabled;
    enabled.reserve(targets_.size());
    std::optional<Undefined> failure;
    while (!queue.empty()) {
        const auto& config = *queue.front(); queue.pop_front();
        budget.location() = {config.position, config.location, std::nullopt, std::nullopt, std::nullopt};
        const bool at_end = config.position == word.size();
        std::optional<Integer> event;
        if (!at_end) { budget.allocate(4); event = Integer(word[config.position]); }
        expressions.reset(config.fields, event ? &*event : nullptr);
        if (at_end && finals_[config.location] && std::get<bool>(expressions.evaluate(terminal_))) return {true, budget.usage()};
        enabled.clear();
        for (auto edge = offsets_[config.location]; edge < offsets_[config.location + 1]; ++edge) {
            budget.location().rule = edge;
            budget.step();
            if ((!consumes_[edge] || !at_end) && std::get<bool>(expressions.evaluate(guards_[edge]))) {
                enabled.push_back(edge);
                if (selection_ == RegisterSelection::Priority) break;
            }
        }
        if (selection_ == RegisterSelection::Unique && enabled.size() > 1)
            throw ExecutionError("Unique register selection encountered overlapping enabled rules.", budget.usage(), budget.location(), "selection-overlap");
        for (auto edge : enabled) {
            budget.location().rule = edge;
            budget.allocate(counters_.size() * sizeof(std::uint32_t));
            const auto begin = updates_.begin() + edge * counters_.size();
            std::vector<Integer> updated;
            try {
                updated = expressions.update(std::vector<std::uint32_t>(begin, begin + counters_.size()));
            } catch (const Undefined& error) {
                if (selection_ != RegisterSelection::Existential) throw;
                if (!failure) {
                    budget.allocate(sizeof(Undefined));
                    failure = error;
                }
                continue;
            }
            budget.transition();
            enqueue(config.position + consumes_[edge], targets_[edge], updated);
        }
    }
    // The representative site is from the failed branch, but usage includes
    // every branch explored while looking for an accepting witness.
    if (failure) throw Undefined(failure->what(), budget.usage(), failure->location(), failure->code());
    return {false, budget.usage()};
}

} // namespace naughtynodes::encoded
