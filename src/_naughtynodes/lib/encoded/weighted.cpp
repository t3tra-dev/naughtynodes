#include <naughtynodes/encoded/weighted.hpp>

#include <algorithm>
#include <map>
#include <stdexcept>
#include <utility>

namespace naughtynodes::encoded {
using foundation::Integer;

NaturalTable::NaturalTable(std::shared_ptr<foundation::Context> context, std::uint32_t domain, std::uint32_t initial,
    std::vector<std::uint64_t> offsets, std::vector<std::uint32_t> targets, std::vector<std::uint32_t> inputs,
    std::vector<Integer> weights, std::vector<Integer> finals)
    : context_(std::move(context)), domain_(domain), domain_size_(0), initial_(initial), identity_(foundation::next_identity()),
      offsets_(std::move(offsets)), targets_(std::move(targets)), inputs_(std::move(inputs)),
      weights_(std::move(weights)), finals_(std::move(finals)) {
    if (!context_) throw std::invalid_argument("Missing natural-weight table context.");
    const auto size = context_->type(foundation::TypeId{domain_}).domain_size;
    if (!size) throw std::invalid_argument("Natural-weight table requires a finite event domain.");
    domain_size_ = *size;
    if (finals_.empty() || initial_ >= finals_.size() || offsets_.size() != finals_.size() + 1 ||
        offsets_.front() != 0 || offsets_.back() != targets_.size() || !std::is_sorted(offsets_.begin(), offsets_.end()) ||
        inputs_.size() != targets_.size() || weights_.size() != targets_.size())
        throw std::invalid_argument("Invalid natural-weight CSR layout.");
    for (std::size_t state = 0; state < finals_.size(); ++state)
        sorted_.push_back(std::is_sorted(inputs_.begin() + offsets_[state], inputs_.begin() + offsets_[state + 1]));
    for (auto target : targets_) if (target >= finals_.size()) throw std::invalid_argument("Invalid weighted target.");
    for (auto input : inputs_) if (input >= domain_size_) throw std::invalid_argument("Invalid weighted input.");
    for (const auto& weight : weights_) if (weight.negative()) throw std::invalid_argument("Negative edge weight.");
    for (const auto& final : finals_) if (final.negative()) throw std::invalid_argument("Negative terminal weight.");
}

std::uint64_t NaturalTable::byte_count() const noexcept {
    auto bytes = sizeof(*this) + offsets_.size() * sizeof(std::uint64_t) + targets_.size() * 2 * sizeof(std::uint32_t) +
        (weights_.size() + finals_.size()) * sizeof(Integer) + sorted_.size();
    for (const auto& weight : weights_) bytes += weight.byte_count();
    for (const auto& final : finals_) bytes += final.byte_count();
    return bytes;
}

std::uint64_t NaturalTable::storage_size(std::uint32_t states, std::uint32_t transitions, std::uint64_t integer_bytes) {
    foundation::Budget size;
    size.allocate(sizeof(NaturalTable));
    size.allocate((std::uint64_t{states} + 1) * sizeof(std::uint64_t) + states);
    size.allocate(std::uint64_t{transitions} * 2 * sizeof(std::uint32_t));
    size.allocate((std::uint64_t{states} + transitions) * sizeof(Integer));
    size.allocate(integer_bytes);
    return size.usage().bytes;
}

WeightResult NaturalTable::run(const std::vector<std::uint32_t>& word, foundation::Limits limits) const {
    foundation::Budget budget(limits);
    for (std::size_t position = 0; position < word.size(); ++position) {
        budget.location().position = position;
        const auto label = word[position];
        budget.step();
        if (label >= domain_size_) throw foundation::ExecutionError("Weighted input is outside the event domain.", budget.usage(), budget.location(), "input-domain");
    }
    budget.location().position.reset();
    using Frontier = std::map<std::uint32_t, Integer>;
    auto insert = [&](Frontier& frontier, std::uint32_t state) -> Integer& {
        auto found = frontier.find(state);
        if (found != frontier.end()) return found->second;
        budget.state();
        budget.allocate(sizeof(Frontier::value_type));
        return frontier.emplace(state, Integer()).first->second;
    };
    Frontier current;
    budget.allocate(sizeof(std::uint32_t));
    insert(current, initial_) = Integer(1);
    for (auto label : word) {
        Frontier following;
        for (const auto& [state, weight] : current) {
            auto first = offsets_[state], last = offsets_[state + 1];
            if (sorted_[state]) {
                auto lo = first, hi = last;
                while (lo < hi) {
                    budget.step();
                    const auto mid = lo + (hi - lo) / 2;
                    if (inputs_[mid] < label) lo = mid + 1; else hi = mid;
                }
                first = lo;
            }
            for (auto edge = first; edge < last; ++edge) {
                budget.step();
                if (inputs_[edge] != label) {
                    if (sorted_[state]) break;
                    continue;
                }
                budget.transition();
                auto contribution = weight.multiply(weights_[edge], budget);
                auto& total = insert(following, targets_[edge]);
                total = total.add(contribution, budget);
            }
        }
        current = std::move(following);
    }
    Integer result;
    for (const auto& [state, weight] : current) {
        budget.step();
        result = result.add(weight.multiply(finals_[state], budget), budget);
    }
    return {std::move(result), budget.usage()};
}

} // namespace naughtynodes::encoded
