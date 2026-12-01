#include <naughtynodes/encoded/table.hpp>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace naughtynodes::encoded {

AcceptorTable::AcceptorTable(std::shared_ptr<foundation::Context> context, foundation::TypeId domain,
    std::uint32_t domain_size, std::uint32_t initial, std::vector<std::uint64_t> offsets,
    std::vector<std::uint32_t> targets, std::vector<std::uint32_t> inputs, std::vector<std::uint8_t> finals, std::uint64_t origin_identity)
    : context_(std::move(context)), domain_(domain), domain_size_(domain_size), initial_(initial),
      identity_(foundation::next_identity()), origin_identity_(origin_identity), offsets_(std::move(offsets)), targets_(std::move(targets)),
      inputs_(std::move(inputs)), finals_(std::move(finals)) {
    if (!context_ || finals_.empty() || initial_ >= finals_.size() || offsets_.size() != finals_.size() + 1 ||
        offsets_.front() != 0 || offsets_.back() != targets_.size() || inputs_.size() != targets_.size() ||
        !std::is_sorted(offsets_.begin(), offsets_.end())) {
        throw std::invalid_argument("Invalid finite CSR table layout.");
    }
    if (context_->type(domain_).domain_size != domain_size_)
        throw std::invalid_argument("CSR domain size does not match its context.");
    for (auto target : targets_) if (target >= finals_.size()) throw std::invalid_argument("Invalid CSR target.");
    for (auto input : inputs_) {
        if (input != std::numeric_limits<std::uint32_t>::max() && input >= domain_size_) {
            throw std::invalid_argument("Invalid CSR input label.");
        }
    }
    for (auto flag : finals_) if (flag > 1) throw std::invalid_argument("Invalid CSR final-state flag.");
}

transition::AcceptanceResult AcceptorTable::run(const std::vector<std::uint32_t>& word, foundation::Limits limits) const {
    foundation::Budget budget(limits);
    const bool accepted = transition::accepts(word, domain_size_, initial_,
        [&](std::uint64_t state) { return finals_[state] != 0; },
        [&](std::uint64_t state, auto visit) {
            for (auto edge = offsets_[state]; edge < offsets_[state + 1]; ++edge) {
                visit(inputs_[edge] == std::numeric_limits<std::uint32_t>::max()
                    ? std::nullopt : std::optional{inputs_[edge]}, targets_[edge]);
            }
        }, budget);
    return {accepted, budget.usage()};
}

} // namespace naughtynodes::encoded
