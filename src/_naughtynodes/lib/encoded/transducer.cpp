#include <naughtynodes/encoded/transducer.hpp>

#include <algorithm>

namespace naughtynodes::encoded {
std::uint64_t TransducerTable::storage_size(std::uint64_t states, std::uint64_t transitions, std::uint64_t symbols) {
    return sizeof(TransducerTable) + sizeof(std::uint64_t) * (2 * (states + 1) + transitions + 1) +
        sizeof(std::uint32_t) * (2 * transitions + symbols) + states;
}

std::uint64_t TransducerTable::byte_count() const noexcept {
    return storage_size(state_count(), transition_count(), emissions_.size() + final_outputs_.size());
}

TransducerTable::TransducerTable(std::shared_ptr<foundation::Context> context, std::uint32_t input_domain,
    std::uint32_t output_domain, std::uint32_t initial, std::vector<std::uint64_t> offsets,
    std::vector<std::uint32_t> targets, std::vector<std::uint32_t> inputs, std::vector<std::uint8_t> finals,
    std::vector<std::uint64_t> emission_offsets, std::vector<std::uint32_t> emissions,
    std::vector<std::uint64_t> final_offsets, std::vector<std::uint32_t> final_outputs)
    : context_(std::move(context)), input_(input_domain), output_(output_domain), initial_(initial), domain_size_(0),
      identity_(foundation::next_identity()), offsets_(std::move(offsets)), emission_offsets_(std::move(emission_offsets)),
      final_offsets_(std::move(final_offsets)), targets_(std::move(targets)), inputs_(std::move(inputs)),
      emissions_(std::move(emissions)), final_outputs_(std::move(final_outputs)), finals_(std::move(finals)) {
    if (!context_) throw std::invalid_argument("Missing transducer table context.");
    const auto in = context_->type(foundation::TypeId{input_}).domain_size;
    const auto out = context_->type(foundation::TypeId{output_}).domain_size;
    if (!in || !out) throw std::invalid_argument("Transducer table requires finite domains.");
    domain_size_ = *in;
    auto valid_offsets = [](const auto& array, std::size_t count, std::size_t size) {
        return array.size() == count + 1 && array.front() == 0 && array.back() == size &&
               std::is_sorted(array.begin(), array.end());
    };
    if (finals_.empty() || initial_ >= finals_.size() || inputs_.size() != targets_.size() ||
        !valid_offsets(offsets_, finals_.size(), targets_.size()) ||
        !valid_offsets(emission_offsets_, targets_.size(), emissions_.size()) ||
        !valid_offsets(final_offsets_, finals_.size(), final_outputs_.size()))
        throw std::invalid_argument("Invalid subsequential CSR layout.");
    for (auto target : targets_) if (target >= finals_.size()) throw std::invalid_argument("Invalid CSR target.");
    for (auto input : inputs_) if (input >= *in) throw std::invalid_argument("Invalid CSR input.");
    for (auto output : emissions_) if (output >= *out) throw std::invalid_argument("Invalid CSR output.");
    for (auto output : final_outputs_) if (output >= *out) throw std::invalid_argument("Invalid final output.");
    for (std::size_t state = 0; state < finals_.size(); ++state) {
        if (finals_[state] > 1 || (!finals_[state] && final_offsets_[state] != final_offsets_[state + 1]))
            throw std::invalid_argument("Invalid final-state output.");
        for (auto edge = offsets_[state] + 1; edge < offsets_[state + 1]; ++edge)
            if (inputs_[edge - 1] >= inputs_[edge]) throw std::invalid_argument("CSR input guards must be sorted and disjoint.");
    }
}

bool TransducerTable::advance(std::uint32_t& state, std::optional<std::uint32_t> symbol,
    std::vector<std::uint32_t>& output, foundation::Budget& budget) const {
    budget.step();
    budget.location().location = state;
    if (state >= finals_.size() || (symbol && *symbol >= domain_size_))
        throw foundation::ExecutionError("Invalid transducer config or input.", budget.usage(), budget.location());
    auto emit = [&](const auto& data, std::uint64_t begin, std::uint64_t end) {
        budget.step(end - begin);
        budget.allocate((end - begin) * sizeof(std::uint32_t));
        output.insert(output.end(), data.begin() + begin, data.begin() + end);
    };
    if (!symbol) {
        if (!finals_[state]) return false;
        emit(final_outputs_, final_offsets_[state], final_offsets_[state + 1]);
        return true;
    }
    auto lo = offsets_[state], hi = offsets_[state + 1];
    while (lo < hi) {
        budget.step();
        const auto mid = lo + (hi - lo) / 2;
        if (inputs_[mid] < *symbol) lo = mid + 1; else hi = mid;
    }
    if (lo == offsets_[state + 1] || inputs_[lo] != *symbol) return false;
    budget.transition();
    emit(emissions_, emission_offsets_[lo], emission_offsets_[lo + 1]);
    state = targets_[lo];
    return true;
}

transition::TransductionResult TransducerTable::run(const std::vector<std::uint32_t>& word, foundation::Limits limits) const {
    foundation::Budget budget(limits);
    for (std::size_t position = 0; position < word.size(); ++position) {
        budget.location().position = position;
        budget.step();
        if (word[position] >= domain_size_)
            throw foundation::ExecutionError("Symbol is outside the input domain.", budget.usage(), budget.location(), "input-domain");
    }
    std::vector<std::uint32_t> output;
    auto state = initial_;
    for (std::size_t position = 0; position < word.size(); ++position) {
        budget.location().position = position;
        if (!advance(state, word[position], output, budget)) return {std::nullopt, budget.usage()};
    }
    budget.location().position = word.size();
    if (!advance(state, std::nullopt, output, budget)) return {std::nullopt, budget.usage()};
    return {std::move(output), budget.usage()};
}

TransducerTableStep TransducerTable::step(std::uint32_t state, std::uint32_t symbol, foundation::Limits limits) const {
    foundation::Budget budget(limits);
    std::vector<std::uint32_t> output;
    if (!advance(state, symbol, output, budget)) return {state, std::nullopt, budget.usage()};
    return {state, std::move(output), budget.usage()};
}

transition::TransductionResult TransducerTable::terminal(std::uint32_t state, foundation::Limits limits) const {
    foundation::Budget budget(limits);
    std::vector<std::uint32_t> output;
    if (!advance(state, std::nullopt, output, budget)) return {std::nullopt, budget.usage()};
    return {std::move(output), budget.usage()};
}
} // namespace naughtynodes::encoded
