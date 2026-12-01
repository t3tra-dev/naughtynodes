#include <naughtynodes/encoded/lowering/from_machine.hpp>

namespace naughtynodes::encoded::lowering {
TransducerTableResult from_transducer(const machine::TransducerStorage& source, foundation::Limits limits) {
    foundation::Budget budget(limits);
    std::uint64_t symbols = 0;
    for (const auto& word : source.emissions()) { budget.step(); symbols += word.size(); }
    for (const auto& word : source.final_outputs()) { budget.step(); symbols += word.size(); }
    budget.allocate(TransducerTable::storage_size(source.state_count(), source.transition_count(), symbols));
    std::vector<std::uint64_t> offsets{0}, emission_offsets{0}, final_offsets{0};
    std::vector<std::uint32_t> targets, inputs, emissions, final_outputs;
    for (std::uint32_t state = 0; state < source.state_count(); ++state) {
        budget.step(); budget.state();
        for (const auto& [symbol, index] : source.row(state)) {
            budget.step(); budget.transition();
            const auto& output = source.emissions()[index];
            budget.step(output.size());
            targets.push_back(source.control().records()[index].target.value); inputs.push_back(symbol);
            emissions.insert(emissions.end(), output.begin(), output.end()); emission_offsets.push_back(emissions.size());
        }
        offsets.push_back(targets.size());
        const auto& final = source.final_outputs()[state];
        budget.step(final.size());
        final_outputs.insert(final_outputs.end(), final.begin(), final.end()); final_offsets.push_back(final_outputs.size());
    }
    budget.step(source.state_count() + source.transition_count());
    auto result = std::make_shared<TransducerTable>(source.context(), source.domain_id(), source.output_domain_id(),
        static_cast<std::uint32_t>(source.control().initial()), std::move(offsets), std::move(targets), std::move(inputs),
        source.control().finals(), std::move(emission_offsets), std::move(emissions), std::move(final_offsets), std::move(final_outputs));
    auto usage = budget.usage();
    usage.states -= result->state_count(); usage.transitions -= result->transition_count();
    usage.bytes -= result->byte_count(); // Successful publication observes the owned table once.
    return {std::move(result), usage};
}
} // namespace naughtynodes::encoded::lowering
