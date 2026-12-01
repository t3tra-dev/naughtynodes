#include <naughtynodes/encoded/lowering/from_machine.hpp>

#include <limits>

namespace naughtynodes::encoded::lowering {

TableResult from_machine(const machine::AcceptorStorage& source, foundation::Limits limits) {
    foundation::Budget budget(limits);
    if (source.state_count() > std::numeric_limits<std::uint32_t>::max() ||
        source.records().size() > std::numeric_limits<std::uint32_t>::max())
        throw foundation::ResourceLimit("Finite CSR index capacity exceeded.", budget.usage());
    budget.allocate(encoded::AcceptorTable::storage_size(source.state_count(), source.records().size()));
    // Check the complete destination size before allocating its arrays.
    for (std::uint64_t i = 0; i < source.state_count(); ++i) { budget.step(); budget.state(); }
    for (std::size_t i = 0; i < source.records().size(); ++i) { budget.step(); budget.transition(); }
    std::vector<std::uint64_t> offsets(source.state_count() + 1, 0);
    for (const auto& edge : source.records()) { budget.step(); ++offsets[edge.source.value + 1]; }
    for (std::size_t i = 1; i < offsets.size(); ++i) { budget.step(); offsets[i] += offsets[i - 1]; }
    auto cursors = offsets;
    std::vector<std::uint32_t> targets(source.records().size()), inputs(source.records().size());
    for (const auto& edge : source.records()) {
        budget.step();
        const auto index = cursors[edge.source.value]++;
        targets[index] = edge.target.value;
        inputs[index] = edge.input ? edge.input->value : std::numeric_limits<std::uint32_t>::max();
    }
    budget.step(source.state_count() + source.records().size());
    auto result = std::make_shared<AcceptorTable>(source.context(), foundation::TypeId{source.domain_id()},
        source.domain_size(), static_cast<std::uint32_t>(source.initial()), std::move(offsets),
        std::move(targets), std::move(inputs), source.finals(), source.identity());
    auto usage = budget.usage();
    usage.bytes -= result->byte_count();
    usage.states -= result->state_count();
    usage.transitions -= result->transition_count();
    return {std::move(result), usage};
}

} // namespace naughtynodes::encoded::lowering
