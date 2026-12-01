#pragma once

#include <naughtynodes/foundation/context.hpp>
#include <naughtynodes/transition/acceptance.hpp>

#include <memory>
#include <vector>

namespace naughtynodes::encoded {

// CSR/SoA execution representation. It has no dependency on MachineIR storage.
class AcceptorTable {
public:
    AcceptorTable(std::shared_ptr<foundation::Context> context, foundation::TypeId domain, std::uint32_t domain_size,
                  std::uint32_t initial, std::vector<std::uint64_t> offsets, std::vector<std::uint32_t> targets,
                  std::vector<std::uint32_t> inputs, std::vector<std::uint8_t> finals,
                  std::uint64_t origin_identity = 0);
    std::uint64_t identity() const noexcept { return identity_; }
    std::uint64_t origin_identity() const noexcept { return origin_identity_; }
    std::uint64_t context_id() const noexcept { return context_->identity(); }
    std::uint32_t domain_id() const noexcept { return domain_.value; }
    std::uint64_t state_count() const noexcept { return finals_.size(); }
    std::uint64_t transition_count() const noexcept { return targets_.size(); }
    std::uint64_t byte_count() const noexcept {
        return sizeof(*this) + offsets_.size() * sizeof(std::uint64_t) +
            targets_.size() * 2 * sizeof(std::uint32_t) + finals_.size();
    }
    static std::uint64_t storage_size(std::uint32_t states, std::uint32_t transitions) {
        return sizeof(AcceptorTable) + (std::uint64_t{states} + 1) * sizeof(std::uint64_t) +
            std::uint64_t{transitions} * 2 * sizeof(std::uint32_t) + states;
    }
    std::uint32_t initial() const noexcept { return initial_; }
    const std::vector<std::uint64_t>& offsets() const noexcept { return offsets_; }
    const std::vector<std::uint32_t>& targets() const noexcept { return targets_; }
    const std::vector<std::uint32_t>& inputs() const noexcept { return inputs_; }
    const std::vector<std::uint8_t>& finals() const noexcept { return finals_; }
    transition::AcceptanceResult run(const std::vector<std::uint32_t>& word, foundation::Limits limits = {}) const;

private:
    std::shared_ptr<foundation::Context> context_;
    foundation::TypeId domain_;
    std::uint32_t domain_size_, initial_;
    std::uint64_t identity_, origin_identity_;
    std::vector<std::uint64_t> offsets_;
    std::vector<std::uint32_t> targets_, inputs_;
    std::vector<std::uint8_t> finals_;
};

struct TableResult {
    std::shared_ptr<AcceptorTable> table;
    foundation::Usage usage;
};

} // namespace naughtynodes::encoded
