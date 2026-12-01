#pragma once

#include <naughtynodes/foundation/context.hpp>
#include <naughtynodes/encoded/scalar.hpp>
#include <naughtynodes/transition/acceptance.hpp>

#include <memory>
#include <vector>

namespace naughtynodes::encoded {

enum class RegisterSelection { Existential, Priority, Unique };

class RegisterTable final {
public:
    RegisterTable(std::shared_ptr<foundation::Context> context, std::uint32_t domain, std::uint32_t initial,
        std::vector<foundation::Integer> counters, RegisterSelection selection, ScalarProgram program,
        std::uint32_t terminal, std::vector<std::uint64_t> offsets, std::vector<std::uint32_t> targets,
        std::vector<std::uint32_t> guards, std::vector<std::uint32_t> updates, std::vector<std::uint8_t> consumes,
        std::vector<std::uint8_t> finals);
    std::uint64_t identity() const noexcept { return identity_; }
    std::uint64_t context_id() const noexcept { return context_->identity(); }
    std::uint32_t domain_id() const noexcept { return domain_; }
    std::uint64_t location_count() const noexcept { return finals_.size(); }
    std::uint64_t transition_count() const noexcept { return targets_.size(); }
    std::uint64_t instruction_count() const noexcept { return program_.instructions().size(); }
    std::uint64_t byte_count() const noexcept;
    static std::uint64_t storage_size(std::uint32_t locations, std::uint32_t transitions,
                                     std::uint32_t instructions, std::uint64_t integer_bytes, std::uint32_t fields);
    std::uint32_t field_count() const noexcept { return static_cast<std::uint32_t>(counters_.size()); }
    RegisterSelection selection() const noexcept { return selection_; }
    std::uint32_t initial() const noexcept { return initial_; }
    std::uint32_t terminal() const noexcept { return terminal_; }
    const std::vector<foundation::Integer>& counters() const noexcept { return counters_; }
    const ScalarProgram& program() const noexcept { return program_; }
    const std::vector<std::uint64_t>& offsets() const noexcept { return offsets_; }
    const std::vector<std::uint32_t>& targets() const noexcept { return targets_; }
    const std::vector<std::uint32_t>& guards() const noexcept { return guards_; }
    const std::vector<std::uint32_t>& updates() const noexcept { return updates_; }
    const std::vector<std::uint8_t>& consumes() const noexcept { return consumes_; }
    const std::vector<std::uint8_t>& finals() const noexcept { return finals_; }
    transition::AcceptanceResult run(const std::vector<std::uint32_t>& word, foundation::Limits limits = {}) const;
private:
    std::shared_ptr<foundation::Context> context_;
    std::uint32_t domain_, domain_size_, initial_, terminal_;
    std::vector<foundation::Integer> counters_;
    RegisterSelection selection_;
    std::uint64_t identity_;
    ScalarProgram program_;
    std::vector<std::uint64_t> offsets_;
    std::vector<std::uint32_t> targets_, guards_, updates_;
    std::vector<std::uint8_t> consumes_, finals_;
};

} // namespace naughtynodes::encoded
