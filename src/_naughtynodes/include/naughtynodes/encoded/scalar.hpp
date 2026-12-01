#pragma once

#include <naughtynodes/foundation/integer.hpp>
#include <optional>
#include <variant>
#include <vector>

namespace naughtynodes::encoded {
// One Encoded instruction language. Machine expressions enter only through an adapter.
enum class ScalarOpcode { Integer, Boolean, Field, BooleanField, SymbolField, SymbolValue, InputValue,
    AtEnd, Add, Subtract, Less, Equal, And, Or, Not };
struct ScalarInstruction {
    ScalarOpcode opcode;
    std::uint32_t first, second;
    foundation::Integer literal;
};
struct ScalarDomain {
    std::optional<foundation::Integer> minimum, maximum;
};
using ScalarValue = std::variant<foundation::Integer, bool>;

class ScalarProgram final {
public:
    // Field types: natural integer (0), Boolean (1), or a bound scalar domain (2 + index).
    ScalarProgram(std::vector<std::uint32_t> kinds, std::vector<ScalarInstruction> instructions,
        std::vector<ScalarDomain> domains);
    const std::vector<std::uint32_t>& kinds() const noexcept { return kinds_; }
    const std::vector<ScalarInstruction>& instructions() const noexcept { return instructions_; }
    const std::vector<ScalarDomain>& domains() const noexcept { return domains_; }
    bool contains(const foundation::Integer&, foundation::Budget&, std::uint32_t kind = 2) const;
    void validate_fields(const std::vector<foundation::Integer>&) const;
    void require(std::uint32_t root, std::uint32_t kind) const;
    void validate_updates(const std::vector<std::uint32_t>&) const;
    std::uint64_t byte_count() const noexcept;
private:
    std::vector<std::uint32_t> kinds_, types_;
    std::vector<ScalarInstruction> instructions_;
    std::vector<ScalarDomain> domains_;
};

// Request-local memoization, reset for each old config; nonrecursive and demand-driven.
class ScalarEvaluation final {
public:
    ScalarEvaluation(const ScalarProgram&, foundation::Budget&);
    void reset(const std::vector<foundation::Integer>& fields, const foundation::Integer* event);
    const ScalarValue& evaluate(std::uint32_t root);
    std::vector<foundation::Integer> update(const std::vector<std::uint32_t>& roots);
private:
    const ScalarProgram& program_;
    foundation::Budget& budget_;
    const std::vector<foundation::Integer>* fields_ = nullptr;
    const foundation::Integer* event_ = nullptr;
    std::vector<std::optional<ScalarValue>> values_;
    std::vector<std::uint32_t> computed_, pending_;
};
}
