#pragma once

#include <stdexcept>
#include <cstdint>
#include <string>
#include <optional>

namespace naughtynodes::foundation {

struct Usage {
    std::uint64_t operations = 0, states = 0, transitions = 0, bytes = 0;
};

struct FailureLocation {
    std::optional<std::uint64_t> position, location, rule, field, instruction;
};

// Runtime failures report work completed before the failure.
class ExecutionError : public std::runtime_error {
public:
    ExecutionError(const std::string& message, Usage usage, FailureLocation location = {},
        const std::string& code = "native-contract")
        : std::runtime_error(message), usage_(usage), location_(location), code_(code) {}
    Usage usage() const noexcept { return usage_; }
    FailureLocation location() const noexcept { return location_; }
    const std::string& code() const noexcept { return code_; }
private:
    Usage usage_;
    FailureLocation location_;
    std::string code_;
};

// A partial semantic operation, independent of diagnostic codes. Observation
// interpreters may defer this outcome, but never ordinary ExecutionError or budgets.
class Undefined : public ExecutionError {
public:
    using ExecutionError::ExecutionError;
};

class ResourceLimit : public std::runtime_error {
public:
    explicit ResourceLimit(const std::string& message, Usage usage = {}, FailureLocation location = {})
        : std::runtime_error(message), usage_(usage), location_(location) {}
    Usage usage() const noexcept { return usage_; }
    FailureLocation location() const noexcept { return location_; }
private:
    Usage usage_;
    FailureLocation location_;
};

} // namespace naughtynodes::foundation
