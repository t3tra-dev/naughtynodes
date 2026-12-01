#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace naughtynodes::foundation {

template <typename Tag> struct Id {
    std::uint32_t value;
    bool operator==(const Id&) const = default;
};

using TypeId = Id<struct TypeTag>;

struct TypeRecord {
    std::string name;
    std::vector<TypeId> parameters;
    std::optional<std::uint32_t> domain_size;
};

// Context owns semantic definitions, never snapshots or evaluation caches.
class Context {
public:
    Context();
    std::uint64_t identity() const noexcept;
    std::uint32_t intern_type(const std::string& name, const std::vector<std::uint32_t>& parameters);
    std::uint32_t new_domain(std::uint32_t size);
    const TypeRecord& type(TypeId id) const;

private:
    std::uint64_t identity_;
    std::vector<TypeRecord> types_;
};

std::uint64_t next_identity();

} // namespace naughtynodes::foundation
