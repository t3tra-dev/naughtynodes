#include <naughtynodes/foundation/context.hpp>

#include <atomic>
#include <limits>
#include <stdexcept>
#include <utility>

namespace naughtynodes::foundation {

std::uint64_t next_identity() {
    static std::atomic<std::uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
}

Context::Context() : identity_(next_identity()) {}
std::uint64_t Context::identity() const noexcept { return identity_; }

const TypeRecord& Context::type(TypeId id) const {
    if (id.value >= types_.size()) {
        throw std::invalid_argument("Unknown type ID in this context.");
    }
    return types_[id.value];
}

std::uint32_t Context::intern_type(const std::string& name, const std::vector<std::uint32_t>& parameters) {
    if (name.empty()) {
        throw std::invalid_argument("A type needs a definition name.");
    }
    std::vector<TypeId> ids;
    ids.reserve(parameters.size());
    for (auto parameter : parameters) {
        type(TypeId{parameter});
        ids.push_back(TypeId{parameter});
    }
    for (std::size_t i = 0; i < types_.size(); ++i) {
        const auto& record = types_[i];
        if (!record.domain_size && record.name == name && record.parameters == ids) {
            return static_cast<std::uint32_t>(i);
        }
    }
    if (types_.size() >= std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("Type ID space exhausted.");
    }
    auto id = static_cast<std::uint32_t>(types_.size());
    types_.push_back(TypeRecord{name, std::move(ids), std::nullopt});
    return id;
}

std::uint32_t Context::new_domain(std::uint32_t size) {
    if (types_.size() >= std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("Type ID space exhausted.");
    }
    auto id = static_cast<std::uint32_t>(types_.size());
    types_.push_back(TypeRecord{"finite-symbol", {}, size});
    return id;
}

} // namespace naughtynodes::foundation
