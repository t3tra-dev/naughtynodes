#pragma once
#include <naughtynodes/foundation/context.hpp>
#include <naughtynodes/foundation/budget.hpp>
#include <map>
#include <memory>
#include <vector>

namespace naughtynodes::encoded {
struct RankedPair {
    std::uint32_t left, right, output, rank;
};
struct RewriteResult {
    std::vector<std::uint32_t> output;
    foundation::Usage usage;
};
class RankedTable {
public:
    RankedTable(std::shared_ptr<foundation::Context>, std::uint32_t domain, std::vector<RankedPair>);
    std::uint64_t identity() const noexcept { return identity_; }
    std::uint64_t context_id() const noexcept { return context_->identity(); }
    std::uint32_t domain_id() const noexcept { return domain_; }
    std::uint64_t rule_count() const noexcept { return rules_.size(); }
    std::vector<RankedPair> rules() const;
    static std::uint64_t storage_size(std::uint32_t rules);
    std::uint64_t byte_count() const noexcept;
    RewriteResult run(const std::vector<std::uint32_t>&, foundation::Limits = {}) const;
private:
    std::shared_ptr<foundation::Context> context_;
    std::uint32_t domain_, width_;
    std::uint64_t identity_;
    std::map<std::pair<std::uint32_t, std::uint32_t>, RankedPair> rules_;
};
} // namespace naughtynodes::encoded
