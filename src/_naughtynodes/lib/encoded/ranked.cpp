#include <naughtynodes/encoded/ranked.hpp>
#include <bit>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace naughtynodes::encoded {
RankedTable::RankedTable(std::shared_ptr<foundation::Context> context, std::uint32_t domain, std::vector<RankedPair> rules)
    : context_(std::move(context)), domain_(domain), width_(0), identity_(foundation::next_identity()) {
    if (!context_) throw std::invalid_argument("Missing ranked rewrite context.");
    auto size = context_->type(foundation::TypeId{domain_}).domain_size;
    if (!size) throw std::invalid_argument("Ranked rewrite requires finite token symbols.");
    width_ = *size;
    for (const auto& rule : rules) {
        if (rule.left >= width_ || rule.right >= width_ || rule.output >= width_ ||
            !rules_.emplace(std::pair{rule.left, rule.right}, rule).second)
            throw std::invalid_argument("Ranked pairs must be unique and in the token domain.");
    }
}
std::uint64_t RankedTable::storage_size(std::uint32_t rules) {
    return sizeof(RankedTable) + std::uint64_t{rules} * (sizeof(decltype(rules_)::value_type) + 3 * sizeof(void*));
}
std::uint64_t RankedTable::byte_count() const noexcept { return storage_size(static_cast<std::uint32_t>(rules_.size())); }
std::vector<RankedPair> RankedTable::rules() const {
    std::vector<RankedPair> result;
    result.reserve(rules_.size());
    for (const auto& entry : rules_) result.push_back(entry.second);
    return result;
}
RewriteResult RankedTable::run(const std::vector<std::uint32_t>& word, foundation::Limits limits) const {
    foundation::Budget budget(limits);
    struct Node { std::uint32_t token; std::size_t previous, next, generation; bool alive; };
    struct Candidate {
        std::uint32_t rank, output;
        std::size_t left, right, left_generation, right_generation;
    };
    struct Later {
        bool operator()(const Candidate& a, const Candidate& b) const {
            return std::tie(a.rank, a.left) > std::tie(b.rank, b.left);
        }
    };
    const auto end = word.size();
    std::vector<Node> nodes;
    for (std::size_t i = 0; i < end; ++i) {
        budget.location().position = i;
        budget.step();
        if (word[i] >= width_) throw foundation::ExecutionError("Ranked rewrite input is outside the token domain.", budget.usage(), budget.location(), "input-domain");
        budget.state();
        budget.allocate(sizeof(Node));
        nodes.push_back({word[i], i == 0 ? end : i - 1, i + 1, 0, true});
    }
    budget.location().position.reset();
    std::priority_queue<Candidate, std::vector<Candidate>, Later> queue;
    auto offer = [&](std::size_t left) {
        if (left == end || !nodes[left].alive || nodes[left].next == end) return;
        auto right = nodes[left].next;
        budget.step(1 + std::bit_width(rules_.size()));
        auto found = rules_.find({nodes[left].token, nodes[right].token});
        if (found == rules_.end()) return;
        budget.step(1 + std::bit_width(queue.size()));
        budget.allocate(sizeof(Candidate));
        queue.push({found->second.rank, found->second.output, left, right,
                    nodes[left].generation, nodes[right].generation});
    };
    for (std::size_t i = 0; i < end; ++i) offer(i);
    while (!queue.empty()) {
        budget.step(1 + std::bit_width(queue.size()));
        auto chosen = queue.top();
        queue.pop();
        auto& left = nodes[chosen.left];
        auto& right = nodes[chosen.right];
        if (!left.alive || !right.alive || left.next != chosen.right ||
            left.generation != chosen.left_generation || right.generation != chosen.right_generation) continue;
        budget.transition();
        left.token = chosen.output;
        ++left.generation;
        left.next = right.next;
        if (right.next != end) nodes[right.next].previous = chosen.left;
        right.alive = false;
        offer(left.previous);
        offer(chosen.left);
    }
    std::vector<std::uint32_t> result;
    for (const auto& node : nodes) {
        budget.step();
        if (node.alive) {
            budget.allocate(sizeof(std::uint32_t));
            result.push_back(node.token);
        }
    }
    return {std::move(result), budget.usage()};
}
} // namespace naughtynodes::encoded
