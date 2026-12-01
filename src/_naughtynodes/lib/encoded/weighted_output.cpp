#include <naughtynodes/encoded/weighted_output.hpp>
#include <algorithm>
#include <bit>
#include <map>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace naughtynodes::encoded {
using foundation::Integer;
WeightedOutputTable::WeightedOutputTable(std::shared_ptr<foundation::Context> context, std::uint32_t domain,
    std::uint32_t output_domain, std::uint32_t initial, std::vector<std::vector<WeightedOutputArc>> rows,
    std::vector<std::vector<WordWeight>> finals)
    : context_(std::move(context)), domain_(domain), output_domain_(output_domain), width_(0), initial_(initial),
      identity_(foundation::next_identity()), rows_(std::move(rows)), finals_(std::move(finals)) {
    if (!context_) throw std::invalid_argument("Missing weighted output context.");
    auto width = context_->type(foundation::TypeId{domain_}).domain_size;
    auto outputs = context_->type(foundation::TypeId{output_domain_}).domain_size;
    if (!width || !outputs || rows_.empty() || rows_.size() > UINT32_MAX || initial_ >= rows_.size() || finals_.size() != rows_.size())
        throw std::invalid_argument("Invalid finite weighted output domains or controls.");
    width_ = *width;
    auto validate = [&](const auto& word, const Integer& weight) {
        if (weight.negative()) throw std::invalid_argument("Weighted output needs natural weights.");
        for (auto label : word) if (label >= *outputs) throw std::invalid_argument("Invalid output label.");
    };
    for (auto& row : rows_) {
        for (const auto& arc : row) {
            if (arc.input >= width_ || arc.target >= rows_.size()) throw std::invalid_argument("Invalid weighted output arc.");
            validate(arc.output, arc.weight);
        }
        std::stable_sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.input < b.input; });
    }
    for (const auto& alternatives : finals_) for (const auto& final : alternatives) validate(final.output, final.weight);
}
std::uint64_t WeightedOutputTable::transition_count() const noexcept {
    std::uint64_t count = 0;
    for (const auto& row : rows_) count += row.size();
    return count;
}
std::uint64_t WeightedOutputTable::terminal_count() const noexcept {
    std::uint64_t count = 0;
    for (const auto& row : finals_) count += row.size();
    return count;
}
std::uint64_t WeightedOutputTable::byte_count() const noexcept {
    auto bytes = sizeof(*this) + rows_.size() * sizeof(rows_[0]) + finals_.size() * sizeof(finals_[0]);
    for (const auto& row : rows_) for (const auto& arc : row)
        bytes += sizeof(WeightedOutputArc) + 4 * arc.output.size() + arc.weight.byte_count();
    for (const auto& alternatives : finals_) for (const auto& final : alternatives)
        bytes += sizeof(WordWeight) + 4 * final.output.size() + final.weight.byte_count();
    return bytes;
}
std::uint64_t WeightedOutputTable::storage_size(std::uint32_t states, std::uint32_t edges,
    std::uint64_t terminals, std::uint64_t symbols, std::uint64_t integer_bytes) {
    foundation::Budget budget;
    budget.allocate(sizeof(WeightedOutputTable));
    budget.allocate(std::uint64_t{states} * (sizeof(std::vector<WeightedOutputArc>) + sizeof(std::vector<WordWeight>)));
    budget.allocate(std::uint64_t{edges} * sizeof(WeightedOutputArc));
    if (terminals > UINT64_MAX / sizeof(WordWeight))
        throw foundation::ResourceLimit("Terminal storage capacity exceeded.", budget.usage());
    budget.allocate(terminals * sizeof(WordWeight));
    if (symbols > UINT64_MAX / 4) throw foundation::ResourceLimit("Output storage capacity exceeded.", budget.usage());
    budget.allocate(4 * symbols);
    budget.allocate(integer_bytes);
    return budget.usage().bytes;
}
WeightedOutputResult WeightedOutputTable::run(const std::vector<std::uint32_t>& word, foundation::Limits limits) const {
    foundation::Budget budget(limits);
    for (std::size_t position = 0; position < word.size(); ++position) {
        budget.location().position = position;
        const auto label = word[position];
        budget.step();
        if (label >= width_) throw foundation::ExecutionError("Weighted output input is outside the event domain.", budget.usage(), budget.location(), "input-domain");
    }
    budget.location().position.reset();
    using Word = std::vector<std::uint32_t>;
    using Config = std::pair<std::uint32_t, Word>;
    using Frontier = std::map<Config, Integer>;
    auto concat = [&](const Word& left, const Word& right) {
        budget.step(left.size() + right.size());
        budget.allocate(4 * (left.size() + right.size()));
        Word result = left;
        result.insert(result.end(), right.begin(), right.end());
        return result;
    };
    auto insert = [&](Frontier& target, Config key, const Integer& value) {
        if (value.zero()) return;
        budget.step((1 + key.second.size()) * (1 + std::bit_width(target.size())));
        auto found = target.find(key);
        if (found == target.end()) {
            budget.state();
            budget.allocate(sizeof(Frontier::value_type));
            target.emplace(std::move(key), value.copy(budget));
        } else found->second = found->second.add(value, budget);
    };
    Frontier current;
    insert(current, {initial_, {}}, Integer(1));
    for (auto label : word) {
        Frontier following;
        for (const auto& [config, weight] : current) {
            const auto& row = rows_[config.first];
            std::size_t lo = 0, hi = row.size();
            while (lo < hi) {
                budget.step();
                auto mid = lo + (hi - lo) / 2;
                if (row[mid].input < label) lo = mid + 1; else hi = mid;
            }
            for (auto i = lo; i < row.size(); ++i) {
                budget.step();
                const auto& arc = row[i];
                if (arc.input != label) break;
                budget.transition();
                auto contribution = weight.multiply(arc.weight, budget);
                if (!contribution.zero()) insert(following, {arc.target, concat(config.second, arc.output)}, contribution);
            }
        }
        current = std::move(following);
    }
    Frontier totals;
    for (const auto& [config, weight] : current) {
        for (const auto& final : finals_[config.first]) {
            budget.step();
            auto contribution = weight.multiply(final.weight, budget);
            if (!contribution.zero()) insert(totals, {0, concat(config.second, final.output)}, contribution);
        }
    }
    std::vector<WordWeight> result;
    for (const auto& [config, weight] : totals) {
        budget.allocate(sizeof(WordWeight) + 4 * config.second.size());
        budget.step(config.second.size() + 1);
        result.push_back({config.second, weight.copy(budget)});
    }
    return {std::move(result), budget.usage()};
}
} // namespace naughtynodes::encoded

namespace naughtynodes::encoded {
namespace {
using Word = std::vector<std::uint32_t>;
using Controls = std::vector<std::uint32_t>;
template<class C> using WeightedFrontier = std::map<std::pair<C, Word>, Integer>;

Word join_words(const Word& left, const Word& right, foundation::Budget& budget) {
    budget.step(left.size() + right.size());
    budget.allocate(4 * (left.size() + right.size()));
    Word result = left;
    result.insert(result.end(), right.begin(), right.end());
    return result;
}
template<class C>
void contribute(WeightedFrontier<C>& target, C config, Word output, const Integer& value, foundation::Budget& budget) {
    if (value.zero()) return;
    const auto controls = [&] { if constexpr (std::is_same_v<C, Controls>) return config.size(); else return std::size_t{1}; }();
    budget.step((1 + controls + output.size()) * (1 + std::bit_width(target.size())));
    auto key = std::make_pair(std::move(config), std::move(output));
    auto found = target.find(key);
    if (found == target.end()) {
        budget.state();
        budget.allocate(sizeof(typename WeightedFrontier<C>::value_type));
        target.emplace(std::move(key), value.copy(budget));
    } else found->second = found->second.add(value, budget);
}
WeightedFrontier<std::uint32_t> feed_factor(const WeightedOutputTable& table, std::uint32_t state,
    const Word& word, foundation::Budget& budget) {
    WeightedFrontier<std::uint32_t> current;
    contribute(current, state, {}, Integer(1), budget);
    for (auto label : word) {
        WeightedFrontier<std::uint32_t> following;
        for (const auto& [key, weight] : current) {
            const auto& row = table.rows()[key.first];
            std::size_t lo = 0, hi = row.size();
            while (lo < hi) {
                budget.step();
                auto mid = lo + (hi - lo) / 2;
                if (row[mid].input < label) lo = mid + 1; else hi = mid;
            }
            for (auto i = lo; i < row.size(); ++i) {
                budget.step();
                const auto& arc = row[i];
                if (arc.input != label) break;
                budget.transition();
                auto value = weight.multiply(arc.weight, budget);
                if (!value.zero()) contribute(following, arc.target, join_words(key.second, arc.output, budget), value, budget);
            }
        }
        current = std::move(following);
    }
    return current;
}
WeightedFrontier<Controls> advance_factors(const std::vector<std::shared_ptr<const WeightedOutputTable>>& factors,
    const Controls& config, const Word& word, bool final, foundation::Budget& budget) {
    WeightedFrontier<Controls> current;
    contribute(current, Controls{}, join_words({}, word, budget), Integer(1), budget);
    for (std::size_t i = 0; i < factors.size() && !current.empty(); ++i) {
        WeightedFrontier<Controls> following;
        const auto& factor = *factors[i];
        for (const auto& [prefix, contribution] : current) {
            auto fed = feed_factor(factor, config[i], prefix.second, budget);
            for (const auto& [next, weight] : fed) {
                auto value = contribution.multiply(weight, budget);
                auto insert = [&](const Word& output, const Integer& w) {
                    budget.allocate(4 * (prefix.first.size() + 1));
                    budget.step(prefix.first.size() + 1);
                    auto states = prefix.first;
                    states.push_back(next.first);
                    contribute(following, std::move(states), join_words({}, output, budget), w, budget);
                };
                if (final) {
                    for (const auto& terminal : factor.finals()[next.first]) {
                        budget.step();
                        auto w = value.multiply(terminal.weight, budget);
                        if (!w.zero()) insert(join_words(next.second, terminal.output, budget), w);
                    }
                } else insert(next.second, value);
            }
        }
        current = std::move(following);
    }
    return current;
}
} // namespace

WeightedOutputView::WeightedOutputView(std::vector<std::shared_ptr<const WeightedOutputTable>> factors)
    : identity_(foundation::next_identity()), factors_(std::move(factors)) {
    if (factors_.empty()) throw std::invalid_argument("Weighted view requires a nonempty factor sequence.");
    for (std::size_t i = 0; i < factors_.size(); ++i) {
        if (!factors_[i]) throw std::invalid_argument("Missing weighted factor owner.");
        if (i && (factors_[i-1]->context_id() != factors_[i]->context_id() ||
                  factors_[i-1]->output_domain_id() != factors_[i]->domain_id()))
            throw std::invalid_argument("Weighted view factors have incompatible domains.");
    }
}
WeightedOutputResult WeightedOutputView::run(const Word& word, foundation::Limits limits) const {
    foundation::Budget budget(limits);
    for (std::size_t position = 0; position < word.size(); ++position) {
        budget.location().position = position;
        const auto label = word[position];
        budget.step();
        if (label >= factors_.front()->width_)
            throw foundation::ExecutionError("Weighted output input is outside the event domain.", budget.usage(), budget.location(), "input-domain");
    }
    budget.location().position.reset();
    Controls initial;
    budget.allocate(4 * factors_.size());
    for (const auto& factor : factors_) { budget.step(); initial.push_back(factor->initial()); }
    WeightedFrontier<Controls> current;
    contribute(current, std::move(initial), {}, Integer(1), budget);
    for (auto label : word) {
        WeightedFrontier<Controls> following;
        for (const auto& [key, contribution] : current) {
            auto successors = advance_factors(factors_, key.first, {label}, false, budget);
            for (const auto& [next, weight] : successors) {
                budget.allocate(4 * next.first.size());
                contribute(following, next.first, join_words(key.second, next.second, budget),
                           contribution.multiply(weight, budget), budget);
            }
        }
        current = std::move(following);
    }
    WeightedFrontier<std::uint32_t> totals;
    for (const auto& [key, contribution] : current) {
        auto terminals = advance_factors(factors_, key.first, {}, true, budget);
        for (const auto& [next, weight] : terminals)
            contribute(totals, std::uint32_t{0}, join_words(key.second, next.second, budget),
                       contribution.multiply(weight, budget), budget);
    }
    std::vector<WordWeight> outputs;
    for (const auto& [key, weight] : totals) {
        budget.allocate(sizeof(WordWeight));
        outputs.push_back({join_words({}, key.second, budget), weight.copy(budget)});
    }
    return {std::move(outputs), budget.usage()};
}

void WeightedOutputCursor::validate(const Word& word, const Integer& weight, foundation::Budget& budget) const {
    budget.step();
    if (weight.negative()) throw foundation::ExecutionError("Weighted provider requires natural weights.", budget.usage());
    for (auto label : word) {
        budget.step();
        if (label >= output_width_) throw foundation::ExecutionError("Weighted provider returned an invalid output.", budget.usage(), budget.location(), "output-domain");
    }
}
WeightedConfigsResult WeightedOutputCursor::publish(Frontier next, foundation::Budget& budget) {
    std::vector<std::uint32_t> configs;
    for (const auto& [key, weight] : next) {
        budget.step();
        if (configs.empty() || configs.back() != key.first) {
            budget.allocate(8); // resident config vector and returned copy
            configs.push_back(key.first);
        }
    }
    current_ = std::move(next);
    configs_ = configs;
    active_ = true;
    return {std::move(configs), budget.usage()};
}
WeightedConfigsResult WeightedOutputCursor::start(std::uint32_t initial, foundation::Limits limits) {
    foundation::Budget budget(limits);
    if (active_) throw foundation::ExecutionError("Weighted cursor is already active.", budget.usage());
    Frontier current;
    contribute(current, initial, {}, Integer(1), budget);
    return publish(std::move(current), budget);
}
WeightedConfigsResult WeightedOutputCursor::advance(std::uint32_t label,
    const std::vector<std::vector<WeightedOutputArc>>& rows, foundation::Limits limits) {
    foundation::Budget budget(limits);
    if (!active_ || rows.size() != configs_.size())
        throw foundation::ExecutionError("Weighted cursor rows do not match its requested configs.", budget.usage());
    active_ = false; // a failed batch cannot be resumed as if it had succeeded
    for (const auto& row : rows) for (const auto& arc : row) {
        validate(arc.output, arc.weight, budget);
        if (arc.input != label) throw foundation::ExecutionError("Weighted provider returned a different input label.", budget.usage());
    }
    Frontier next;
    std::size_t index = 0;
    for (const auto& [key, weight] : current_) {
        while (configs_[index] != key.first) { budget.step(); ++index; }
        for (const auto& arc : rows[index]) {
            budget.transition();
            auto value = weight.multiply(arc.weight, budget);
            if (!value.zero()) contribute(next, arc.target, join_words(key.second, arc.output, budget), value, budget);
        }
    }
    return publish(std::move(next), budget);
}
WeightedOutputResult WeightedOutputCursor::finish(const std::vector<std::vector<WordWeight>>& finals,
    foundation::Limits limits) {
    foundation::Budget budget(limits);
    if (!active_ || finals.size() != configs_.size())
        throw foundation::ExecutionError("Weighted cursor terminals do not match its requested configs.", budget.usage());
    active_ = false;
    for (const auto& alternatives : finals) for (const auto& final : alternatives) validate(final.output, final.weight, budget);
    Frontier totals;
    std::size_t index = 0;
    for (const auto& [key, weight] : current_) {
        while (configs_[index] != key.first) { budget.step(); ++index; }
        for (const auto& final : finals[index]) {
            auto value = weight.multiply(final.weight, budget);
            if (!value.zero()) contribute(totals, std::uint32_t{0}, join_words(key.second, final.output, budget), value, budget);
        }
    }
    std::vector<WordWeight> outputs;
    for (const auto& [key, weight] : totals) {
        budget.allocate(sizeof(WordWeight));
        outputs.push_back({join_words({}, key.second, budget), weight.copy(budget)});
    }
    current_.clear(); configs_.clear();
    return {std::move(outputs), budget.usage()};
}
} // namespace naughtynodes::encoded
