#include <naughtynodes/encoded/value_output.hpp>
#include <limits>
#include <stdexcept>
#include <variant>

namespace naughtynodes::encoded {
using foundation::Integer;
using foundation::Budget;
using foundation::ExecutionError;
using Roots = std::vector<std::uint32_t>;

ValueOutputTable::ValueOutputTable(std::shared_ptr<foundation::Context> context, std::uint32_t domain,
    std::uint32_t initial, std::vector<Integer> fields, bool priority,
    ScalarProgram program, std::uint32_t output_kind, std::uint32_t terminal, std::vector<ValueRule> rules,
    std::vector<std::optional<Roots>> finals)
    : context_(std::move(context)), identity_(foundation::next_identity()), domain_(domain), initial_(initial),
      terminal_(terminal), output_kind_(output_kind), fields_(std::move(fields)), priority_(priority),
      program_(std::move(program)), rules_(std::move(rules)), finals_(std::move(finals)) {
    if (!context_ || initial_ >= finals_.size() || output_kind_ < 2 || output_kind_ >= program_.domains().size() + 2)
        throw std::invalid_argument("Invalid value-output table dimensions.");
    context_->type(foundation::TypeId{domain_});
    const auto capacity = std::numeric_limits<std::uint32_t>::max();
    if (finals_.size() > capacity || rules_.size() > capacity)
        throw std::invalid_argument("Value-output table index capacity exceeded.");
    program_.validate_fields(fields_);
    program_.require(terminal_, 1);
    auto emission = [&](const Roots& roots) {
        for (auto root : roots) program_.require(root, output_kind_);
    };
    rows_.resize(finals_.size());
    for (std::uint32_t i = 0; i < rules_.size(); ++i) {
        const auto& rule = rules_[i];
        if (rule.source >= rows_.size() || rule.target >= rows_.size())
            throw std::invalid_argument("Invalid value rule references.");
        program_.require(rule.guard, 1);
        program_.validate_updates(rule.updates);
        emission(rule.emission);
        rows_[rule.source].push_back(i);
    }
    for (const auto& word : finals_) if (word) emission(*word);
}

std::uint64_t ValueOutputTable::storage_size(std::uint64_t fields, std::uint64_t instructions,
    std::uint64_t locations, std::uint64_t rules, std::uint64_t roots, std::uint64_t integer_bytes) {
    Budget budget;
    auto array = [&](std::uint64_t n, std::uint64_t size) {
        if (n > std::numeric_limits<std::uint64_t>::max() / size)
            throw std::invalid_argument("Value table storage size overflow.");
        budget.allocate(n * size);
    };
    budget.allocate(sizeof(ValueOutputTable));
    array(fields, sizeof(Integer) + sizeof(std::uint32_t)); array(instructions, sizeof(ScalarInstruction) + sizeof(std::uint32_t));
    array(locations, sizeof(Roots) + sizeof(std::optional<Roots>));
    array(rules, sizeof(ValueRule) + sizeof(std::uint32_t)); array(roots, sizeof(std::uint32_t));
    budget.allocate(integer_bytes);
    return budget.usage().bytes;
}

std::uint64_t ValueOutputTable::byte_count() const {
    std::uint64_t integers = 0, roots = 0;
    for (const auto& field : fields_) integers += field.byte_count();
    for (const auto& instruction : program_.instructions()) integers += instruction.literal.byte_count();
    for (const auto& rule : rules_) roots += rule.updates.size() + rule.emission.size();
    for (const auto& word : finals_) if (word) roots += word->size();
    integers += program_.domains().size() * sizeof(ScalarDomain);
    for (const auto& domain : program_.domains()) {
        if (domain.minimum) integers += domain.minimum->byte_count();
        if (domain.maximum) integers += domain.maximum->byte_count();
    }
    return storage_size(fields_.size(), program_.instructions().size(), finals_.size(), rules_.size(), roots, integers);
}

std::optional<std::vector<Integer>> ValueOutputTable::advance(std::uint32_t& location,
    std::vector<Integer>& fields, const Integer* event, ScalarEvaluation& expressions, Budget& budget) const {
    budget.location().location = location;
    budget.state();
    expressions.reset(fields, event);
    auto flag = [&](std::uint32_t reg) { return std::get<bool>(expressions.evaluate(reg)); };
    auto emit = [&](const Roots& roots) {
        std::vector<Integer> output;
        for (auto root : roots) {
            budget.step();
            const auto& value = std::get<Integer>(expressions.evaluate(root));
            if (!program_.contains(value, budget, output_kind_))
                throw ExecutionError("Output value is outside its domain.", budget.usage(), budget.location(), "output-domain");
            budget.allocate(sizeof(Integer));
            output.push_back(value.copy(budget));
        }
        return output;
    };
    if (!event) {
        if (!finals_[location] || !flag(terminal_)) return std::nullopt;
        return emit(*finals_[location]);
    }
    const ValueRule* selected = nullptr;
    for (auto index : rows_[location]) {
        budget.location().rule = index;
        budget.step();
        if (flag(rules_[index].guard)) {
            if (selected) throw ExecutionError("Unique value selection encountered overlapping rules.", budget.usage(), budget.location(), "selection-overlap");
            selected = &rules_[index];
            if (priority_) break;
        }
    }
    if (!selected) return std::nullopt;
    budget.location().rule = static_cast<std::uint64_t>(selected - rules_.data());
    budget.transition();
    auto updated = expressions.update(selected->updates);
    budget.location().field.reset();
    auto output = emit(selected->emission); // Outputs and updates both read the old config.
    fields = std::move(updated);
    location = selected->target;
    return output;
}

ValueOutputResult ValueOutputTable::run(const std::vector<Integer>& word, foundation::Limits limits) const {
    Budget budget(limits);
    for (std::size_t position = 0; position < word.size(); ++position) {
        budget.location().position = position;
        budget.step();
        if (!program_.contains(word[position], budget))
            throw ExecutionError("Input value is outside the event domain.", budget.usage(), budget.location(), "input-domain");
    }
    budget.location() = {};
    ScalarEvaluation expressions(program_, budget);
    budget.allocate(fields_.size() * sizeof(Integer));
    std::vector<Integer> fields;
    for (const auto& value : fields_) fields.push_back(value.copy(budget));
    std::vector<Integer> output;
    auto location = initial_;
    for (std::size_t position = 0;; ++position) {
        budget.location() = {position, location, std::nullopt, std::nullopt, std::nullopt};
        const bool final = position == word.size();
        auto next = advance(location, fields, final ? nullptr : &word[position], expressions, budget);
        if (!next) return {std::nullopt, budget.usage()};
        budget.step(next->size());
        budget.allocate(next->size() * sizeof(Integer));
        for (auto& value : *next) output.push_back(std::move(value));
        if (final) return {std::move(output), budget.usage()};
    }
}

ValueOutputCursor::ValueOutputCursor(std::shared_ptr<const ValueOutputTable> table, foundation::Limits limits)
    : table_(std::move(table)), location_(0) {
    if (!table_) throw std::invalid_argument("Missing value-output program.");
    Budget budget(limits);
    budget.allocate(sizeof(ValueOutputCursor) + table_->fields_.size() * sizeof(Integer));
    for (const auto& value : table_->fields_) fields_.push_back(value.copy(budget));
    location_ = table_->initial_;
    initial_usage_ = budget.usage();
}

ValueOutputResult ValueOutputCursor::advance(const Integer* event, foundation::Limits limits) {
    if (closed_) throw std::invalid_argument("Value-output continuation is closed.");
    Budget budget(limits);
    budget.location() = {position_, location_, std::nullopt, std::nullopt, std::nullopt};
    try {
        budget.step();
        if (event && !table_->program_.contains(*event, budget))
            throw ExecutionError("Input value is outside the event domain.", budget.usage(), budget.location(), "input-domain");
        ScalarEvaluation expressions(table_->program_, budget);
        auto output = table_->advance(location_, fields_, event, expressions, budget);
        if (!event || !output) close();
        else ++position_;
        return {std::move(output), budget.usage()};
    } catch (...) {
        close();
        throw;
    }
}

ValueOutputResult ValueOutputCursor::step(const Integer& event, foundation::Limits limits) {
    return advance(&event, limits);
}
ValueOutputResult ValueOutputCursor::finish(foundation::Limits limits) {
    return advance(nullptr, limits);
}
}
