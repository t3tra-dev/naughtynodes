#include <naughtynodes/encoded/scalar.hpp>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace naughtynodes::encoded {
using foundation::Integer;
using foundation::Budget;
using foundation::Undefined;

bool ScalarProgram::contains(const Integer& value, Budget& budget, std::uint32_t kind) const {
    const auto& domain = domains_.at(kind - 2);
    return (!domain.minimum || value.compare(*domain.minimum, budget) >= 0) &&
           (!domain.maximum || value.compare(*domain.maximum, budget) <= 0);
}

ScalarProgram::ScalarProgram(std::vector<std::uint32_t> kinds, std::vector<ScalarInstruction> instructions,
    std::vector<ScalarDomain> domains)
    : kinds_(std::move(kinds)), instructions_(std::move(instructions)),
      domains_(std::move(domains)) {
    if (domains_.empty() || std::any_of(kinds_.begin(), kinds_.end(), [&](auto k) { return k >= domains_.size() + 2; }) ||
        kinds_.size() > std::numeric_limits<std::uint32_t>::max() ||
        instructions_.size() > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("Invalid scalar program dimensions or field kinds.");
    Budget validation;
    for (const auto& [opcode, a, b, literal] : instructions_) {
        std::uint32_t kind = 0;
        switch (opcode) {
        case ScalarOpcode::Integer: case ScalarOpcode::InputValue:
            kind = opcode == ScalarOpcode::Integer ? 0 : 2;
            if (a || b || (kind >= 2 && !contains(literal, validation, kind)))
                throw std::invalid_argument("Invalid scalar literal or EOF input value.");
            break;
        case ScalarOpcode::SymbolValue:
            kind = a;
            if (kind < 2 || kind >= domains_.size() + 2 || b || !contains(literal, validation, kind))
                throw std::invalid_argument("Invalid typed scalar literal.");
            break;
        case ScalarOpcode::Boolean:
            if (a > 1 || b) throw std::invalid_argument("Invalid Boolean constant.");
            kind = 1; break;
        case ScalarOpcode::Field: case ScalarOpcode::BooleanField: case ScalarOpcode::SymbolField:
            if (a >= kinds_.size()) throw std::invalid_argument("Invalid scalar field index.");
            kind = opcode == ScalarOpcode::Field ? 0 : opcode == ScalarOpcode::BooleanField ? 1 : kinds_[a];
            if (b || kinds_[a] != kind || (opcode == ScalarOpcode::SymbolField && kind < 2))
                throw std::invalid_argument("Scalar field index or kind does not match its declaration.");
            break;
        case ScalarOpcode::AtEnd:
            if (a || b) throw std::invalid_argument("Invalid EOF operands.");
            kind = 1; break;
        case ScalarOpcode::Add: case ScalarOpcode::Subtract: case ScalarOpcode::Less:
            require(a, 0); require(b, 0); kind = opcode == ScalarOpcode::Less ? 1 : 0; break;
        case ScalarOpcode::Equal:
            if (a >= types_.size() || b >= types_.size() || types_[a] == 1 || types_[a] != types_[b])
                throw std::invalid_argument("Scalar equality requires matching numeric or symbol types.");
            kind = 1; break;
        case ScalarOpcode::And: case ScalarOpcode::Or:
            require(a, 1); require(b, 1); kind = 1; break;
        case ScalarOpcode::Not:
            require(a, 1);
            if (b) throw std::invalid_argument("Invalid unary operands.");
            kind = 1; break;
        default: throw std::invalid_argument("Unknown scalar opcode.");
        }
        if (opcode != ScalarOpcode::Integer && opcode != ScalarOpcode::SymbolValue &&
            opcode != ScalarOpcode::InputValue && !literal.zero())
            throw std::invalid_argument("Unexpected scalar literal.");
        types_.push_back(kind);
    }
}

void ScalarProgram::require(std::uint32_t root, std::uint32_t kind) const {
    if (root >= types_.size() || types_[root] != kind)
        throw std::invalid_argument("Scalar root must name an earlier register of the declared type.");
}
void ScalarProgram::validate_fields(const std::vector<Integer>& fields) const {
    if (fields.size() != kinds_.size()) throw std::invalid_argument("Scalar field count does not match.");
    Budget validation;
    for (std::size_t i = 0; i < fields.size(); ++i) {
        const auto& value = fields[i];
        if ((kinds_[i] == 0 && value.negative()) ||
            (kinds_[i] == 1 && !(value.zero() || value == Integer(1))) ||
            (kinds_[i] >= 2 && !contains(value, validation, kinds_[i])))
            throw std::invalid_argument("Initial scalar field violates its type or domain.");
    }
}
void ScalarProgram::validate_updates(const std::vector<std::uint32_t>& roots) const {
    if (roots.size() != kinds_.size()) throw std::invalid_argument("Scalar update arity does not match.");
    for (std::size_t i = 0; i < roots.size(); ++i) require(roots[i], kinds_[i]);
}
std::uint64_t ScalarProgram::byte_count() const noexcept {
    std::uint64_t bytes = (kinds_.size() + types_.size()) * sizeof(std::uint32_t) + instructions_.size() * sizeof(ScalarInstruction);
    for (const auto& instruction : instructions_) bytes += instruction.literal.byte_count();
    bytes += domains_.size() * sizeof(ScalarDomain);
    for (const auto& domain : domains_) {
        if (domain.minimum) bytes += domain.minimum->byte_count();
        if (domain.maximum) bytes += domain.maximum->byte_count();
    }
    return bytes;
}

ScalarEvaluation::ScalarEvaluation(const ScalarProgram& program, Budget& budget) : program_(program), budget_(budget) {
    const auto size = program.instructions().size();
    budget.allocate(size * (sizeof(std::optional<ScalarValue>) + 3 * sizeof(std::uint32_t)));
    budget.step(size);
    values_.resize(size); computed_.reserve(size); pending_.reserve(2 * size);
}
void ScalarEvaluation::reset(const std::vector<Integer>& fields, const Integer* event) {
    budget_.step(computed_.size());
    for (auto reg : computed_) values_[reg].reset();
    computed_.clear(); fields_ = &fields; event_ = event;
}
const ScalarValue& ScalarEvaluation::evaluate(std::uint32_t root) {
    pending_.push_back(root);
    auto number = [&](std::uint32_t reg) -> const Integer& { return std::get<Integer>(*values_[reg]); };
    auto flag = [&](std::uint32_t reg) { return std::get<bool>(*values_[reg]); };
    while (!pending_.empty()) {
        const auto reg = pending_.back();
        budget_.location().instruction = reg;
        budget_.step();
        if (values_[reg]) { pending_.pop_back(); continue; }
        const auto& instruction = program_.instructions()[reg];
        const auto a = instruction.first, b = instruction.second;
        unsigned arity = 0;
        switch (instruction.opcode) {
        case ScalarOpcode::Add: case ScalarOpcode::Subtract: case ScalarOpcode::Less:
        case ScalarOpcode::Equal: case ScalarOpcode::And: case ScalarOpcode::Or: arity = 2; break;
        case ScalarOpcode::Not: arity = 1; break;
        default: break;
        }
        if (arity && !values_[a]) { pending_.push_back(a); continue; }
        if (arity == 2 && !values_[b]) { pending_.push_back(b); continue; }
        auto& value = values_[reg];
        switch (instruction.opcode) {
        case ScalarOpcode::Integer: case ScalarOpcode::SymbolValue: value = instruction.literal.copy(budget_); break;
        case ScalarOpcode::Boolean: value = a != 0; break;
        case ScalarOpcode::BooleanField: value = !(*fields_)[a].zero(); break;
        case ScalarOpcode::Field: case ScalarOpcode::SymbolField: value = (*fields_)[a].copy(budget_); break;
        case ScalarOpcode::InputValue: value = (event_ ? *event_ : instruction.literal).copy(budget_); break;
        case ScalarOpcode::AtEnd: value = event_ == nullptr; break;
        case ScalarOpcode::Add: value = number(a).add(number(b), budget_); break;
        case ScalarOpcode::Subtract: value = number(a).subtract(number(b), budget_); break;
        case ScalarOpcode::Less: value = number(a).compare(number(b), budget_) < 0; break;
        case ScalarOpcode::Equal: value = number(a).compare(number(b), budget_) == 0; break;
        case ScalarOpcode::And: value = flag(a) && flag(b); break;
        case ScalarOpcode::Or: value = flag(a) || flag(b); break;
        case ScalarOpcode::Not: value = !flag(a); break;
        }
        computed_.push_back(reg); pending_.pop_back();
    }
    return *values_[root];
}
std::vector<Integer> ScalarEvaluation::update(const std::vector<std::uint32_t>& roots) {
    budget_.allocate(roots.size() * sizeof(Integer));
    std::vector<Integer> result;
    result.reserve(roots.size());
    for (std::size_t i = 0; i < roots.size(); ++i) {
        budget_.location().field = i;
        budget_.step();
        const auto& value = evaluate(roots[i]);
        budget_.location().instruction = roots[i];
        const auto kind = program_.kinds()[i];
        if (kind == 1) {
            budget_.allocate(4); result.emplace_back(std::get<bool>(value) ? 1 : 0);
        } else {
            const auto& number = std::get<Integer>(value);
            if (kind == 0 && number.negative())
                throw Undefined("Config update produced a negative natural field.", budget_.usage(), budget_.location(), "field-domain");
            if (kind >= 2 && !program_.contains(number, budget_, kind))
                throw Undefined("Config update is outside its field domain.", budget_.usage(), budget_.location(), "field-domain");
            result.push_back(number.copy(budget_));
        }
    }
    return result;
}
}
