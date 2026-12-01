#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <naughtynodes/foundation/context.hpp>
#include <naughtynodes/encoded/lowering/from_machine.hpp>
#include <naughtynodes/encoded/registers.hpp>
#include <naughtynodes/encoded/value_output.hpp>
#include <naughtynodes/encoded/weighted.hpp>
#include <naughtynodes/encoded/weighted_output.hpp>
#include <naughtynodes/encoded/lexer.hpp>
#include <naughtynodes/encoded/ranked.hpp>
#include <naughtynodes/foundation/diagnostics.hpp>
#include <naughtynodes/machine/storage.hpp>
#include <naughtynodes/machine/minimization.hpp>
#include <naughtynodes/machine/transducer.hpp>

namespace nb = nanobind;
using namespace naughtynodes;

template<class Failure>
void translate_execution_failure(const std::exception_ptr& ptr, void* payload) {
    try { std::rethrow_exception(ptr); }
    catch (const Failure& failure) {
        auto type = nb::borrow<nb::object>(static_cast<PyObject*>(payload));
        auto error = type(failure.what());
        error.attr("usage") = nb::cast(failure.usage());
        error.attr("location") = nb::cast(failure.location());
        error.attr("code") = nb::cast(failure.code());
        PyErr_SetObject(type.ptr(), error.ptr());
    }
}

NB_MODULE(_native, module) {
    module.doc() = "Native core of the naughtynodes automata compiler infrastructure.";
    nb::exception<foundation::ResourceLimit> resource_limit(module, "ResourceLimit", PyExc_RuntimeError);
    nb::register_exception_translator([](const std::exception_ptr& ptr, void* payload) {
        try { std::rethrow_exception(ptr); }
        catch (const foundation::ResourceLimit& failure) {
            auto type = nb::borrow<nb::object>(static_cast<PyObject*>(payload));
            auto error = type(failure.what());
            error.attr("usage") = nb::cast(failure.usage());
            error.attr("location") = nb::cast(failure.location());
            PyErr_SetObject(type.ptr(), error.ptr());
        }
    }, resource_limit.ptr());
    nb::exception<foundation::ExecutionError> execution_error(module, "ExecutionError", PyExc_ValueError);
    nb::register_exception_translator(translate_execution_failure<foundation::ExecutionError>, execution_error.ptr());
    nb::exception<foundation::Undefined> undefined(module, "Undefined", execution_error.ptr());
    nb::register_exception_translator(translate_execution_failure<foundation::Undefined>, undefined.ptr());
    module.def("resource_usage", [](nb::object error) {
        return nb::cast<foundation::Usage>(error.attr("usage"));
    }, nb::arg("error"), "Return consumption attached to a native resource or execution failure.");
    nb::class_<foundation::FailureLocation>(module, "FailureLocation")
        .def_ro("position", &foundation::FailureLocation::position)
        .def_ro("location", &foundation::FailureLocation::location)
        .def_ro("rule", &foundation::FailureLocation::rule)
        .def_ro("field", &foundation::FailureLocation::field)
        .def_ro("instruction", &foundation::FailureLocation::instruction);
    module.def("failure_location", [](nb::object error) {
        return nb::cast<foundation::FailureLocation>(error.attr("location"));
    }, nb::arg("error"));
    module.def("failure_code", [](nb::object error) {
        return nb::cast<std::string>(error.attr("code"));
    }, nb::arg("error"));
    nb::class_<foundation::Limits>(module, "Limits")
        .def(nb::init<std::optional<std::uint64_t>, std::optional<std::uint64_t>, std::optional<std::uint64_t>,
                     std::optional<std::uint64_t>>(), nb::arg("operations") = nb::none(), nb::arg("states") = nb::none(),
             nb::arg("transitions") = nb::none(), nb::arg("bytes") = nb::none());
    nb::class_<foundation::Usage>(module, "Usage")
        .def_ro("operations", &foundation::Usage::operations)
        .def_ro("states", &foundation::Usage::states)
        .def_ro("transitions", &foundation::Usage::transitions)
        .def_ro("bytes", &foundation::Usage::bytes);
    nb::class_<foundation::Integer>(module, "Integer")
        .def(nb::init<bool, std::vector<std::uint32_t>>(), nb::arg("negative"), nb::arg("limbs"))
        .def_prop_ro("negative", &foundation::Integer::negative)
        .def_prop_ro("limbs", &foundation::Integer::limbs);

    nb::enum_<encoded::ScalarOpcode>(module, "ScalarOpcode")
        .value("INTEGER", encoded::ScalarOpcode::Integer)
        .value("BOOLEAN", encoded::ScalarOpcode::Boolean)
        .value("FIELD", encoded::ScalarOpcode::Field)
        .value("AT_END", encoded::ScalarOpcode::AtEnd)
        .value("ADD", encoded::ScalarOpcode::Add)
        .value("SUBTRACT", encoded::ScalarOpcode::Subtract)
        .value("LESS", encoded::ScalarOpcode::Less)
        .value("EQUAL", encoded::ScalarOpcode::Equal)
        .value("AND", encoded::ScalarOpcode::And)
        .value("OR", encoded::ScalarOpcode::Or)
        .value("NOT", encoded::ScalarOpcode::Not)
        .value("BOOLEAN_FIELD", encoded::ScalarOpcode::BooleanField)
        .value("SYMBOL_FIELD", encoded::ScalarOpcode::SymbolField)
        .value("SYMBOL_VALUE", encoded::ScalarOpcode::SymbolValue)
        .value("INPUT_VALUE", encoded::ScalarOpcode::InputValue);
    nb::class_<encoded::ScalarInstruction>(module, "ScalarInstruction")
        .def(nb::init<encoded::ScalarOpcode, std::uint32_t, std::uint32_t, foundation::Integer>(),
             nb::arg("opcode"), nb::arg("first"), nb::arg("second"), nb::arg("literal"))
        .def_ro("opcode", &encoded::ScalarInstruction::opcode)
        .def_ro("first", &encoded::ScalarInstruction::first)
        .def_ro("second", &encoded::ScalarInstruction::second)
        .def_ro("literal", &encoded::ScalarInstruction::literal);
    nb::class_<encoded::ScalarDomain>(module, "ScalarDomain")
        .def(nb::init<std::optional<foundation::Integer>, std::optional<foundation::Integer>>(), nb::arg("minimum"), nb::arg("maximum"))
        .def_ro("minimum", &encoded::ScalarDomain::minimum)
        .def_ro("maximum", &encoded::ScalarDomain::maximum);
    nb::class_<encoded::ScalarProgram>(module, "ScalarProgram")
        .def(nb::init<std::vector<std::uint32_t>, std::vector<encoded::ScalarInstruction>, std::vector<encoded::ScalarDomain>>(),
             nb::arg("kinds"), nb::arg("instructions"), nb::arg("domains"))
        .def_prop_ro("kinds", &encoded::ScalarProgram::kinds)
        .def_prop_ro("instructions", &encoded::ScalarProgram::instructions)
        .def_prop_ro("domains", &encoded::ScalarProgram::domains)
        .def_prop_ro("byte_count", &encoded::ScalarProgram::byte_count);
    nb::class_<encoded::ValueRule>(module, "ValueRule")
        .def(nb::init<std::uint32_t, std::uint32_t, std::uint32_t, std::vector<std::uint32_t>, std::vector<std::uint32_t>>(),
             nb::arg("source"), nb::arg("target"), nb::arg("guard"), nb::arg("updates"), nb::arg("emission"))
        .def_ro("source", &encoded::ValueRule::source)
        .def_ro("target", &encoded::ValueRule::target)
        .def_ro("guard", &encoded::ValueRule::guard)
        .def_ro("updates", &encoded::ValueRule::updates)
        .def_ro("emission", &encoded::ValueRule::emission);
    nb::class_<encoded::ValueOutputResult>(module, "ValueOutputResult")
        .def_ro("output", &encoded::ValueOutputResult::output).def_ro("usage", &encoded::ValueOutputResult::usage);
    nb::class_<encoded::ValueOutputTable>(module, "ValueOutputTable")
        .def(nb::init<std::shared_ptr<foundation::Context>, std::uint32_t, std::uint32_t,
             std::vector<foundation::Integer>, bool,
             encoded::ScalarProgram, std::uint32_t, std::uint32_t, std::vector<encoded::ValueRule>,
             std::vector<std::optional<std::vector<std::uint32_t>>>>(),
             nb::arg("context"), nb::arg("domain"), nb::arg("initial"), nb::arg("fields"),
             nb::arg("priority"), nb::arg("program"), nb::arg("output_kind"), nb::arg("terminal"), nb::arg("rules"), nb::arg("finals"))
        .def_static("storage_size", &encoded::ValueOutputTable::storage_size,
             nb::arg("fields"), nb::arg("instructions"), nb::arg("locations"), nb::arg("rules"), nb::arg("roots"),
             nb::arg("integer_bytes"))
        .def_prop_ro("identity", &encoded::ValueOutputTable::identity)
        .def_prop_ro("context_id", &encoded::ValueOutputTable::context_id)
        .def_prop_ro("domain_id", &encoded::ValueOutputTable::domain_id)
        .def_prop_ro("location_count", &encoded::ValueOutputTable::location_count)
        .def_prop_ro("transition_count", &encoded::ValueOutputTable::transition_count)
        .def_prop_ro("byte_count", &encoded::ValueOutputTable::byte_count)
        .def_prop_ro("program", &encoded::ValueOutputTable::program)
        .def_prop_ro("priority", &encoded::ValueOutputTable::priority)
        .def_prop_ro("initial", &encoded::ValueOutputTable::initial)
        .def_prop_ro("output_kind", &encoded::ValueOutputTable::output_kind)
        .def_prop_ro("terminal", &encoded::ValueOutputTable::terminal)
        .def_prop_ro("fields", &encoded::ValueOutputTable::fields)
        .def_prop_ro("rules", &encoded::ValueOutputTable::rules)
        .def_prop_ro("finals", &encoded::ValueOutputTable::finals)
        .def("run", &encoded::ValueOutputTable::run, nb::arg("word"), nb::arg("limits") = foundation::Limits{},
             nb::call_guard<nb::gil_scoped_release>());

    nb::class_<encoded::ValueOutputCursor>(module, "ValueOutputCursor")
        .def(nb::init<std::shared_ptr<const encoded::ValueOutputTable>, foundation::Limits>(),
             nb::arg("table"), nb::arg("limits") = foundation::Limits{})
        .def_prop_ro("initial_usage", &encoded::ValueOutputCursor::initial_usage)
        .def_prop_ro("closed", &encoded::ValueOutputCursor::closed)
        .def("step", &encoded::ValueOutputCursor::step, nb::arg("event"), nb::arg("limits") = foundation::Limits{})
        .def("finish", &encoded::ValueOutputCursor::finish, nb::arg("limits") = foundation::Limits{})
        .def("close", &encoded::ValueOutputCursor::close);

    nb::enum_<encoded::RegisterSelection>(module, "RegisterSelection")
        .value("EXISTENTIAL", encoded::RegisterSelection::Existential)
        .value("PRIORITY", encoded::RegisterSelection::Priority)
        .value("UNIQUE", encoded::RegisterSelection::Unique);
    nb::class_<encoded::RegisterTable>(module, "RegisterTable")
        .def_static("storage_size", &encoded::RegisterTable::storage_size, nb::arg("locations"), nb::arg("transitions"),
                    nb::arg("instructions"), nb::arg("integer_bytes"), nb::arg("fields"))
        .def(nb::init<std::shared_ptr<foundation::Context>, std::uint32_t, std::uint32_t, std::vector<foundation::Integer>,
                     encoded::RegisterSelection, encoded::ScalarProgram, std::uint32_t,
                     std::vector<std::uint64_t>, std::vector<std::uint32_t>, std::vector<std::uint32_t>,
                     std::vector<std::uint32_t>, std::vector<std::uint8_t>, std::vector<std::uint8_t>>(),
             nb::arg("context"), nb::arg("domain"), nb::arg("initial"), nb::arg("counters"), nb::arg("selection"),
             nb::arg("program"), nb::arg("terminal"), nb::arg("offsets"), nb::arg("targets"), nb::arg("guards"),
             nb::arg("updates"), nb::arg("consumes"), nb::arg("finals"))
        .def_prop_ro("identity", &encoded::RegisterTable::identity)
        .def_prop_ro("context_id", &encoded::RegisterTable::context_id)
        .def_prop_ro("domain_id", &encoded::RegisterTable::domain_id)
        .def_prop_ro("location_count", &encoded::RegisterTable::location_count)
        .def_prop_ro("transition_count", &encoded::RegisterTable::transition_count)
        .def_prop_ro("instruction_count", &encoded::RegisterTable::instruction_count)
        .def_prop_ro("byte_count", &encoded::RegisterTable::byte_count)
        .def_prop_ro("field_count", &encoded::RegisterTable::field_count)
        .def_prop_ro("selection", &encoded::RegisterTable::selection)
        .def_prop_ro("initial", &encoded::RegisterTable::initial)
        .def_prop_ro("terminal", &encoded::RegisterTable::terminal)
        .def_prop_ro("counters", &encoded::RegisterTable::counters)
        .def_prop_ro("program", &encoded::RegisterTable::program)
        .def_prop_ro("offsets", &encoded::RegisterTable::offsets)
        .def_prop_ro("targets", &encoded::RegisterTable::targets)
        .def_prop_ro("guards", &encoded::RegisterTable::guards)
        .def_prop_ro("updates", &encoded::RegisterTable::updates)
        .def_prop_ro("consumes", &encoded::RegisterTable::consumes)
        .def_prop_ro("finals", &encoded::RegisterTable::finals)
        .def("run", &encoded::RegisterTable::run, nb::arg("word"), nb::arg("limits") = foundation::Limits{},
             nb::call_guard<nb::gil_scoped_release>());
    nb::class_<encoded::WeightResult>(module, "WeightResult")
        .def_ro("weight", &encoded::WeightResult::weight)
        .def_ro("usage", &encoded::WeightResult::usage);
    nb::class_<encoded::LexToken>(module, "LexToken")
        .def_ro("rule", &encoded::LexToken::rule)
        .def_ro("begin", &encoded::LexToken::begin)
        .def_ro("end", &encoded::LexToken::end);
    nb::class_<encoded::LexResult>(module, "LexResult")
        .def_ro("tokens", &encoded::LexResult::tokens)
        .def_ro("failure", &encoded::LexResult::failure)
        .def_ro("usage", &encoded::LexResult::usage);
    nb::class_<encoded::LexerTable>(module, "LexerTable")
        .def(nb::init<std::shared_ptr<foundation::Context>, std::uint32_t, std::vector<std::uint64_t>,
             std::vector<std::uint32_t>, std::vector<std::uint32_t>, std::vector<std::uint32_t>, std::vector<std::uint8_t>>(),
             nb::arg("context"), nb::arg("domain"), nb::arg("offsets"), nb::arg("inputs"), nb::arg("targets"),
             nb::arg("accepting"), nb::arg("skip"))
        .def_prop_ro("identity", &encoded::LexerTable::identity)
        .def_prop_ro("context_id", &encoded::LexerTable::context_id)
        .def_prop_ro("domain_id", &encoded::LexerTable::domain_id)
        .def_prop_ro("state_count", &encoded::LexerTable::state_count)
        .def_prop_ro("transition_count", &encoded::LexerTable::transition_count)
        .def_prop_ro("rule_count", &encoded::LexerTable::rule_count)
        .def_prop_ro("offsets", &encoded::LexerTable::offsets)
        .def_prop_ro("inputs", &encoded::LexerTable::inputs)
        .def_prop_ro("targets", &encoded::LexerTable::targets)
        .def_prop_ro("accepting", &encoded::LexerTable::accepting)
        .def_prop_ro("skips", &encoded::LexerTable::skips)
        .def_static("storage_size", &encoded::LexerTable::storage_size, nb::arg("states"), nb::arg("edges"), nb::arg("rules"))
        .def_prop_ro("byte_count", &encoded::LexerTable::byte_count)
        .def("run", &encoded::LexerTable::run, nb::arg("word"), nb::arg("limits") = foundation::Limits{},
             nb::call_guard<nb::gil_scoped_release>());
    nb::class_<encoded::LexerStream>(module, "LexerStream")
        .def(nb::init<std::shared_ptr<const encoded::LexerTable>>(), nb::arg("table"))
        .def_prop_ro("closed", &encoded::LexerStream::closed)
        .def_prop_ro("position", &encoded::LexerStream::position)
        .def_prop_ro("pending_size", &encoded::LexerStream::pending_size)
        .def("feed", &encoded::LexerStream::feed, nb::arg("word"), nb::arg("final") = false,
             nb::arg("limits") = foundation::Limits{}, nb::call_guard<nb::gil_scoped_release>());
    nb::class_<encoded::NaturalTable>(module, "NaturalTable")
        .def_static("storage_size", &encoded::NaturalTable::storage_size,
                    nb::arg("states"), nb::arg("transitions"), nb::arg("integer_bytes"))
        .def(nb::init<std::shared_ptr<foundation::Context>, std::uint32_t, std::uint32_t, std::vector<std::uint64_t>,
                     std::vector<std::uint32_t>, std::vector<std::uint32_t>, std::vector<foundation::Integer>,
                     std::vector<foundation::Integer>>(),
             nb::arg("context"), nb::arg("domain"), nb::arg("initial"), nb::arg("offsets"), nb::arg("targets"),
             nb::arg("inputs"), nb::arg("weights"), nb::arg("finals"))
        .def_prop_ro("identity", &encoded::NaturalTable::identity)
        .def_prop_ro("context_id", &encoded::NaturalTable::context_id)
        .def_prop_ro("domain_id", &encoded::NaturalTable::domain_id)
        .def_prop_ro("state_count", &encoded::NaturalTable::state_count)
        .def_prop_ro("transition_count", &encoded::NaturalTable::transition_count)
        .def_prop_ro("byte_count", &encoded::NaturalTable::byte_count)
        .def("run", &encoded::NaturalTable::run, nb::arg("word"), nb::arg("limits") = foundation::Limits{},
             nb::call_guard<nb::gil_scoped_release>());

    nb::class_<encoded::WordWeight>(module, "WordWeight")
        .def(nb::init<std::vector<std::uint32_t>, foundation::Integer>(), nb::arg("output"), nb::arg("weight"))
        .def_ro("output", &encoded::WordWeight::output).def_ro("weight", &encoded::WordWeight::weight);
    nb::class_<encoded::WeightedOutputArc>(module, "WeightedOutputArc")
        .def(nb::init<std::uint32_t, std::uint32_t, std::vector<std::uint32_t>, foundation::Integer>(),
             nb::arg("input"), nb::arg("target"), nb::arg("output"), nb::arg("weight"))
        .def_ro("input", &encoded::WeightedOutputArc::input).def_ro("target", &encoded::WeightedOutputArc::target)
        .def_ro("output", &encoded::WeightedOutputArc::output).def_ro("weight", &encoded::WeightedOutputArc::weight);
    nb::class_<encoded::WeightedOutputResult>(module, "WeightedOutputResult")
        .def_ro("outputs", &encoded::WeightedOutputResult::outputs).def_ro("usage", &encoded::WeightedOutputResult::usage);
    nb::class_<encoded::WeightedOutputTable>(module, "WeightedOutputTable")
        .def(nb::init<std::shared_ptr<foundation::Context>, std::uint32_t, std::uint32_t, std::uint32_t,
             std::vector<std::vector<encoded::WeightedOutputArc>>, std::vector<std::vector<encoded::WordWeight>>>(),
             nb::arg("context"), nb::arg("domain"), nb::arg("output_domain"), nb::arg("initial"), nb::arg("rows"), nb::arg("finals"))
        .def_prop_ro("identity", &encoded::WeightedOutputTable::identity)
        .def_prop_ro("context_id", &encoded::WeightedOutputTable::context_id)
        .def_prop_ro("domain_id", &encoded::WeightedOutputTable::domain_id)
        .def_prop_ro("output_domain_id", &encoded::WeightedOutputTable::output_domain_id)
        .def_prop_ro("initial", &encoded::WeightedOutputTable::initial)
        .def_prop_ro("rows", &encoded::WeightedOutputTable::rows, nb::rv_policy::copy)
        .def_prop_ro("finals", &encoded::WeightedOutputTable::finals, nb::rv_policy::copy)
        .def_prop_ro("state_count", &encoded::WeightedOutputTable::state_count)
        .def_prop_ro("transition_count", &encoded::WeightedOutputTable::transition_count)
        .def_prop_ro("terminal_count", &encoded::WeightedOutputTable::terminal_count)
        .def_prop_ro("byte_count", &encoded::WeightedOutputTable::byte_count)
        .def_static("storage_size", &encoded::WeightedOutputTable::storage_size,
                    nb::arg("states"), nb::arg("edges"), nb::arg("terminals"), nb::arg("symbols"), nb::arg("integer_bytes"))
        .def("run", &encoded::WeightedOutputTable::run, nb::arg("word"), nb::arg("limits") = foundation::Limits{},
             nb::call_guard<nb::gil_scoped_release>());

    nb::class_<encoded::WeightedOutputView>(module, "WeightedOutputView")
        .def(nb::init<std::vector<std::shared_ptr<const encoded::WeightedOutputTable>>>(), nb::arg("factors"))
        .def_prop_ro("identity", &encoded::WeightedOutputView::identity)
        .def_prop_ro("context_id", &encoded::WeightedOutputView::context_id)
        .def_prop_ro("domain_id", &encoded::WeightedOutputView::domain_id)
        .def_prop_ro("output_domain_id", &encoded::WeightedOutputView::output_domain_id)
        .def_prop_ro("factors", &encoded::WeightedOutputView::factors, nb::rv_policy::copy)
        .def_prop_ro("byte_count", &encoded::WeightedOutputView::byte_count)
        .def("run", &encoded::WeightedOutputView::run, nb::arg("word"), nb::arg("limits") = foundation::Limits{},
             nb::call_guard<nb::gil_scoped_release>());

    nb::class_<encoded::WeightedConfigsResult>(module, "WeightedConfigsResult")
        .def_ro("configs", &encoded::WeightedConfigsResult::configs).def_ro("usage", &encoded::WeightedConfigsResult::usage);
    nb::class_<encoded::WeightedOutputCursor>(module, "WeightedOutputCursor")
        .def(nb::init<std::uint32_t>(), nb::arg("output_width"))
        .def("start", &encoded::WeightedOutputCursor::start, nb::arg("initial"), nb::arg("limits") = foundation::Limits{},
             nb::call_guard<nb::gil_scoped_release>())
        .def("advance", &encoded::WeightedOutputCursor::advance, nb::arg("label"), nb::arg("rows"), nb::arg("limits") = foundation::Limits{},
             nb::call_guard<nb::gil_scoped_release>())
        .def("finish", &encoded::WeightedOutputCursor::finish, nb::arg("finals"), nb::arg("limits") = foundation::Limits{},
             nb::call_guard<nb::gil_scoped_release>());

    nb::class_<encoded::RankedPair>(module, "RankedPair")
        .def(nb::init<std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>(),
             nb::arg("left"), nb::arg("right"), nb::arg("output"), nb::arg("rank"))
        .def_ro("left", &encoded::RankedPair::left).def_ro("right", &encoded::RankedPair::right)
        .def_ro("output", &encoded::RankedPair::output).def_ro("rank", &encoded::RankedPair::rank);
    nb::class_<encoded::RewriteResult>(module, "RewriteResult")
        .def_ro("output", &encoded::RewriteResult::output).def_ro("usage", &encoded::RewriteResult::usage);
    nb::class_<encoded::RankedTable>(module, "RankedTable")
        .def(nb::init<std::shared_ptr<foundation::Context>, std::uint32_t, std::vector<encoded::RankedPair>>(),
             nb::arg("context"), nb::arg("domain"), nb::arg("rules"))
        .def_prop_ro("identity", &encoded::RankedTable::identity)
        .def_prop_ro("context_id", &encoded::RankedTable::context_id)
        .def_prop_ro("domain_id", &encoded::RankedTable::domain_id)
        .def_prop_ro("rule_count", &encoded::RankedTable::rule_count)
        .def_prop_ro("rules", &encoded::RankedTable::rules)
        .def_prop_ro("byte_count", &encoded::RankedTable::byte_count)
        .def_static("storage_size", &encoded::RankedTable::storage_size, nb::arg("rules"))
        .def("run", &encoded::RankedTable::run, nb::arg("word"), nb::arg("limits") = foundation::Limits{},
             nb::call_guard<nb::gil_scoped_release>());

    nb::class_<foundation::Context>(module, "Context")
        .def(nb::init<>())
        .def_prop_ro("identity", &foundation::Context::identity)
        .def("intern_type", &foundation::Context::intern_type, nb::arg("name"), nb::arg("parameters"))
        .def("new_domain", &foundation::Context::new_domain, nb::arg("size"))
        .def("domain_size", [](const foundation::Context& context, std::uint32_t domain) {
            return context.type(foundation::TypeId{domain}).domain_size;
        }, nb::arg("domain"));

    nb::class_<machine::StateHandle>(module, "StateHandle")
        .def_ro("owner", &machine::StateHandle::owner)
        .def_prop_ro("index", [](const machine::StateHandle& state) { return state.state.value; });
    nb::class_<machine::SymbolHandle>(module, "SymbolHandle")
        .def_ro("context", &machine::SymbolHandle::context)
        .def_prop_ro("domain", [](const machine::SymbolHandle& symbol) { return symbol.domain.value; })
        .def_prop_ro("index", [](const machine::SymbolHandle& symbol) { return symbol.symbol.value; });
    nb::class_<transition::Step>(module, "TransitionRecord")
        .def_ro("source", &transition::Step::source)
        .def_ro("target", &transition::Step::target)
        .def_ro("input", &transition::Step::input);
    nb::class_<transition::AcceptanceResult>(module, "AcceptanceResult")
        .def_ro("accepted", &transition::AcceptanceResult::accepted)
        .def_ro("usage", &transition::AcceptanceResult::usage);
    nb::class_<machine::Resident>(module, "Resident")
        .def_ro("identity", &machine::Resident::identity)
        .def_ro("states", &machine::Resident::states)
        .def_ro("transitions", &machine::Resident::transitions)
        .def_ro("bytes", &machine::Resident::bytes);
    nb::class_<machine::ExpansionResult>(module, "ExpansionResult")
        .def_ro("transitions", &machine::ExpansionResult::transitions)
        .def_ro("usage", &machine::ExpansionResult::usage);
    nb::class_<machine::DeterminismResult>(module, "DeterminismResult")
        .def_ro("deterministic", &machine::DeterminismResult::deterministic)
        .def_ro("reason", &machine::DeterminismResult::reason)
        .def_ro("state", &machine::DeterminismResult::state)
        .def_ro("usage", &machine::DeterminismResult::usage);
    nb::class_<machine::StorageResult>(module, "StorageResult")
        .def_ro("storage", &machine::StorageResult::storage)
        .def_ro("usage", &machine::StorageResult::usage);
    nb::class_<machine::EquivalenceResult>(module, "EquivalenceResult")
        .def_ro("counterexample", &machine::EquivalenceResult::counterexample)
        .def_ro("left_accepts", &machine::EquivalenceResult::left_accepts)
        .def_ro("right_accepts", &machine::EquivalenceResult::right_accepts)
        .def_ro("usage", &machine::EquivalenceResult::usage);
    nb::class_<machine::FiniteAcceptor>(module, "FiniteAcceptor")
        .def_prop_ro("identity", &machine::FiniteAcceptor::identity)
        .def_prop_ro("context_id", &machine::FiniteAcceptor::context_id)
        .def_prop_ro("domain_id", &machine::FiniteAcceptor::domain_id)
        .def_prop_ro("cardinality", &machine::FiniteAcceptor::cardinality)
        .def_prop_ro("transition_count", &machine::FiniteAcceptor::transition_count)
        .def_prop_ro("initial", &machine::FiniteAcceptor::initial)
        .def_prop_ro("is_view", &machine::FiniteAcceptor::is_view)
        .def_prop_ro("epsilon_free", &machine::FiniteAcceptor::epsilon_free)
        .def("accepting", &machine::FiniteAcceptor::accepting, nb::arg("state"), nb::arg("limits") = foundation::Limits{},
             nb::call_guard<nb::gil_scoped_release>())
        .def("residents", &machine::FiniteAcceptor::residents)
        .def("transitions", &machine::FiniteAcceptor::transitions, nb::arg("state"), nb::call_guard<nb::gil_scoped_release>())
        .def("expand", &machine::FiniteAcceptor::expand, nb::arg("state"), nb::arg("limits") = foundation::Limits{},
             nb::call_guard<nb::gil_scoped_release>())
        .def("run", &machine::FiniteAcceptor::run, nb::arg("word"), nb::arg("limits") = foundation::Limits{},
             nb::call_guard<nb::gil_scoped_release>())
        .def("deterministic", &machine::FiniteAcceptor::deterministic, nb::arg("limits") = foundation::Limits{},
             nb::call_guard<nb::gil_scoped_release>());
    nb::class_<machine::AcceptorStorage, machine::FiniteAcceptor>(module, "AcceptorStorage")
        .def_prop_ro("state_count", &machine::AcceptorStorage::state_count)
        .def_static("storage_size", &machine::AcceptorStorage::storage_size,
                    nb::arg("states"), nb::arg("transitions"));
    nb::class_<machine::TransductionResult>(module, "TransductionResult")
        .def_ro("output", &machine::TransductionResult::output)
        .def_ro("usage", &machine::TransductionResult::usage);
    nb::class_<machine::Transducer>(module, "Transducer")
        .def_prop_ro("identity", &machine::Transducer::identity)
        .def_prop_ro("context_id", &machine::Transducer::context_id)
        .def_prop_ro("domain_id", &machine::Transducer::domain_id)
        .def_prop_ro("output_domain_id", &machine::Transducer::output_domain_id)
        .def("residents", &machine::Transducer::residents)
        .def("run", &machine::Transducer::run, nb::arg("word"), nb::arg("limits") = foundation::Limits{},
             nb::call_guard<nb::gil_scoped_release>());
    nb::class_<machine::WordStepResult>(module, "WordStepResult")
        .def_ro("state", &machine::WordStepResult::state)
        .def_ro("output", &machine::WordStepResult::output)
        .def_ro("usage", &machine::WordStepResult::usage);
    nb::class_<machine::TransducerStorage, machine::Transducer>(module, "TransducerStorage")
        .def(nb::init<std::shared_ptr<machine::AcceptorStorage>, std::uint32_t,
                     std::vector<std::vector<std::uint32_t>>, std::vector<std::vector<std::uint32_t>>>(),
             nb::arg("control"), nb::arg("output_domain"), nb::arg("emissions"), nb::arg("final_outputs"))
        .def_prop_ro("initial", &machine::TransducerStorage::initial)
        .def("step", &machine::TransducerStorage::step, nb::arg("state"), nb::arg("event"), nb::arg("limits") = foundation::Limits{})
        .def("terminal", &machine::TransducerStorage::terminal, nb::arg("state"), nb::arg("limits") = foundation::Limits{})
        .def_prop_ro("state_count", &machine::TransducerStorage::state_count)
        .def_prop_ro("transition_count", &machine::TransducerStorage::transition_count)
        .def_static("storage_size", &machine::TransducerStorage::storage_size,
                    nb::arg("states"), nb::arg("transitions"), nb::arg("symbols"))
        .def_prop_ro("max_emission_size", &machine::TransducerStorage::max_emission_size)
        .def_prop_ro("max_terminal_size", &machine::TransducerStorage::max_terminal_size)
        .def_prop_ro("identity_function", &machine::TransducerStorage::identity_function);
    nb::class_<machine::TransducerComposition, machine::Transducer>(module, "TransducerComposition")
        .def(nb::init<std::shared_ptr<machine::Transducer>, std::shared_ptr<machine::Transducer>>(),
             nb::arg("left"), nb::arg("right"))
        .def_prop_ro("left", &machine::TransducerComposition::left)
        .def_prop_ro("right", &machine::TransducerComposition::right);
    nb::class_<machine::TransducerStorageResult>(module, "TransducerStorageResult")
        .def_ro("storage", &machine::TransducerStorageResult::storage)
        .def_ro("usage", &machine::TransducerStorageResult::usage);
    nb::class_<machine::TransducerEquivalenceResult>(module, "TransducerEquivalenceResult")
        .def_ro("counterexample", &machine::TransducerEquivalenceResult::counterexample)
        .def_ro("left_output", &machine::TransducerEquivalenceResult::left_output)
        .def_ro("right_output", &machine::TransducerEquivalenceResult::right_output)
        .def_ro("usage", &machine::TransducerEquivalenceResult::usage);
    module.def("materialize_transducer", &machine::materialize_transducer,
               nb::arg("source"), nb::arg("limits") = foundation::Limits{}, nb::call_guard<nb::gil_scoped_release>());
    module.def("equivalent_transducers", &machine::equivalent_transducers, nb::arg("left"), nb::arg("right"),
               nb::arg("limits") = foundation::Limits{}, nb::call_guard<nb::gil_scoped_release>());
    nb::class_<machine::ProductAcceptor, machine::FiniteAcceptor>(module, "ProductAcceptor")
        .def_prop_ro("left_identity", [](const machine::ProductAcceptor& product) { return product.left().identity(); })
        .def_prop_ro("right_identity", [](const machine::ProductAcceptor& product) { return product.right().identity(); })
        .def(nb::init<std::shared_ptr<machine::FiniteAcceptor>, std::shared_ptr<machine::FiniteAcceptor>>(),
             nb::arg("left"), nb::arg("right"));
    module.def("materialize", &machine::materialize, nb::arg("source"), nb::arg("limits") = foundation::Limits{},
               nb::call_guard<nb::gil_scoped_release>());
    module.def("determinize", &machine::determinize, nb::arg("source"), nb::arg("limits") = foundation::Limits{},
               nb::call_guard<nb::gil_scoped_release>());
    module.def("minimize", &machine::minimize, nb::arg("source"), nb::arg("limits") = foundation::Limits{},
               nb::call_guard<nb::gil_scoped_release>());
    nb::class_<machine::DfaMinimization>(module, "DfaMinimization")
        .def(nb::init<std::shared_ptr<machine::FiniteAcceptor>, foundation::Limits>(),
             nb::arg("source"), nb::arg("limits") = foundation::Limits{}, nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("state_count", &machine::DfaMinimization::state_count)
        .def_prop_ro("transition_count", &machine::DfaMinimization::transition_count)
        .def_prop_ro("alphabet_size", &machine::DfaMinimization::alphabet_size)
        .def_prop_ro("is_acyclic", &machine::DfaMinimization::is_acyclic)
        .def_prop_ro("usage", &machine::DfaMinimization::usage)
        .def("hopcroft", &machine::DfaMinimization::hopcroft, nb::arg("limits") = foundation::Limits{},
             nb::call_guard<nb::gil_scoped_release>())
        .def("unary", &machine::DfaMinimization::unary, nb::arg("limits") = foundation::Limits{},
             nb::call_guard<nb::gil_scoped_release>())
        .def("acyclic", &machine::DfaMinimization::acyclic, nb::arg("limits") = foundation::Limits{},
             nb::call_guard<nb::gil_scoped_release>());
    module.def("equivalent", &machine::equivalent, nb::arg("left"), nb::arg("right"),
               nb::arg("limits") = foundation::Limits{}, nb::call_guard<nb::gil_scoped_release>());
    nb::class_<encoded::AcceptorTable>(module, "AcceptorTable")
        .def_static("from_arrays", [](std::shared_ptr<foundation::Context> context, std::uint32_t domain,
            std::uint32_t initial, std::vector<std::uint64_t> offsets, std::vector<std::uint32_t> targets,
            std::vector<std::uint32_t> inputs, std::vector<std::uint8_t> finals) {
            if (!context) throw std::invalid_argument("Missing table context.");
            const auto size = context->type(foundation::TypeId{domain}).domain_size;
            if (!size) throw std::invalid_argument("Finite table requires a finite domain.");
            return std::make_shared<encoded::AcceptorTable>(context, foundation::TypeId{domain}, *size,
                initial, std::move(offsets), std::move(targets), std::move(inputs), std::move(finals));
        }, nb::arg("context"), nb::arg("domain"), nb::arg("initial"), nb::arg("offsets"),
           nb::arg("targets"), nb::arg("inputs"), nb::arg("finals"))
        .def_static("storage_size", &encoded::AcceptorTable::storage_size, nb::arg("states"), nb::arg("transitions"))
        .def_prop_ro("byte_count", &encoded::AcceptorTable::byte_count)
        .def_prop_ro("origin_identity", &encoded::AcceptorTable::origin_identity)
        .def_prop_ro("identity", &encoded::AcceptorTable::identity)
        .def_prop_ro("context_id", &encoded::AcceptorTable::context_id)
        .def_prop_ro("domain_id", &encoded::AcceptorTable::domain_id)
        .def_prop_ro("state_count", &encoded::AcceptorTable::state_count)
        .def_prop_ro("transition_count", &encoded::AcceptorTable::transition_count)
        .def_prop_ro("initial", &encoded::AcceptorTable::initial)
        .def_prop_ro("offsets", &encoded::AcceptorTable::offsets)
        .def_prop_ro("targets", &encoded::AcceptorTable::targets)
        .def_prop_ro("inputs", &encoded::AcceptorTable::inputs)
        .def_prop_ro("finals", &encoded::AcceptorTable::finals)
        .def("run", &encoded::AcceptorTable::run, nb::arg("word"), nb::arg("limits") = foundation::Limits{},
             nb::call_guard<nb::gil_scoped_release>());
    nb::class_<encoded::TableResult>(module, "TableResult")
        .def_ro("table", &encoded::TableResult::table)
        .def_ro("usage", &encoded::TableResult::usage);
    module.def("encode_acceptor", &encoded::lowering::from_machine,
               nb::arg("source"), nb::arg("limits") = foundation::Limits{}, nb::call_guard<nb::gil_scoped_release>());
    nb::class_<encoded::TransducerTableStep>(module, "TransducerTableStep")
        .def_ro("state", &encoded::TransducerTableStep::state)
        .def_ro("output", &encoded::TransducerTableStep::output)
        .def_ro("usage", &encoded::TransducerTableStep::usage);
    nb::class_<encoded::TransducerTable>(module, "TransducerTable")
        .def(nb::init<std::shared_ptr<foundation::Context>, std::uint32_t, std::uint32_t, std::uint32_t,
             std::vector<std::uint64_t>, std::vector<std::uint32_t>, std::vector<std::uint32_t>,
             std::vector<std::uint8_t>, std::vector<std::uint64_t>, std::vector<std::uint32_t>,
             std::vector<std::uint64_t>, std::vector<std::uint32_t>>(),
             nb::arg("context"), nb::arg("input_domain"), nb::arg("output_domain"), nb::arg("initial"),
             nb::arg("offsets"), nb::arg("targets"), nb::arg("inputs"), nb::arg("finals"),
             nb::arg("emission_offsets"), nb::arg("emissions"), nb::arg("final_offsets"), nb::arg("final_outputs"))
        .def_prop_ro("identity", &encoded::TransducerTable::identity)
        .def_prop_ro("context_id", &encoded::TransducerTable::context_id)
        .def_prop_ro("domain_id", &encoded::TransducerTable::domain_id)
        .def_prop_ro("output_domain_id", &encoded::TransducerTable::output_domain_id)
        .def_prop_ro("state_count", &encoded::TransducerTable::state_count)
        .def_prop_ro("transition_count", &encoded::TransducerTable::transition_count)
        .def_prop_ro("byte_count", &encoded::TransducerTable::byte_count)
        .def_static("storage_size", &encoded::TransducerTable::storage_size,
            nb::arg("states"), nb::arg("transitions"), nb::arg("symbols"))
        .def_prop_ro("initial", &encoded::TransducerTable::initial)
        .def_prop_ro("inputs", &encoded::TransducerTable::inputs)
        .def_prop_ro("targets", &encoded::TransducerTable::targets)
        .def_prop_ro("finals", &encoded::TransducerTable::finals)
        .def_prop_ro("offsets", &encoded::TransducerTable::offsets)
        .def_prop_ro("emission_offsets", &encoded::TransducerTable::emission_offsets)
        .def_prop_ro("final_offsets", &encoded::TransducerTable::final_offsets)
        .def_prop_ro("emissions", &encoded::TransducerTable::emissions)
        .def_prop_ro("final_outputs", &encoded::TransducerTable::final_outputs)
        .def("step", &encoded::TransducerTable::step, nb::arg("state"), nb::arg("symbol"),
             nb::arg("limits") = foundation::Limits{}, nb::call_guard<nb::gil_scoped_release>())
        .def("terminal", &encoded::TransducerTable::terminal, nb::arg("state"),
             nb::arg("limits") = foundation::Limits{}, nb::call_guard<nb::gil_scoped_release>())
        .def("run", &encoded::TransducerTable::run, nb::arg("word"), nb::arg("limits") = foundation::Limits{},
             nb::call_guard<nb::gil_scoped_release>());
    nb::class_<encoded::TransducerTableResult>(module, "TransducerTableResult")
        .def_ro("table", &encoded::TransducerTableResult::table)
        .def_ro("usage", &encoded::TransducerTableResult::usage);
    module.def("encode_transducer", &encoded::lowering::from_transducer,
               nb::arg("source"), nb::arg("limits") = foundation::Limits{}, nb::call_guard<nb::gil_scoped_release>());
    nb::class_<machine::AcceptorDraft>(module, "AcceptorDraft")
        .def(nb::init<std::shared_ptr<foundation::Context>, std::uint32_t>(), nb::arg("context"), nb::arg("domain"))
        .def("state", &machine::AcceptorDraft::state)
        .def("symbol", &machine::AcceptorDraft::symbol, nb::arg("index"))
        .def("set_initial", &machine::AcceptorDraft::set_initial, nb::arg("state"))
        .def("set_final", &machine::AcceptorDraft::set_final, nb::arg("state"))
        .def("transition", &machine::AcceptorDraft::transition, nb::arg("source"), nb::arg("input"), nb::arg("target"))
        .def("finish", &machine::AcceptorDraft::finish)
        .def("close", &machine::AcceptorDraft::close);
}
