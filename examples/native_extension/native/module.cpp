#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>
#include <atomic>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;
namespace {
constexpr auto missing = std::numeric_limits<std::uint32_t>::max();
std::atomic<std::uint64_t> next_id{1};
struct Failure : std::runtime_error {
    std::uint64_t operations;
    bool limited;
    Failure(const char* message, std::uint64_t used, bool limit)
        : std::runtime_error(message), operations(used), limited(limit) {}
};
struct Result { bool accepted; std::uint64_t operations; };
class DenseTable {
public:
    DenseTable(std::uint64_t context, std::uint32_t domain, std::uint32_t width, std::uint32_t initial,
               std::vector<std::uint32_t> targets, std::vector<std::uint8_t> finals)
        : context_(context), identity_(next_id++), domain_(domain), width_(width), initial_(initial),
          targets_(std::move(targets)), finals_(std::move(finals)) {
        if (!context_ || finals_.empty() || finals_.size() > missing || initial_ >= finals_.size() ||
            targets_.size() != std::uint64_t{width_} * finals_.size())
            throw std::invalid_argument("Invalid dense DFA dimensions.");
        for (auto target : targets_) if (target != missing && target >= finals_.size())
            throw std::invalid_argument("Invalid dense DFA target.");
        for (auto final : finals_) if (final > 1) throw std::invalid_argument("Invalid dense DFA final flag.");
        for (auto target : targets_) transitions_ += target != missing;
    }
    std::uint64_t identity() const { return identity_; }
    std::uint64_t context_id() const { return context_; }
    std::uint32_t domain_id() const { return domain_; }
    std::uint32_t width() const { return width_; }
    std::uint32_t initial() const { return initial_; }
    const std::vector<std::uint32_t>& targets() const { return targets_; }
    const std::vector<std::uint8_t>& finals() const { return finals_; }
    std::uint64_t state_count() const { return finals_.size(); }
    std::uint64_t transition_count() const { return transitions_; }
    static std::uint64_t storage_size(std::uint32_t states, std::uint32_t width) {
        const auto cells = std::uint64_t{states} * width;
        if (cells > (std::numeric_limits<std::uint64_t>::max() - sizeof(DenseTable) - states) / 4)
            throw std::invalid_argument("Dense allocation size overflow.");
        return sizeof(DenseTable) + cells * 4 + states;
    }
    std::uint64_t byte_count() const { return storage_size(finals_.size(), width_); }
    Result run(const std::vector<std::uint32_t>& word, std::optional<std::uint64_t> limit) const {
        std::uint64_t used = 0;
        auto step = [&] {
            if (used == limit.value_or(std::numeric_limits<std::uint64_t>::max()))
                throw Failure("Dense execution exceeded its operation budget.", used, true);
            ++used;
        };
        for (auto symbol : word) {
            step();
            if (symbol >= width_) throw Failure("Dense input is outside its domain.", used, false);
        }
        auto state = initial_;
        for (auto symbol : word) {
            step();
            state = targets_[std::uint64_t{state} * width_ + symbol];
            if (state == missing) return {false, used};
        }
        step();
        return {finals_[state] != 0, used};
    }
private:
    std::uint64_t context_, identity_, transitions_ = 0;
    std::uint32_t domain_, width_, initial_;
    std::vector<std::uint32_t> targets_;
    std::vector<std::uint8_t> finals_;
};
}
NB_MODULE(_dense, module) {
    nb::exception<Failure> failure(module, "Failure", PyExc_RuntimeError);
    nb::register_exception_translator([](const std::exception_ptr& ptr, void* payload) {
        try { std::rethrow_exception(ptr); }
        catch (const Failure& exception) {
            auto type = nb::borrow<nb::object>(static_cast<PyObject*>(payload));
            auto error = type(exception.what());
            error.attr("operations") = exception.operations;
            error.attr("limited") = exception.limited;
            PyErr_SetObject(type.ptr(), error.ptr());
        }
    }, failure.ptr());
    module.def("failure_operations", [](nb::object error) { return nb::cast<std::uint64_t>(error.attr("operations")); });
    module.def("failure_limited", [](nb::object error) { return nb::cast<bool>(error.attr("limited")); });
    nb::class_<Result>(module, "Result")
        .def_ro("accepted", &Result::accepted).def_ro("operations", &Result::operations);
    nb::class_<DenseTable>(module, "DenseTable")
        .def(nb::init<std::uint64_t, std::uint32_t, std::uint32_t, std::uint32_t,
                     std::vector<std::uint32_t>, std::vector<std::uint8_t>>(),
             nb::arg("context"), nb::arg("domain"), nb::arg("width"), nb::arg("initial"),
             nb::arg("targets"), nb::arg("finals"))
        .def_prop_ro("identity", &DenseTable::identity)
        .def_prop_ro("context_id", &DenseTable::context_id)
        .def_prop_ro("domain_id", &DenseTable::domain_id)
        .def_prop_ro("width", &DenseTable::width)
        .def_prop_ro("initial", &DenseTable::initial)
        .def_prop_ro("targets", &DenseTable::targets)
        .def_prop_ro("finals", &DenseTable::finals)
        .def_prop_ro("state_count", &DenseTable::state_count)
        .def_prop_ro("transition_count", &DenseTable::transition_count)
        .def_prop_ro("byte_count", &DenseTable::byte_count)
        .def_static("storage_size", &DenseTable::storage_size, nb::arg("states"), nb::arg("width"))
        .def("run", &DenseTable::run, nb::arg("word"), nb::arg("limit") = nb::none(),
             nb::call_guard<nb::gil_scoped_release>());
}
