#pragma once

#include <naughtynodes/machine/storage.hpp>
#include <naughtynodes/transition/transduction.hpp>

namespace naughtynodes::machine {

using Word = std::vector<std::uint32_t>;

using TransductionResult = transition::TransductionResult;

class Transducer {
public:
    virtual ~Transducer() = default;
    std::uint64_t identity() const noexcept { return identity_; }
    std::uint64_t context_id() const noexcept { return context_->identity(); }
    std::shared_ptr<foundation::Context> context() const noexcept { return context_; }
    std::uint32_t domain_id() const noexcept { return input_; }
    std::uint32_t output_domain_id() const noexcept { return output_; }
    TransductionResult run(const Word& word, foundation::Limits limits = {}) const;
    std::vector<Resident> residents() const;

protected:
    Transducer(std::shared_ptr<foundation::Context> context, std::uint32_t input, std::uint32_t output)
        : context_(std::move(context)), input_(input), output_(output), identity_(foundation::next_identity()) {}
    std::shared_ptr<foundation::Context> context_;
    std::uint32_t input_, output_;
    std::uint64_t identity_;
};

struct WordStepResult {
    std::uint32_t state;
    std::optional<Word> output;
    foundation::Usage usage;
};

class TransducerStorage final : public Transducer {
public:
    TransducerStorage(std::shared_ptr<AcceptorStorage> control, std::uint32_t output_domain,
        std::vector<Word> emissions, std::vector<Word> final_outputs);
    std::uint32_t initial() const noexcept { return control_->initial(); }
    WordStepResult step(std::uint32_t state, std::uint32_t event, foundation::Limits limits = {}) const;
    TransductionResult terminal(std::uint32_t state, foundation::Limits limits = {}) const;
    std::uint64_t state_count() const noexcept { return control_->state_count(); }
    std::uint64_t transition_count() const noexcept { return control_->records().size(); }
    std::uint64_t byte_count() const noexcept { return bytes_; }
    static std::uint64_t storage_size(std::uint64_t states, std::uint64_t transitions,
                                     std::uint64_t symbols) noexcept;
    std::uint64_t max_emission_size() const noexcept { return max_emission_; }
    std::uint64_t max_terminal_size() const noexcept { return max_terminal_; }
    bool identity_function() const noexcept { return identity_function_; }
    const AcceptorStorage& control() const noexcept { return *control_; }
    const std::vector<Word>& emissions() const noexcept { return emissions_; }
    const std::vector<Word>& final_outputs() const noexcept { return final_outputs_; }
    const std::map<std::uint32_t, std::size_t>& row(std::uint32_t state) const { return rows_.at(state); }
    std::optional<Word> execute(const Word& word, foundation::Budget& budget) const;

private:
    std::shared_ptr<AcceptorStorage> control_;
    std::vector<Word> emissions_, final_outputs_;
    std::vector<std::map<std::uint32_t, std::size_t>> rows_;
    std::uint64_t bytes_ = 0;
    std::uint64_t max_emission_ = 0, max_terminal_ = 0;
    bool identity_function_ = true;
};

// Immutable composition DAG. Whole-word execution memoizes by definition and input;
// reachable pair tables are only constructed when a finite layout is requested.
class TransducerComposition final : public Transducer {
public:
    TransducerComposition(std::shared_ptr<Transducer> left, std::shared_ptr<Transducer> right);
    ~TransducerComposition() override;
    const std::shared_ptr<Transducer>& left() const noexcept { return left_; }
    const std::shared_ptr<Transducer>& right() const noexcept { return right_; }
private:
    std::shared_ptr<Transducer> left_, right_;
};

struct TransducerStorageResult {
    std::shared_ptr<TransducerStorage> storage;
    foundation::Usage usage;
};
struct TransducerEquivalenceResult {
    std::optional<Word> counterexample;
    std::optional<Word> left_output, right_output;
    foundation::Usage usage;
};
TransducerStorageResult materialize_transducer(std::shared_ptr<Transducer> source, foundation::Limits limits = {});
TransducerEquivalenceResult equivalent_transducers(std::shared_ptr<Transducer> left, std::shared_ptr<Transducer> right,
                                                  foundation::Limits limits = {});

} // namespace naughtynodes::machine
