#include <naughtynodes/machine/transducer.hpp>
#include <algorithm>

namespace naughtynodes::machine {
namespace {
const AcceptorStorage& require(const std::shared_ptr<AcceptorStorage>& control) {
    if (!control) throw std::invalid_argument("A transducer requires a finite control graph.");
    return *control;
}
const Transducer& require(const std::shared_ptr<Transducer>& source) {
    if (!source) throw std::invalid_argument("Composition requires two transducers.");
    return *source;
}
} // namespace

TransducerStorage::TransducerStorage(std::shared_ptr<AcceptorStorage> control, std::uint32_t output_domain,
    std::vector<std::vector<std::uint32_t>> emissions, std::vector<std::vector<std::uint32_t>> final_outputs)
    : Transducer(require(control).context(), require(control).domain_id(), output_domain), control_(std::move(control)),
      emissions_(std::move(emissions)), final_outputs_(std::move(final_outputs)) {
    if (!control_) throw std::invalid_argument("A transducer requires a finite control graph.");
    const auto size = control_->context()->type(foundation::TypeId{output_}).domain_size;
    if (!size) throw std::invalid_argument("Transducer outputs require a finite symbol domain.");
    if (emissions_.size() != transition_count() || final_outputs_.size() != state_count()) {
        throw std::invalid_argument("Transducer emissions do not match the control graph.");
    }
    auto validate = [&](const auto& words) {
        for (const auto& word : words) for (auto symbol : word) {
            if (symbol >= *size) throw std::invalid_argument("Symbol is outside the output domain.");
        }
    };
    validate(emissions_);
    validate(final_outputs_);
    rows_.resize(state_count());
    for (std::size_t i = 0; i < control_->records().size(); ++i) {
        const auto& edge = control_->records()[i];
        if (!edge.input) throw std::invalid_argument("Subsequential transducers require real-time input guards.");
        if (!rows_[edge.source.value].emplace(edge.input->value, i).second) {
            throw std::invalid_argument("Transducer input guards must be disjoint at each location.");
        }
        const auto& output = emissions_[i];
        max_emission_ = std::max<std::uint64_t>(max_emission_, output.size());
        identity_function_ = identity_function_ && output.size() == 1 && output[0] == edge.input->value;
    }
    for (std::size_t i = 0; i < final_outputs_.size(); ++i) {
        max_terminal_ = std::max<std::uint64_t>(max_terminal_, final_outputs_[i].size());
        identity_function_ = identity_function_ && control_->finals()[i] && final_outputs_[i].empty() &&
            rows_[i].size() == control_->domain_size();
        if (!control_->finals()[i] && !final_outputs_[i].empty()) {
            throw std::invalid_argument("Only accepting locations may emit a final output.");
        }
    }
    std::uint64_t symbols = 0;
    for (const auto& word : emissions_) symbols += word.size();
    for (const auto& word : final_outputs_) symbols += word.size();
    bytes_ = storage_size(state_count(), transition_count(), symbols);
}

std::uint64_t TransducerStorage::storage_size(std::uint64_t states, std::uint64_t transitions,
                                             std::uint64_t symbols) noexcept {
    return sizeof(TransducerStorage) + sizeof(Word) * (states + transitions) +
        sizeof(std::map<std::uint32_t, std::size_t>) * states +
        (sizeof(std::uint32_t) + sizeof(std::size_t) + 3 * sizeof(void*)) * transitions +
        sizeof(std::uint32_t) * symbols;
}

WordStepResult TransducerStorage::step(std::uint32_t state, std::uint32_t event, foundation::Limits limits) const {
    foundation::Budget budget(limits);
    budget.step();
    if (state >= state_count() || event >= control_->domain_size())
        throw foundation::ExecutionError("Invalid transducer config or input.", budget.usage());
    const auto found = rows_[state].find(event);
    if (found == rows_[state].end()) return {state, std::nullopt, budget.usage()};
    const auto& output = emissions_[found->second];
    budget.step(output.size()); budget.allocate(output.size() * sizeof(std::uint32_t));
    budget.state(); budget.transition();
    return {control_->records()[found->second].target.value, output, budget.usage()};
}
TransductionResult TransducerStorage::terminal(std::uint32_t state, foundation::Limits limits) const {
    foundation::Budget budget(limits);
    budget.step();
    if (state >= state_count()) throw foundation::ExecutionError("Invalid transducer config.", budget.usage());
    if (!control_->finals()[state]) return {std::nullopt, budget.usage()};
    const auto& output = final_outputs_[state];
    budget.step(output.size()); budget.allocate(output.size() * sizeof(std::uint32_t));
    return {output, budget.usage()};
}

std::optional<Word> TransducerStorage::execute(const Word& word, foundation::Budget& budget) const {
    budget.step();
    for (std::size_t position = 0; position < word.size(); ++position) {
        budget.location().position = position;
        const auto symbol = word[position];
        budget.step();
        if (symbol >= control_->domain_size()) throw foundation::ExecutionError("Symbol is outside the input domain.", budget.usage(), budget.location(), "input-domain");
    }
    budget.location().position.reset();
    std::vector<std::uint32_t> output;
    auto emit = [&](const std::vector<std::uint32_t>& suffix) {
        budget.step(suffix.size()); // Preflight output growth before copying any symbols.
        budget.allocate(suffix.size() * sizeof(std::uint32_t));
        output.insert(output.end(), suffix.begin(), suffix.end());
    };
    auto state = control_->initial();
    for (auto symbol : word) {
        budget.step();
        const auto found = rows_[state].find(symbol);
        if (found == rows_[state].end()) return {};
        emit(emissions_[found->second]);
        state = control_->records()[found->second].target.value;
    }
    budget.step();
    if (!control_->finals()[state]) return {};
    emit(final_outputs_[state]);
    return output;
}

TransducerComposition::TransducerComposition(std::shared_ptr<Transducer> left, std::shared_ptr<Transducer> right)
    : Transducer(require(left).context(), require(left).domain_id(), require(right).output_domain_id()),
      left_(std::move(left)), right_(std::move(right)) {
    if (left_->context_id() != right_->context_id() || left_->output_domain_id() != right_->domain_id()) {
        throw std::invalid_argument("Composition requires matching contexts and intermediate symbol domains.");
    }
}

TransducerComposition::~TransducerComposition() {
    std::vector<std::shared_ptr<Transducer>> pending;
    if (left_) pending.push_back(std::move(left_));
    if (right_) pending.push_back(std::move(right_));
    while (!pending.empty()) {
        auto current = std::move(pending.back()); pending.pop_back();
        if (current.use_count() != 1) continue;
        if (auto* composed = dynamic_cast<TransducerComposition*>(current.get())) {
            if (composed->left_) pending.push_back(std::move(composed->left_));
            if (composed->right_) pending.push_back(std::move(composed->right_));
        }
    }
}

TransductionResult Transducer::run(const Word& word, foundation::Limits limits) const {
    foundation::Budget budget(limits);
    if (const auto* storage = dynamic_cast<const TransducerStorage*>(this)) {
        auto output = storage->execute(word, budget);
        return {std::move(output), budget.usage()};
    }
    struct Cell { bool ready = false; std::shared_ptr<const Word> output; };
    using Cache = std::map<std::pair<std::uint64_t, Word>, Cell>;
    Cache cache;
    auto intern = [&](const Transducer& source, const Word& input) {
        budget.step(input.size() + 1); // Charge key copying, including cache hits.
        budget.allocate(input.size() * sizeof(std::uint32_t));
        auto key = std::pair{source.identity(), input};
        const auto found = cache.find(key);
        if (found != cache.end()) return found;
        budget.allocate(sizeof(Cache::value_type) + 3 * sizeof(void*));
        return cache.try_emplace(std::move(key), Cell{}).first;
    };
    struct Work { const Transducer* source; Cache::iterator result, dependency; int phase = 0; };
    const auto root = intern(*this, word);
    budget.allocate(sizeof(Work));
    std::vector<Work> pending{{this, root, cache.end(), 0}};
    while (!pending.empty()) {
        budget.step();
        auto& work = pending.back();
        auto& result = work.result->second;
        if (result.ready) { pending.pop_back(); continue; }
        if (const auto* storage = dynamic_cast<const TransducerStorage*>(work.source)) {
            auto output = storage->execute(work.result->first.second, budget);
            if (output) {
                budget.allocate(sizeof(Word) + 2 * sizeof(void*));
                result.output = std::make_shared<const Word>(std::move(*output));
            }
            result.ready = true;
            pending.pop_back(); continue;
        }
        const auto* composed = dynamic_cast<const TransducerComposition*>(work.source);
        if (!composed) throw foundation::ExecutionError("Unknown transducer representation.", budget.usage());
        if (work.phase == 0) {
            work.dependency = intern(*composed->left(), work.result->first.second);
            work.phase = 1;
            budget.allocate(sizeof(Work));
            pending.push_back({composed->left().get(), work.dependency, cache.end(), 0});
        } else if (work.phase == 1) {
            const auto& middle = work.dependency->second.output;
            if (!middle) { result.ready = true; pending.pop_back(); continue; }
            work.dependency = intern(*composed->right(), *middle);
            work.phase = 2;
            budget.allocate(sizeof(Work));
            pending.push_back({composed->right().get(), work.dependency, cache.end(), 0});
        } else {
            result.output = work.dependency->second.output;
            result.ready = true;
            pending.pop_back();
        }
    }
    if (!root->second.output) return {{}, budget.usage()};
    budget.step(root->second.output->size());
    budget.allocate(root->second.output->size() * sizeof(std::uint32_t));
    return {*root->second.output, budget.usage()};
}

std::vector<Resident> Transducer::residents() const {
    std::vector<const Transducer*> pending{this};
    std::set<std::uint64_t> seen;
    std::vector<Resident> result;
    while (!pending.empty()) {
        const auto* source = pending.back(); pending.pop_back();
        if (!seen.insert(source->identity()).second) continue;
        if (const auto* composed = dynamic_cast<const TransducerComposition*>(source)) {
            result.push_back({composed->identity(), 0, 0, sizeof(TransducerComposition)});
            pending.push_back(composed->left().get()); pending.push_back(composed->right().get());
        } else if (const auto* storage = dynamic_cast<const TransducerStorage*>(source)) {
            const auto& control = storage->control();
            result.push_back({control.identity(), control.state_count(), storage->transition_count(), control.byte_count()});
            result.push_back({storage->identity(), 0, 0, storage->byte_count()});
        }
    }
    return result;
}

} // namespace naughtynodes::machine
