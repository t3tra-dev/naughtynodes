#pragma once

#include <naughtynodes/encoded/table.hpp>
#include <naughtynodes/machine/storage.hpp>
#include <naughtynodes/machine/transducer.hpp>
#include <naughtynodes/encoded/transducer.hpp>

namespace naughtynodes::encoded::lowering {

TransducerTableResult from_transducer(const machine::TransducerStorage& source, foundation::Limits limits = {});

TableResult from_machine(const machine::AcceptorStorage& source, foundation::Limits limits = {});

} // namespace naughtynodes::encoded::lowering
