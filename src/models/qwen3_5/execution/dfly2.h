#pragma once

#include "models/qwen3_5/program/context.h"

#include <cstdint>
#include <functional>

namespace ninfer {
class DecodeGraphDefinition;
class DecodeGraphExecutable;
}

namespace ninfer::models::qwen3_5::execution {

struct DFly2BatchContext {
    ExecutionCore execution;
    qwen3_5::PagedKVCache& text_cache;
    qwen3_5::DFlashDecodeState& frame;
    qwen3_5::DFlashDecodeIngress& host_ingress;
    qwen3_5::DFlashDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    ExecutionCore* peer_execution           = nullptr;
    qwen3_5::DFlashDecodeState* peer_frame   = nullptr;
    Tensor* peer_continuation_hidden_store   = nullptr;
    qwen3_5::PagedKVCache* peer_text_cache   = nullptr;
    std::function<void()> start_ple;
};

void dfly2_capture_decode_batch(DFly2BatchContext& state, std::int32_t batch_size, std::uint32_t k,
                                ops::CausalAttentionExecutionEnvelope target_envelope,
                                ninfer::DecodeGraphDefinition& definition);

void dfly2_decode_batch(DFly2BatchContext& state, std::int32_t batch_size, std::uint32_t k,
                        ops::CausalAttentionExecutionEnvelope target_envelope,
                        ninfer::DecodeGraphExecutable* executable = nullptr);

} // namespace ninfer::models::qwen3_5::execution
