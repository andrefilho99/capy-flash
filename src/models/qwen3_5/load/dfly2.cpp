#include "models/qwen3_5/load/bindings.h"

namespace ninfer::models::qwen3_5::loading {

DFly2Weights bind_dfly2(Bindings& b, const DFly2Config& config, const TextConfig& target,
                        const TextWeights& weights) {
    const auto h     = target.hidden_size;
    const auto q     = config.attention.query_width();
    const auto k     = config.attention.key_width();
    const auto d     = config.attention.head_dim;
    const auto hq    = config.attention.num_attention_heads;
    const auto inter = config.intermediate_size;
    const auto slots = config.attentive_correction_max_slots;
    const auto hcff  = config.hidden_correction_intermediate_size;

    DFly2Weights out;
    out.token_embedding = weights.token_embedding;
    out.output_head     = weights.output_head;
    out.mask_embedding  = b.direct("dfly2/mask_embedding", {h});
    out.final_norm      = b.direct("dfly2/final_norm", {h});
    out.mtp_enorm       = b.direct("dfly2/mtp_fusion/enorm", {h});
    out.mtp_hnorm       = b.direct("dfly2/mtp_fusion/hnorm", {h});
    out.mtp_gate        = b.direct("dfly2/mtp_fusion/gate", {h});
    out.mtp_eh_proj     = b.parameter("dfly2/mtp_fusion/eh_proj", {h, 2ULL * h},
                                      {"dfly2/mtp_fusion_input"}, QType::BF16);

    out.layers.reserve(config.num_hidden_layers);
    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        const auto p = "dfly2/layers/" + std::to_string(i) + "/";
        DFly2LayerWeights layer;
        layer.input_norm          = b.direct(p + "input_norm", {h});
        layer.post_attention_norm = b.direct(p + "post_attention_norm", {h});
        layer.query               = b.parameter(p + "attention/query", {q, h},
                                                {p + "query_projection_input"}, QType::BF16);
        layer.gate                = b.parameter(p + "attention/gate", {q, h},
                                                {p + "query_projection_input"}, QType::BF16);
        layer.key                 = b.parameter(p + "attention/key", {k, h},
                                                {p + "query_projection_input"}, QType::BF16);
        layer.value               = b.parameter(p + "attention/value", {k, h},
                                                {p + "query_projection_input"}, QType::BF16);
        layer.query_norm          = b.direct(p + "attention/query_norm", {d});
        layer.key_norm            = b.direct(p + "attention/key_norm", {d});
        layer.output              = b.parameter(p + "attention/output", {h, q},
                                                {p + "attention_output"}, QType::BF16);
        layer.mlp.gate = b.parameter(p + "mlp/gate", {inter, h}, {p + "mlp_input"}, QType::BF16);
        layer.mlp.up   = b.parameter(p + "mlp/up", {inter, h}, {p + "mlp_input"}, QType::BF16);
        layer.mlp.down = b.parameter(p + "mlp/down", {h, inter}, {p + "mlp_product"}, QType::BF16);
        out.layers.push_back(std::move(layer));
    }

    const std::string hc  = "dfly2/hidden_correction/";
    const std::string hca = hc + "attention/";
    out.hc_hidden_norm = b.direct(hc + "hidden_norm", {h});
    out.hc_embed_norm  = b.direct(hc + "embed_norm", {h});
    out.hc_gate_proj   = b.parameter(hc + "gate_proj", {hcff, 2ULL * h}, {hc + "input"}, QType::BF16);
    out.hc_up_proj     = b.parameter(hc + "up_proj", {hcff, 2ULL * h}, {hc + "input"}, QType::BF16);
    out.hc_down_proj   = b.parameter(hc + "down_proj", {h, hcff}, {hc + "product"}, QType::BF16);

    out.hca_q_in       = b.parameter(hca + "q_in", {q, 2ULL * h}, {hc + "input"}, QType::BF16);
    out.hca_q_norm     = b.direct(hca + "q_norm", {d});
    out.hca_o_proj     = b.parameter(hca + "o_proj", {h, q}, {hca + "output"}, QType::BF16);
    out.hca_k_blk_proj = b.parameter(hca + "k_blk_proj", {k, 2ULL * h}, {hc + "input"}, QType::BF16);
    out.hca_v_blk_proj = b.parameter(hca + "v_blk_proj", {k, 2ULL * h}, {hc + "input"}, QType::BF16);
    out.hca_k_blk_norm = b.direct(hca + "k_blk_norm", {d});
    out.hca_block_gate = b.parameter(hca + "block_gate", {hq, 2ULL * h}, {hc + "input"}, QType::BF16);
    out.hca_block_gate_bias = b.direct(hca + "block_gate_bias", {hq, slots});
    out.hca_block_rel_bias  = b.direct(hca + "block_rel_bias", {hq, slots});
    out.hca_block_sink      = b.direct(hca + "block_sink", {hq});
    return out;
}

} // namespace ninfer::models::qwen3_5::loading
