#pragma once
// The 1214 EXL3 metadata for the full-size binding and the tiny forward.
// Widths are synthetic and exercise every routed width and down override.
#include <string>

namespace dsv41_test {

inline std::string avifenesh_config(std::string json, bool tiny = false) {
  const auto start = json.find("\"quantization_config\"");
  const auto end = json.find("\"text_config\"", start);
  const std::string quant = R"json("quantization_config": {
  "quant_method":"deepseek_v41_exl3", "activation_scheme":"dynamic", "scale_fmt":"ue8m0",
  "weight_block_size":[32,32], "expert_dtype":"fp4", "exl3_moe":{
    "plan_file":"exl3_moe_plan.json", "tp_layout":"channels", "head":"exl3", "head_k":6,
    "dense":{"k":{"attn.wq_a":5,"attn.wq_b":5,"attn.wo_a":6,"attn.wo_b":5,
                  "ffn.shared_experts.w1":5,"ffn.shared_experts.w2":5},
             "drafter":{"attn.wq_a":5,"attn.wq_b":5,"attn.wo_b":5,"main_proj":6,
                        "ffn.shared_experts.w1":5,"ffn.shared_experts.w2":5},
             "layers":[0,)json" + std::to_string(tiny ? 7 : 39) + "]}}},\n ";
  json.replace(start, end - start, quant);
  // Six rotations make the uneven TP4 split cross the two stored blocks.
  if (tiny) json.replace(json.find("640"), 3, "768");
  return json;
}

inline std::string avifenesh_plan(bool tiny = false) {
  const int layers = tiny ? 8 : 40, experts = tiny ? 8 : 384, draft = tiny ? 4 : 128;
  std::string json = R"json({"format":"exl3_moe_plan","version":1,"codebook":"mul1",)json";
  json += R"("base_model":"deepseek-ai/DeepSeek-V4.1-Flash-1214",)";
  json += tiny ? R"("hidden_size":256,"moe_intermediate_size":768,)"
               : R"("hidden_size":5120,"moe_intermediate_size":2304,)";
  json += "\"num_layers\":" + std::to_string(layers) + ",\"num_experts\":" + std::to_string(experts) + ",\"layers\":{";
  std::string gate_up, down;
  for (int i = 0; i < experts; i += 8) {
    gate_up += "22334455";
    down += "23344555";
  }
  for (int i = 0; i < layers; ++i) {
    if (i) json += ",";
    json += "\"" + std::to_string(i) + "\":{\"k\":\"" + gate_up + "\",\"k_down\":\"" + down + "\"}";
  }
  json += "},\"drafter\":{\"num_experts\":" + std::to_string(draft) + ",\"layers\":{";
  for (int i = 0; i < (tiny ? 2 : 3); ++i) {
    if (i) json += ",";
    json += "\"" + std::to_string(layers + i) + "\":{\"k\":\"" + std::string(draft, '3') + "\"}";
  }
  return json + "}}}";
}

}  // namespace dsv41_test
