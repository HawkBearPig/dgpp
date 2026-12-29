#include "models/ling/vision.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include "kernels/qwen_vision.hpp"

namespace dgpp::ling {
namespace {
std::string read_config(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("Ling vision: missing " + path.filename().string());
  return std::string(std::istreambuf_iterator<char>(in), {});
}
}  // namespace

QwenVisionConfig Vision::config(const std::string& checkpoint, int hidden) {
  const std::filesystem::path dir(checkpoint);
  const auto raw_config = read_config(dir / "config.json");
  const auto config = minijson::parse_document(raw_config);
  const auto& root = config.root;
  const auto& vision = root.at("vision_config");
  if (root.at("model_type").as_string() != "bailing_moe_v3_vl" ||
      vision.at("model_type").as_string() != "qwen3_moe_vit" ||
      !vision.at("disable_merger_proj").as_bool())
    throw std::invalid_argument("Ling vision requires the Qwen3-VL tower with disable_merger_proj");
  auto c = QwenVisionConfig::parse(root, 4608);
  if (hidden != 4096 || c.hidden != 1152 || c.depth != 27 || c.heads != 16 ||
      c.intermediate != 4304)
    throw std::invalid_argument("Ling vision: unsupported vision_config or text hidden size");
  if (c.tokens.start != tokens().start || c.tokens.pad != tokens().pad ||
      c.tokens.end != tokens().end)
    throw std::invalid_argument("Ling vision: unexpected image token IDs");
  if (root.at("video_start_token_id").as_int() != 157160 ||
      root.at("video_end_token_id").as_int() != 157161 ||
      root.at("video_token_id").as_int() != video_pad)
    throw std::invalid_argument("Ling vision: unexpected video token IDs");
  const auto& sections = root.at("text_config").at("mrope_section").items();
  if (sections.size() != 3 || sections[0].as_int() != 8 || sections[1].as_int() != 12 ||
      sections[2].as_int() != 12)
    throw std::invalid_argument("Ling vision: mrope_section must be [8,12,12]");

  const auto raw_processor = read_config(dir / "preprocessor_config.json");
  const auto processor = minijson::parse_document(raw_processor);
  const auto& p = processor.root;
  if (!p.at("use_interleaved_frame_timestamp").as_bool() ||
      p.at("patch_size").as_int() != c.kPatch || p.at("merge_size").as_int() != c.kMerge ||
      p.at("temporal_patch_size").as_int() != c.kTemporal || p.at("min_pixels").as_int() != 4096 ||
      p.at("max_pixels").as_int() < static_cast<int64_t>(pixels_for(c.kGrid)))
    throw std::invalid_argument("Ling vision: incompatible processor grid or pixel budget");
  const auto& mean = p.at("image_mean").items();
  const auto& stddev = p.at("image_std").items();
  constexpr float means[] = {0.48145466f, 0.4578275f, 0.40821073f};
  constexpr float stddevs[] = {0.26862954f, 0.26130258f, 0.27577711f};
  for (int i = 0; i < 3; ++i)
    if (mean.size() != 3 || stddev.size() != 3 ||
        static_cast<float>(mean[i].as_double()) != means[i] ||
        static_cast<float>(stddev[i].as_double()) != stddevs[i])
      throw std::invalid_argument("Ling vision: incompatible image_mean or image_std");
  c.output = hidden;
  c.bailing = true;
  return c;
}

void Vision::plan(MemoryPlan& plan, const std::string& checkpoint, int hidden) {
  const auto c = config(checkpoint, hidden);
  const auto upload = c.weight_upload();
  plan.add("Ling vision tower and projector (BF16, replicated)", upload.device_bytes,
           upload.staging_bytes);
  plan.add("Ling vision workspace and staged image rows", c.workspace_bytes());
}

Vision::Vision(const std::string& checkpoint, int hidden, cudaStream_t stream)
    : hidden_(hidden), stream_(stream), encoder_(config(checkpoint, hidden), checkpoint, stream) {}

void Vision::apply(uint16_t* residual, const std::vector<ImageInput>& images, int64_t start,
                   int rows, cudaStream_t stream) {
  if (stream != stream_) throw std::logic_error("Ling vision: prefill stream changed");
  for (int offset = 0; offset < rows; offset += QwenVisionConfig::kWindowTokens) {
    const int64_t first = start + offset;
    const int64_t end = std::min(start + rows, first + QwenVisionConfig::kWindowTokens);
    const auto* staged = encoder_.stage(images, first, end);
    for (const auto& image : images) {
      const int64_t begin = std::max(first, image.offset);
      const int64_t stop = std::min(end, image.offset + image.tokens);
      if (begin >= stop) continue;
      qwen_image_copy(staged + (begin - first) * hidden_, residual + (begin - start) * hidden_,
                      static_cast<int>(stop - begin), hidden_, stream);
    }
  }
}

}  // namespace dgpp::ling
