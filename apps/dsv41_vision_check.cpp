// Exercise the same loader and BF16 tower as the server, without loading
// the language layers. Compare with tools/dsv41_vision_reference.py.
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "common/cuda_check.hpp"
#include "models/dsv41/loader.hpp"
#include "models/dsv41/vision.hpp"

int main(int argc, char** argv) {
  const bool colors = argc > 1 && std::string_view(argv[argc - 1]) == "--solid-colors";
  if (colors) --argc;
  if (argc != 5 && argc != 6) {
    std::cerr << "usage: dsv41_vision_check CHECKPOINT WIDTH HEIGHT OUTPUT.bf16 [ENGRAM_SOURCE] [--solid-colors]\n";
    return 2;
  }
  try {
    const auto cfg = dgpp::Dsv41TextConfig::from_json_file((std::filesystem::path(argv[1]) / "config.json").string());
    if (!cfg.vision.enabled) throw std::invalid_argument("expected a Flash-1214 checkpoint");
    dgpp::ImageInput image;
    image.grid = dgpp::kDsv41ImageGrid;
    image.width = std::stoi(argv[2]);
    image.height = std::stoi(argv[3]);
    if (image.width < 1 || image.height < 1 || image.width % dgpp::kDsv41Patch ||
        image.height % dgpp::kDsv41Patch || dgpp::dsv41_image_tokens(image.width, image.height) > dgpp::kMaxImageTokens)
      throw std::invalid_argument("expected a processed 14-pixel patch grid of at most 1024 image tokens");
    image.tokens = dgpp::dsv41_image_tokens(image.width, image.height);
    image.rgb.resize(size_t(image.width) * image.height * 3);

    if (argc == 6) dgpp::Dsv41LayerStream::set_engram_source_dir(argv[5]);
    dgpp::Dsv41LayerStream loader(cfg, argv[1], 0, 4, dgpp::Dsv41Residency::Streaming,
                                   dgpp::Dsv41HeadSharding::VocabSharded);
    dgpp::Dsv41VisionEncoder encoder(cfg, loader.load_globals().vision, nullptr);
    std::vector<uint16_t> rows(size_t(image.tokens) * cfg.hidden_size);
    std::ofstream out(argv[4], std::ios::binary);
    for (size_t c = 0; c < (colors ? 3u : 1u); ++c) {
      for (size_t i = 0; i < image.rgb.size(); ++i)
        image.rgb[i] = colors ? (i % 3 == c ? 255 : 0) : (i * 73 + 11) % 251;
      const auto* result = encoder.encode(image);
      DGPP_CUDA_OK(cudaMemcpy(rows.data(), result, rows.size() * 2, cudaMemcpyDeviceToHost));
      out.write(reinterpret_cast<const char*>(rows.data()), rows.size() * 2);
    }
    out.close();
    if (!out) throw std::runtime_error("failed to write image embeddings");
    std::cout << image.tokens << " rows, " << cfg.hidden_size << " channels\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
