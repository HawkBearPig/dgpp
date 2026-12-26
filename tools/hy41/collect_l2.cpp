// Collect GPU-wide CUPTI sector counts on the local GB10 during a separate
// inference process. No workload or CUDA context is created by this tool.
// See docs/hy41_projection.md for the build command and controls.
#include <cuda.h>
#include <cupti_pmsampling.h>
#include <cupti_profiler_host.h>
#include <cupti_profiler_target.h>
#include <cupti_target.h>

#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using Bytes = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;
std::array metrics = {"lts__t_sectors_op_read_realtime.sum",
                      "lts__t_sectors_op_read_lookup_miss_realtime.sum",
                      "lts__t_sectors_op_write_realtime.sum"};

void check(CUptiResult status) {
  if (status == CUPTI_SUCCESS) return;
  const char* msg = nullptr;
  cuptiGetResultString(status, &msg);
  throw std::runtime_error(msg ? msg : "CUPTI failure");
}

// CUPTI's version field ends at the final member, before any tail padding.
#define PARAMS(type, name) type name{}; name.structSize = type##_STRUCT_SIZE

struct Sampler {
  CUpti_Profiler_Host_Object* evaluator = nullptr;
  CUpti_PmSampling_Object* sampler = nullptr;
  bool initialized = false;
  bool running = false;
  Bytes availability, config, data;

  ~Sampler() {
    if (running) {
      PARAMS(CUpti_PmSampling_Stop_Params, end);
      end.pPmSamplingObject = sampler;
      cuptiPmSamplingStop(&end);
    }
    if (sampler) {
      PARAMS(CUpti_PmSampling_Disable_Params, disable);
      disable.pPmSamplingObject = sampler;
      cuptiPmSamplingDisable(&disable);
    }
    if (evaluator) {
      PARAMS(CUpti_Profiler_Host_Deinitialize_Params, close);
      close.pHostObject = evaluator;
      cuptiProfilerHostDeinitialize(&close);
    }
    if (initialized) {
      PARAMS(CUpti_Profiler_DeInitialize_Params, finish);
      cuptiProfilerDeInitialize(&finish);
    }
  }

  void prepare(int period_us) {
    if (cuInit(0) != CUDA_SUCCESS) throw std::runtime_error("CUDA driver initialization failed");
    PARAMS(CUpti_Profiler_Initialize_Params, profiler);
    check(cuptiProfilerInitialize(&profiler));
    initialized = true;
    PARAMS(CUpti_Device_GetChipName_Params, chip);
    check(cuptiDeviceGetChipName(&chip));
    PARAMS(CUpti_PmSampling_GetCounterAvailability_Params, avail);
    check(cuptiPmSamplingGetCounterAvailability(&avail));
    availability.resize(avail.counterAvailabilityImageSize);
    avail.pCounterAvailabilityImage = availability.data();
    check(cuptiPmSamplingGetCounterAvailability(&avail));

    PARAMS(CUpti_Profiler_Host_Initialize_Params, init);
    init.profilerType = CUPTI_PROFILER_TYPE_PM_SAMPLING;
    init.pChipName = chip.pChipName;
    init.pCounterAvailabilityImage = availability.data();
    check(cuptiProfilerHostInitialize(&init));
    evaluator = init.pHostObject;
    PARAMS(CUpti_Profiler_Host_ConfigAddMetrics_Params, add);
    add.pHostObject = evaluator;
    add.numMetrics = metrics.size();
    add.ppMetricNames = metrics.data();
    check(cuptiProfilerHostConfigAddMetrics(&add));
    PARAMS(CUpti_Profiler_Host_GetConfigImageSize_Params, size);
    size.pHostObject = evaluator;
    check(cuptiProfilerHostGetConfigImageSize(&size));
    config.resize(size.configImageSize);
    PARAMS(CUpti_Profiler_Host_GetConfigImage_Params, image);
    image.pHostObject = evaluator;
    image.configImageSize = config.size();
    image.pConfigImage = config.data();
    check(cuptiProfilerHostGetConfigImage(&image));
    PARAMS(CUpti_Profiler_Host_GetNumOfPasses_Params, passes);
    passes.configImageSize = config.size();
    passes.pConfigImage = config.data();
    check(cuptiProfilerHostGetNumOfPasses(&passes));
    if (passes.numOfPasses != 1) throw std::runtime_error("counters require multiple passes");

    PARAMS(CUpti_PmSampling_Enable_Params, enable);
    check(cuptiPmSamplingEnable(&enable));
    sampler = enable.pPmSamplingObject;
    PARAMS(CUpti_PmSampling_SetConfig_Params, options);
    options.pPmSamplingObject = sampler;
    options.configSize = config.size();
    options.pConfig = config.data();
    options.hardwareBufferSize = 32u << 20;
    options.triggerMode = CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL;
    options.samplingInterval = period_us * 1000;
    check(cuptiPmSamplingSetConfig(&options));
    PARAMS(CUpti_PmSampling_GetCounterDataSize_Params, storage);
    storage.pPmSamplingObject = sampler;
    storage.pMetricNames = metrics.data();
    storage.numMetrics = metrics.size();
    storage.maxSamples = period_us < 100 ? 8192 : 1000;
    check(cuptiPmSamplingGetCounterDataSize(&storage));
    data.resize(storage.counterDataSize);
  }

  void reset() {
    PARAMS(CUpti_PmSampling_CounterDataImage_Initialize_Params, init);
    init.pPmSamplingObject = sampler;
    init.pCounterData = data.data();
    init.counterDataSize = data.size();
    check(cuptiPmSamplingCounterDataImageInitialize(&init));
  }

  struct Sample {
    uint64_t begin, end;
    std::array<double, metrics.size()> sectors;
  };

  bool decode(std::vector<Sample>& samples) {
    PARAMS(CUpti_PmSampling_DecodeData_Params, read);
    read.pPmSamplingObject = sampler;
    read.pCounterDataImage = data.data();
    read.counterDataImageSize = data.size();
    check(cuptiPmSamplingDecodeData(&read));
    if (read.overflow) throw std::runtime_error("counter hardware buffer overrun");
    PARAMS(CUpti_PmSampling_GetCounterDataInfo_Params, info);
    info.pCounterDataImage = data.data();
    info.counterDataImageSize = data.size();
    check(cuptiPmSamplingGetCounterDataInfo(&info));
    for (size_t i = 0; i < info.numCompletedSamples; i++) {
      PARAMS(CUpti_PmSampling_CounterData_GetSampleInfo_Params, stamp);
      stamp.pPmSamplingObject = sampler;
      stamp.pCounterDataImage = data.data();
      stamp.counterDataImageSize = data.size();
      stamp.sampleIndex = i;
      check(cuptiPmSamplingCounterDataGetSampleInfo(&stamp));
      Sample row{stamp.startTimestamp, stamp.endTimestamp, {}};
      PARAMS(CUpti_Profiler_Host_EvaluateToGpuValues_Params, eval);
      eval.pHostObject = evaluator;
      eval.pCounterDataImage = data.data();
      eval.counterDataImageSize = data.size();
      eval.rangeIndex = i;
      eval.ppMetricNames = metrics.data();
      eval.numMetrics = metrics.size();
      eval.pMetricValues = row.sectors.data();
      check(cuptiProfilerHostEvaluateToGpuValues(&eval));
      for (double value : row.sectors)
        if (!std::isfinite(value) || value < 0) throw std::runtime_error("bad sector count");
      samples.push_back(row);
    }
    if (read.decodeStopReason != CUPTI_PM_SAMPLING_DECODE_STOP_REASON_COUNTER_DATA_FULL)
      return false;
    // A full host image still leaves unread records in the device buffer.
    if (!info.numCompletedSamples) throw std::runtime_error("counter decoder stalled");
    return true;
  }

  void drain(std::vector<Sample>& samples) {
    while (decode(samples)) reset();
  }

  void collect(int ms, int period_us) {
    std::vector<Sample> samples;
    // The duration is in ms but fine traces can produce 100 samples per ms.
    // Avoid copying the accumulated trace while the GPU is still sampling.
    // Leave headroom for the last polling interval and the stop call.
    samples.reserve(((size_t(ms) + 500) * 1000 + period_us - 1) / period_us);
    reset();
    PARAMS(CUpti_PmSampling_Start_Params, start);
    start.pPmSamplingObject = sampler;
    check(cuptiPmSamplingStart(&start));
    running = true;
    std::fprintf(stderr, "Sampling GPU 0 for %d ms\n", ms);
    const auto until = Clock::now() + std::chrono::milliseconds(ms);
    while (Clock::now() < until) {
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      drain(samples);
      reset();
    }
    PARAMS(CUpti_PmSampling_Stop_Params, end);
    end.pPmSamplingObject = sampler;
    check(cuptiPmSamplingStop(&end));
    running = false;
    drain(samples);
    if (samples.empty()) throw std::runtime_error("no counter samples");
    for (const auto& s : samples) {
      std::printf("%llu %llu", static_cast<unsigned long long>(s.begin),
                  static_cast<unsigned long long>(s.end));
      for (size_t i = 0; i < metrics.size(); i++)
        std::printf(" %s=%.17g", metrics[i], s.sectors[i]);
      std::putchar('\n');
    }
    if (std::fflush(stdout) || std::ferror(stdout)) throw std::runtime_error("output failed");
  }
};
#undef PARAMS
}  // namespace

int main(int argc, char** argv) {
  auto parse = [](std::string_view arg, int& value, int lo, int hi) {
    auto [end, ec] = std::from_chars(arg.data(), arg.data() + arg.size(), value);
    return ec == std::errc{} && end == arg.data() + arg.size() && value >= lo && value <= hi;
  };
  int ms = 0, period_us = 1000;
  if (argc < 2 || argc > 3 || !parse(argv[1], ms, 1, 3600000) ||
      (argc == 3 && !parse(argv[2], period_us, 10, 1000))) {
    std::fprintf(stderr, "usage: %s MILLISECONDS (1..3600000) [PERIOD_US (10..1000)]\n", argv[0]);
    return 2;
  }
  try {
    Sampler s;
    s.prepare(period_us);
    s.collect(ms, period_us);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "collect_l2: %s\n", e.what());
    return 1;
  }
}
