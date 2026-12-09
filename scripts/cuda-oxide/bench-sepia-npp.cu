// RGB8 sepia NPP comparison for Kornia PR #1726.
// Build the PR's generated kernels.ptx before running this standalone benchmark.
// With CUDA and NPP on the system toolchain:
//   nvcc -std=c++20 -O3 bench-sepia-npp.cu -lnppicc -lnppc -lcuda -o bench-sepia-npp
//   ./bench-sepia-npp crates/kornia-oxide-kernels/kernels.ptx
// The timed section uses device-resident buffers. Output is GPU time per launch.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>
#include <npp.h>

static void check(int status, const char *call) {
    if (status != 0) {
        std::fprintf(stderr, "%s returned %d\n", call, status);
        std::exit(1);
    }
}

#define CHECK(call) check(call, #call)

template<class Launch>
static float time_rounds(cudaStream_t stream, cudaEvent_t start, cudaEvent_t end, Launch launch) {
    constexpr int iterations = 100;
    float best = 1e6f;
    for (int warmup = 0; warmup < 50; ++warmup) launch();
    CHECK(cudaStreamSynchronize(stream));
    for (int round = 0; round < 5; ++round) {
        CHECK(cudaEventRecord(start, stream));
        for (int i = 0; i < iterations; ++i) launch();
        CHECK(cudaEventRecord(end, stream));
        CHECK(cudaEventSynchronize(end));
        float ms = 0;
        CHECK(cudaEventElapsedTime(&ms, start, end));
        best = std::min(best, ms / iterations);
    }
    return best;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s generated-kernels.ptx\n", argv[0]);
        return 2;
    }
    CHECK(cudaSetDevice(0));
    cudaDeviceProp device{};
    CHECK(cudaGetDeviceProperties(&device, 0));
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    NppStreamContext npp_context{};
    CHECK(nppGetStreamContext(&npp_context));
    npp_context.hStream = stream;
    CHECK(cudaStreamGetFlags(stream, &npp_context.nStreamFlags));
    const NppLibraryVersion *npp_version = nppGetLibVersion();
    std::printf("%s (sm_%d%d), NPP %d.%d.%d\n", device.name, device.major, device.minor,
                npp_version->major, npp_version->minor, npp_version->build);

    CUmodule module;
    CUfunction sepia;
    CHECK(cuModuleLoad(&module, argv[1]));
    CHECK(cuModuleGetFunction(&sepia, module, "sepia_from_rgb_u8"));
    cudaEvent_t start, end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));

    const Npp32f matrix[3][4] = {
        {101 / 256.0f, 197 / 256.0f, 48 / 256.0f, 0},
        {89 / 256.0f, 176 / 256.0f, 43 / 256.0f, 0},
        {70 / 256.0f, 137 / 256.0f, 34 / 256.0f, 0},
    };
    const std::array<std::pair<int, int>, 3> sizes = {{{320, 240}, {1920, 1080}, {3840, 2160}}};
    std::puts("Size | oxide min, median, max (ms) | NPP min, median, max (ms) | differing bytes | max byte difference");
    for (const auto &[width, height] : sizes) {
        uint32_t pixels = static_cast<uint32_t>(width * height);
        const size_t bytes = 3 * static_cast<size_t>(pixels);
        std::vector<uint8_t> input(bytes), oxide_host(bytes), npp_host(bytes);
        for (size_t i = 0; i < bytes; ++i) {
            const uint32_t pattern = static_cast<uint32_t>(i) * 2654435761u;
            input[i] = static_cast<uint8_t>((pattern << 7) | (pattern >> 25));
        }
        uint8_t *src, *oxide_dst, *npp_dst;
        CHECK(cudaMalloc(&src, bytes));
        CHECK(cudaMalloc(&oxide_dst, bytes));
        CHECK(cudaMalloc(&npp_dst, bytes));
        CHECK(cudaMemcpyAsync(src, input.data(), bytes, cudaMemcpyHostToDevice, stream));
        auto oxide = [&] {
            constexpr unsigned block_size = 256;
            const unsigned blocks = (pixels + 4 * block_size - 1) / (4 * block_size);
            void *args[] = {&src, &oxide_dst, &pixels};
            CHECK(cuLaunchKernel(sepia, blocks, 1, 1, block_size, 1, 1, 0, stream, args, nullptr));
        };
        auto npp = [&] {
            CHECK(nppiColorTwist32f_8u_C3R_Ctx(src, width * 3, npp_dst, width * 3,
                                             {width, height}, matrix, npp_context));
        };
        oxide();
        npp();
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaMemcpyAsync(oxide_host.data(), oxide_dst, bytes, cudaMemcpyDeviceToHost, stream));
        CHECK(cudaMemcpyAsync(npp_host.data(), npp_dst, bytes, cudaMemcpyDeviceToHost, stream));
        CHECK(cudaStreamSynchronize(stream));
        size_t differing = 0;
        int max_difference = 0;
        for (size_t i = 0; i < bytes; ++i) {
            const int difference = std::abs(int(oxide_host[i]) - int(npp_host[i]));
            differing += difference != 0;
            max_difference = std::max(max_difference, difference);
        }

        std::array<float, 5> oxide_ms{}, npp_ms{};
        for (size_t i = 0; i < oxide_ms.size(); ++i) {
            if (i % 2 == 0) {
                npp_ms[i] = time_rounds(stream, start, end, npp);
                oxide_ms[i] = time_rounds(stream, start, end, oxide);
            } else {
                oxide_ms[i] = time_rounds(stream, start, end, oxide);
                npp_ms[i] = time_rounds(stream, start, end, npp);
            }
        }
        std::sort(oxide_ms.begin(), oxide_ms.end());
        std::sort(npp_ms.begin(), npp_ms.end());
        std::printf("%dx%d | %.4f, %.4f, %.4f | %.4f, %.4f, %.4f | %zu | %d\n",
                    width, height, oxide_ms.front(), oxide_ms[2], oxide_ms.back(),
                    npp_ms.front(), npp_ms[2], npp_ms.back(), differing, max_difference);
        CHECK(cudaFree(npp_dst));
        CHECK(cudaFree(oxide_dst));
        CHECK(cudaFree(src));
    }
    CHECK(cudaEventDestroy(end));
    CHECK(cudaEventDestroy(start));
    CHECK(cuModuleUnload(module));
    CHECK(cudaStreamDestroy(stream));
}
