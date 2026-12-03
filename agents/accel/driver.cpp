// Copyright 2026 ETH Zurich and the Alloy authors.
// SPDX-License-Identifier: GPL-3.0-or-later
// The fixed host of the accelerator E3 studies (GH200 CUDA, MI300A HIP, AVX-512 C): reads the inputs in0..in2 from
// files, places them on the device (GPU) or in host memory (CPU), calls alloy_kernel once to warm up and REPS times
// timed, writes the last output, and prints "ALLOY_TIMES <ms of each call>" and "ALLOY_MS <median ms of one call>".
//   ./run N OUT_BYTES REPS in0.bin in1.bin in2.bin out.bin     (an empty in*.bin is a missing input: null)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" void alloy_kernel(const void* in0, const void* in1, const void* in2, void* out, int n);

#if defined(ALLOY_CUDA) || defined(ALLOY_HIP)
#if defined(ALLOY_CUDA)
#include <cuda_runtime.h>
#define GPU(name) cuda##name
#else
#include <hip/hip_runtime.h>
#define GPU(name) hip##name
#endif
static void must(GPU(Error_t) code, const char* what) {
    if (code != GPU(Success)) {
        std::fprintf(stderr, "ALLOY_ERROR %s: %s\n", what, GPU(GetErrorString)(code));
        std::exit(3);
    }
}
static void* place(const std::vector<char>& data, size_t bytes) {
    void* p = nullptr;
    if (bytes == 0) return nullptr;
    must(GPU(Malloc)(&p, bytes), "malloc");
    if (data.empty()) must(GPU(Memset)(p, 0, bytes), "memset");
    else must(GPU(Memcpy)(p, data.data(), bytes, GPU(MemcpyHostToDevice)), "copy in");
    return p;
}
static void fetch(std::vector<char>& data, const void* p) {
    must(GPU(Memcpy)(data.data(), p, data.size(), GPU(MemcpyDeviceToHost)), "copy out");
}
static double call(const void* a, const void* b, const void* c, void* o, int n) {
    GPU(Event_t) start, stop;
    must(GPU(EventCreate)(&start), "event");
    must(GPU(EventCreate)(&stop), "event");
    must(GPU(EventRecord)(start, 0), "record");
    alloy_kernel(a, b, c, o, n);
    must(GPU(EventRecord)(stop, 0), "record");
    must(GPU(EventSynchronize)(stop), "the kernel");
    must(GPU(GetLastError)(), "the kernel");
    float ms = 0.0f;
    must(GPU(EventElapsedTime)(&ms, start, stop), "elapsed");
    GPU(EventDestroy)(start);
    GPU(EventDestroy)(stop);
    return ms;
}
#else
static void* place(const std::vector<char>& data, size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = std::aligned_alloc(64, (bytes + 63) / 64 * 64);
    if (data.empty()) std::memset(p, 0, bytes);
    else std::memcpy(p, data.data(), bytes);
    return p;
}
static void fetch(std::vector<char>& data, const void* p) { std::memcpy(data.data(), p, data.size()); }
static double call(const void* a, const void* b, const void* c, void* o, int n) {
    const auto start = std::chrono::steady_clock::now();
    alloy_kernel(a, b, c, o, n);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}
#endif

static std::vector<char> load(const char* path) {
    std::vector<char> data;
    if (FILE* f = std::fopen(path, "rb")) {
        std::fseek(f, 0, SEEK_END);
        data.resize(std::ftell(f));
        std::fseek(f, 0, SEEK_SET);
        if (std::fread(data.data(), 1, data.size(), f) != data.size()) std::exit(2);
        std::fclose(f);
    }
    return data;
}

int main(int argc, char** argv) {
    if (argc != 8) return 2;
    const int n = std::atoi(argv[1]), reps = std::atoi(argv[3]);
    const size_t out_bytes = std::strtoull(argv[2], nullptr, 10);
    std::vector<char> in[3] = {load(argv[4]), load(argv[5]), load(argv[6])};
    const void* a = place(in[0], in[0].size());
    const void* b = place(in[1], in[1].size());
    const void* c = place(in[2], in[2].size());
    void* o = place({}, out_bytes);
    call(a, b, c, o, n);  // warm-up; its output is checked below too, overwritten by every timed call
    std::vector<double> times;
    for (int r = 0; r < reps; ++r) times.push_back(call(a, b, c, o, n));
    std::vector<char> out(out_bytes);
    fetch(out, o);
    if (FILE* f = std::fopen(argv[7], "wb")) {
        std::fwrite(out.data(), 1, out.size(), f);
        std::fclose(f);
    }
    std::printf("ALLOY_TIMES");  // every timed call in order, for host.py's rank test
    for (double t : times) std::printf(" %.6f", t);
    std::printf("\n");
    std::sort(times.begin(), times.end());
    std::printf("ALLOY_MS %.6f\n", times[times.size() / 2]);
    return 0;
}
