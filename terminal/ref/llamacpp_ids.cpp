// ref/llamacpp_ids.cpp - run llama.cpp on given token ids and write an nc-taps-1 dump (logits, tokens, greedy),
// so terminal/tools/nc_compare.py can put llama.cpp next to the fp32 reference and the Strata engine.
//
// Build against a llama.cpp build tree (checked with 80ca635e1, the NemoChonk merge):
//   c++ -O2 -std=c++17 terminal/ref/llamacpp_ids.cpp -I$LLAMA/include -I$LLAMA/ggml/include \
//       -L$LLAMA/build-cpu/bin -lllama -lggml -lggml-base -Wl,-rpath,$LLAMA/build-cpu/bin -o llamacpp_ids
// Run:
//   llamacpp_ids MODEL.gguf 1,17,256 OUT_DIR [N_GEN]
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static void write_tap(const std::string& dir, const std::string& name, const void* data, size_t bytes) {
    std::ofstream(dir + "/" + name + ".bin", std::ios::binary).write(static_cast<const char*>(data), (std::streamsize)bytes);
}

static std::string rows_json(int first, int n) {
    std::string s = "[";
    for (int i = 0; i < n; ++i) s += (i ? ", " : "") + std::to_string(first + i);
    return s + "]";
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s MODEL.gguf IDS_CSV OUT_DIR [N_GEN]\n", argv[0]);
        return 2;
    }
    const std::string model_path = argv[1], out = argv[3];
    const int n_gen = argc > 4 ? std::atoi(argv[4]) : 0;
    std::vector<llama_token> toks;
    std::stringstream ss(argv[2]);
    for (std::string t; std::getline(ss, t, ',');) toks.push_back((llama_token)std::atoi(t.c_str()));

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { std::fprintf(stderr, "load failed\n"); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)(toks.size() + n_gen + 16);
    cp.n_batch = cp.n_ctx;
    cp.n_ubatch = cp.n_ctx;
    cp.n_threads = cp.n_threads_batch = 8;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "context failed\n"); return 1; }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    if (llama_decode(ctx, llama_batch_get_one(toks.data(), (int32_t)toks.size())) != 0) {
        std::fprintf(stderr, "decode failed\n");
        return 1;
    }
    std::vector<float> last(llama_get_logits_ith(ctx, -1), llama_get_logits_ith(ctx, -1) + n_vocab);
    std::vector<int32_t> greedy;
    llama_token next = 0;
    {
        int best = 0;
        for (int i = 1; i < n_vocab; ++i) if (last[(size_t)i] > last[(size_t)best]) best = i;
        next = best;
    }
    for (int g = 0; g < n_gen; ++g) {
        greedy.push_back(next);
        if (g + 1 == n_gen) break;
        if (llama_decode(ctx, llama_batch_get_one(&next, 1)) != 0) { std::fprintf(stderr, "decode failed\n"); return 1; }
        const float* lg = llama_get_logits_ith(ctx, -1);
        int best = 0;
        for (int i = 1; i < n_vocab; ++i) if (lg[i] > lg[best]) best = i;
        next = best;
    }

    std::filesystem::create_directories(out);
    const int T = (int)toks.size();
    std::vector<int32_t> t32(toks.begin(), toks.end());
    write_tap(out, "logits", last.data(), last.size() * sizeof(float));
    write_tap(out, "tokens", t32.data(), t32.size() * sizeof(int32_t));
    std::ofstream m(out + "/manifest.json");
    m << "{\"format\": \"nc-taps-1\", \"meta\": {\"impl\": \"llama.cpp\", \"model\": \"" << model_path << "\"}, \"taps\": {\n"
      << " \"logits\": {\"file\": \"logits.bin\", \"dtype\": \"f32\", \"shape\": [1, " << n_vocab << "], \"rows\": [" << (T - 1) << "]},\n"
      << " \"tokens\": {\"file\": \"tokens.bin\", \"dtype\": \"i32\", \"shape\": [" << T << "], \"rows\": " << rows_json(0, T) << "}";
    if (!greedy.empty()) {
        write_tap(out, "greedy", greedy.data(), greedy.size() * sizeof(int32_t));
        m << ",\n \"greedy\": {\"file\": \"greedy.bin\", \"dtype\": \"i32\", \"shape\": [" << greedy.size()
          << "], \"rows\": " << rows_json(T, (int)greedy.size()) << "}";
    }
    m << "\n}}\n";
    std::printf("greedy:");
    for (int32_t g : greedy) std::printf(" %d", g);
    std::printf("\n");
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
