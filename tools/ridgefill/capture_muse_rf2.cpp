// Capture RidgeFill calibration layer inputs from a Muse-Glimmer GGUF model (multiple h_S split candidates).
// Writes chunk_XXXXXX.bin: u32 n_rows, then for each captured layer in order
// (h_S at each split in SPLITS, then every global layer [L,L,L,G] >= min split - 1? no: all global layers >= 16)
// n_rows * n_embd float32 values in token order.
// usage: capture_muse_rf2 MODEL CORPUS OUTDIR SPLITS [MAX_TOKENS] [SEG_LEN] [CHUNK]
//   SPLITS: comma separated, e.g. 16,20,24,28
#include "llama.h"
#include "llama-ext.h"
#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static void quiet_log(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s MODEL CORPUS OUTDIR SPLITS [MAX_TOKENS] [SEG_LEN] [CHUNK]\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const char * corpus_path = argv[2];
    const char * out_dir = argv[3];
    std::vector<int> splits;
    {
        std::stringstream ss(argv[4]);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) { splits.push_back(std::atoi(tok.c_str())); }
        }
    }
    const int max_tokens = argc > 5 ? std::atoi(argv[5]) : 200000;
    const int seg_len = argc > 6 ? std::atoi(argv[6]) : 8192;
    const int chunk = argc > 7 ? std::atoi(argv[7]) : 2048;

    llama_backend_init();
    llama_log_set(quiet_log, nullptr);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        std::fprintf(stderr, "failed to load model\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_layer = llama_model_n_layer(model);
    const int n_embd = (int) llama_model_n_embd(model);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t) seg_len;
    cparams.n_batch = (uint32_t) chunk;
    cparams.n_ubatch = (uint32_t) chunk;
    cparams.n_threads = 12;
    cparams.n_threads_batch = 12;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k = GGML_TYPE_F16;
    cparams.type_v = GGML_TYPE_F16;
    cparams.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "failed to create context\n");
        return 1;
    }

    std::vector<int> layers;
    for (int s : splits) {
        layers.push_back(s);
    }
    const int min_split = *std::min_element(splits.begin(), splits.end());
    for (int il = min_split; il < n_layer; ++il) {
        if (il % 4 == 3) { // Muse-Glimmer global (NoPE) layers: [L,L,L,G]
            layers.push_back(il);
        }
    }
    std::fprintf(stderr, "capturing %zu layers:", layers.size());
    for (int lid : layers) { std::fprintf(stderr, " %d", lid); }
    std::fprintf(stderr, " (n_layer=%d n_embd=%d)\n", n_layer, n_embd);
    for (int lid : layers) {
        llama_set_embeddings_layer_inp(ctx, (uint32_t) lid, true);
    }

    std::ifstream f(corpus_path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    std::string text = ss.str();
    std::fprintf(stderr, "corpus bytes: %zu\n", text.size());

    int n_tok = llama_tokenize(vocab, text.data(), (int32_t) text.size(), nullptr, 0, true, false);
    if (n_tok < 0) { n_tok = -n_tok; }
    std::vector<llama_token> tokens((size_t) n_tok);
    int got = llama_tokenize(vocab, text.data(), (int32_t) text.size(), tokens.data(), (int32_t) tokens.size(), true, false);
    if (got < 0) {
        std::fprintf(stderr, "tokenize failed: %d\n", got);
        return 1;
    }
    tokens.resize((size_t) got);
    std::fprintf(stderr, "corpus tokens: %d\n", got);
    const llama_token bos = llama_vocab_bos(vocab);

    int written = 0;
    int chunk_idx = 0;
    for (int seg_start = 0; seg_start < (int) tokens.size() && written < max_tokens; seg_start += seg_len - 1) {
        int seg_end = std::min<int>((int) tokens.size(), seg_start + seg_len - 1);
        std::vector<llama_token> seg;
        seg.reserve((size_t) (seg_end - seg_start + 1));
        seg.push_back(bos);
        seg.insert(seg.end(), tokens.begin() + seg_start, tokens.begin() + seg_end);

        llama_memory_clear(llama_get_memory(ctx), true);

        for (int off = 0; off < (int) seg.size() && written < max_tokens; off += chunk) {
            int n = std::min<int>(chunk, (int) seg.size() - off);
            llama_batch batch = llama_batch_get_one(seg.data() + off, n);
            int ret = llama_decode(ctx, batch);
            if (ret != 0) {
                std::fprintf(stderr, "llama_decode failed ret=%d at chunk %d\n", ret, chunk_idx);
                return 1;
            }
            llama_synchronize(ctx);
            char path[1024];
            std::snprintf(path, sizeof(path), "%s/chunk_%06d.bin", out_dir, chunk_idx);
            FILE * fo = std::fopen(path, "wb");
            if (!fo) {
                std::fprintf(stderr, "cannot write %s\n", path);
                return 1;
            }
            uint32_t n32 = (uint32_t) n;
            std::fwrite(&n32, sizeof(n32), 1, fo);
            std::vector<ggml_fp16_t> h16((size_t) n * n_embd);
            for (int lid : layers) {
                const float * p = llama_get_embeddings_layer_inp(ctx, (uint32_t) lid);
                if (!p) {
                    std::fprintf(stderr, "layer %d input is null\n", lid);
                    return 1;
                }
                ggml_fp32_to_fp16_row(p, h16.data(), (int64_t) n * n_embd);
                std::fwrite(h16.data(), sizeof(ggml_fp16_t), (size_t) n * n_embd, fo);
            }
            std::fclose(fo);
            written += n;
            ++chunk_idx;
            if (chunk_idx % 10 == 0) {
                std::fprintf(stderr, "chunk %d: total %d tokens\n", chunk_idx, written);
            }
        }
    }
    std::fprintf(stderr, "done: %d rows in %d chunks\n", written, chunk_idx);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
