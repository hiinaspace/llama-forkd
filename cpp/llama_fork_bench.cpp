#include "llama.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s MODEL P_TOKENS GEN_TOKENS N_CTX [UB] [KV_Q8]\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    int n_prefix = atoi(argv[2]);
    int n_gen    = atoi(argv[3]);
    int n_ctx    = atoi(argv[4]);
    int n_ubatch = argc > 5 ? atoi(argv[5]) : 256;

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) { fprintf(stderr, "failed to load model\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx       = n_ctx;
    cparams.n_batch     = std::max(n_ubatch, 512);
    cparams.n_ubatch    = n_ubatch;
    cparams.n_seq_max   = 16;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k      = GGML_TYPE_Q8_0;
    cparams.type_v      = GGML_TYPE_Q8_0;
    cparams.kv_unified  = true;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "failed to create ctx\n"); return 1; }
    llama_memory_t mem = llama_get_memory(ctx);

    // Build realistic coding token prefix
    std::string text;
    text.reserve(n_prefix * 5);
    const char * sample = "int compute_attention_block(const float* q, const float* k, const float* v, float* out, int seq_len, int head_dim) {\n    float scale = 1.0f / sqrtf((float)head_dim);\n    for (int i = 0; i < seq_len; ++i) { out[i] = q[i] * k[i] * scale + v[i]; }\n    return seq_len;\n}\n";
    while ((int)text.size() < n_prefix * 5) text += sample;

    std::vector<llama_token> tokens(n_prefix * 4);
    int n_tok = llama_tokenize(vocab, text.c_str(), (int)text.size(), tokens.data(), (int)tokens.size(), true, false);
    if (n_tok < n_prefix) { fprintf(stderr, "tokenize too short: %d\n", n_tok); return 1; }
    tokens.resize(n_prefix);

    // 1. Prefill shared prefix ONCE into seq 0
    auto t0 = std::chrono::steady_clock::now();
    llama_batch batch = llama_batch_init(cparams.n_batch, 0, 1);
    for (int pos = 0; pos < n_prefix; pos += cparams.n_batch) {
        int chunk = std::min((int)cparams.n_batch, n_prefix - pos);
        batch.n_tokens = chunk;
        for (int i = 0; i < chunk; ++i) {
            batch.token[i]     = tokens[pos + i];
            batch.pos[i]       = pos + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = (pos + i == n_prefix - 1) ? 1 : 0;
        }
        if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "prefill failed at %d\n", pos); return 1; }
    }
    double pp_ms = ms_since(t0);
    fprintf(stdout, "PREFILL n_prefix=%d pp_ms=%.1f pp_tps=%.1f\n", n_prefix, pp_ms, n_prefix * 1000.0 / pp_ms);
    fflush(stdout);
    llama_batch_free(batch);

    int batches[] = {1, 2, 4, 8};
    int n_vocab = llama_vocab_n_tokens(vocab);

    for (int B : batches) {
        // Clean all branch seqs 1..15, keep seq 0 prefix intact!
        for (int s = 1; s < 16; ++s) llama_memory_seq_rm(mem, s, -1, -1);

        auto tf = std::chrono::steady_clock::now();
        // Zero-copy fork: copy seq 0 prefix KV references to seqs 1..B
        for (int s = 1; s <= B; ++s) {
            llama_memory_seq_cp(mem, 0, s, 0, n_prefix);
        }
        double fork_ms = ms_since(tf);

        // Give each branch a distinct 1-token divergence at pos = n_prefix
        llama_batch dbatch = llama_batch_init(B, 0, 1);
        std::vector<llama_token> cur_tok(B);
        for (int i = 0; i < B; ++i) cur_tok[i] = tokens[i % n_prefix];

        auto td = std::chrono::steady_clock::now();
        int cur_pos = n_prefix;
        for (int step = 0; step < n_gen; ++step) {
            dbatch.n_tokens = B;
            for (int i = 0; i < B; ++i) {
                dbatch.token[i]     = cur_tok[i];
                dbatch.pos[i]       = cur_pos;
                dbatch.n_seq_id[i]  = 1;
                dbatch.seq_id[i][0] = i + 1;
                dbatch.logits[i]    = 1;
            }
            if (llama_decode(ctx, dbatch) != 0) {
                fprintf(stderr, "decode failed B=%d step=%d\n", B, step);
                return 1;
            }
            for (int i = 0; i < B; ++i) {
                const float * logits = llama_get_logits_ith(ctx, i);
                // greedy + tiny branch-unique offset on step 0 to keep trajectories distinct
                int best = 0;
                float best_v = logits[0];
                for (int v = 1; v < n_vocab; ++v) {
                    if (logits[v] > best_v) { best_v = logits[v]; best = v; }
                }
                cur_tok[i] = (step == 0) ? ((best + i) % n_vocab) : best;
            }
            cur_pos++;
        }
        double dec_ms = ms_since(td);
        double per_seq = n_gen * 1000.0 / dec_ms;
        double agg_tps = (B * n_gen) * 1000.0 / dec_ms;
        fprintf(stdout, "FORK_BENCH P=%d B=%d fork_ms=%.3f dec_s=%.2f per_seq=%.1f agg_tps=%.1f kv_cells_needed=%d\n",
                n_prefix, B, fork_ms, dec_ms / 1000.0, per_seq, agg_tps, n_prefix + B * n_gen);
        fflush(stdout);
        llama_batch_free(dbatch);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
