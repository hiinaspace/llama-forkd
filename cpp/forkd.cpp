#include "llama.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <poll.h>
#include <string>
#include <unistd.h>
#include <vector>

using json = nlohmann::json;

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static std::vector<llama_token> tokenize_str(const llama_vocab * vocab, const std::string & text, bool add_bos) {
    int cap = (int)text.size() + 64;
    std::vector<llama_token> toks(cap);
    int n = llama_tokenize(vocab, text.c_str(), (int)text.size(), toks.data(), cap, add_bos, true);
    if (n < 0) {
        toks.resize(-n);
        n = llama_tokenize(vocab, text.c_str(), (int)text.size(), toks.data(), -n, add_bos, true);
    }
    if (n < 0) return {};
    toks.resize(n);
    return toks;
}

static std::string detok_piece(const llama_vocab * vocab, llama_token tok) {
    char buf[256];
    int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
    if (n < 0) {
        std::string s(-n, '\0');
        llama_token_to_piece(vocab, tok, s.data(), -n, 0, true);
        return s;
    }
    return std::string(buf, n);
}

// Non-blocking line reader for mid-decode cancel commands on stdin
struct StdinReader {
    std::string buf;
    bool read_line_blocking(std::string & out) {
        while (true) {
            auto nl = buf.find('\n');
            if (nl != std::string::npos) {
                out = buf.substr(0, nl);
                buf.erase(0, nl + 1);
                return true;
            }
            char tmp[4096];
            ssize_t n = read(STDIN_FILENO, tmp, sizeof(tmp));
            if (n <= 0) {
                if (!buf.empty()) {
                    out = buf;
                    buf.clear();
                    return true;
                }
                return false;
            }
            buf.append(tmp, (size_t)n);
        }
    }

    bool try_read_line(std::string & out) {
        auto nl = buf.find('\n');
        if (nl != std::string::npos) {
            out = buf.substr(0, nl);
            buf.erase(0, nl + 1);
            return true;
        }
        struct pollfd pfd = {STDIN_FILENO, POLLIN, 0};
        while (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN)) {
            char tmp[4096];
            ssize_t n = read(STDIN_FILENO, tmp, sizeof(tmp));
            if (n <= 0) break;
            buf.append(tmp, (size_t)n);
            nl = buf.find('\n');
            if (nl != std::string::npos) {
                out = buf.substr(0, nl);
                buf.erase(0, nl + 1);
                return true;
            }
        }
        return false;
    }
};

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL [N_CTX=32768] [UB=256] [KV_TYPE=q8_0]\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    int n_ctx    = argc > 2 ? atoi(argv[2]) : 32768;
    int n_ubatch = argc > 3 ? atoi(argv[3]) : 256;
    std::string kv_type = argc > 4 ? argv[4] : "q8_0";

    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
    }, nullptr);

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) { fprintf(stderr, "forkd: failed to load model\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = n_ctx;
    cparams.n_batch         = std::max(n_ubatch, 512);
    cparams.n_ubatch        = n_ubatch;
    cparams.n_seq_max       = 32;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    ggml_type gkv = (kv_type == "f16") ? GGML_TYPE_F16 : (kv_type == "q4_0" ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0);
    cparams.type_k          = gkv;
    cparams.type_v          = gkv;
    cparams.kv_unified      = true;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "forkd: failed to create context\n"); return 1; }
    llama_memory_t mem = llama_get_memory(ctx);

    std::map<int, int> seq_pos;

    auto eval_tokens = [&](int seq, const std::vector<llama_token> & toks, bool need_last_logit) -> bool {
        int start_pos = seq_pos.count(seq) ? seq_pos[seq] : 0;
        llama_batch batch = llama_batch_init(cparams.n_batch, 0, 1);
        for (int off = 0; off < (int)toks.size(); off += (int)cparams.n_batch) {
            int chunk = std::min((int)cparams.n_batch, (int)toks.size() - off);
            batch.n_tokens = chunk;
            for (int i = 0; i < chunk; ++i) {
                batch.token[i]     = toks[off + i];
                batch.pos[i]       = start_pos + off + i;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = seq;
                batch.logits[i]    = (need_last_logit && (off + i == (int)toks.size() - 1)) ? 1 : 0;
            }
            if (llama_decode(ctx, batch) != 0) {
                llama_batch_free(batch);
                return false;
            }
        }
        llama_batch_free(batch);
        seq_pos[seq] = start_pos + (int)toks.size();
        return true;
    };

    std::cout << json({{"ready", true}, {"n_ctx", n_ctx}, {"n_ubatch", n_ubatch}, {"kv_type", kv_type}}).dump()
              << "\n" << std::flush;

    StdinReader reader;
    std::string line;
    while (reader.read_line_blocking(line)) {
        if (line.empty()) continue;
        json req, resp;
        try {
            req = json::parse(line);
        } catch (const std::exception & e) {
            std::cout << json({{"ok", false}, {"error", e.what()}}).dump() << "\n" << std::flush;
            continue;
        }
        std::string op = req.value("op", "");

        if (op == "reset") {
            llama_memory_clear(mem, true);
            seq_pos.clear();
            resp = {{"ok", true}};
        } else if (op == "status") {
            json live = json::object();
            for (auto & kv : seq_pos) live[std::to_string(kv.first)] = kv.second;
            resp = {{"ok", true}, {"n_ctx", n_ctx}, {"live_seqs", live}};
        } else if (op == "prefill") {
            int seq = req.value("seq", 0);
            std::string text = req.value("text", "");
            bool add_bos = req.value("add_bos", true);
            llama_memory_seq_rm(mem, seq, -1, -1);
            seq_pos[seq] = 0;
            auto toks = tokenize_str(vocab, text, add_bos);
            auto t0 = std::chrono::steady_clock::now();
            bool ok = eval_tokens(seq, toks, false);
            double ms = ms_since(t0);
            resp = {{"ok", ok}, {"seq", seq}, {"n_tokens", (int)toks.size()}, {"pp_ms", ms},
                    {"pp_tps", ms > 0 ? toks.size() * 1000.0 / ms : 0.0}};
        } else if (op == "fork") {
            int src = req.value("src", 0);
            auto dsts = req.at("dsts").get<std::vector<int>>();
            int src_len = seq_pos.count(src) ? seq_pos[src] : 0;
            auto t0 = std::chrono::steady_clock::now();
            for (int d : dsts) {
                llama_memory_seq_rm(mem, d, -1, -1);
                llama_memory_seq_cp(mem, src, d, 0, src_len);
                seq_pos[d] = src_len;
            }
            double ms = ms_since(t0);
            resp = {{"ok", true}, {"src", src}, {"src_len", src_len}, {"dsts", dsts}, {"fork_ms", ms}};
        } else if (op == "extend") {
            int seq = req.at("seq").get<int>();
            std::string text = req.value("text", "");
            auto toks = tokenize_str(vocab, text, false);
            auto t0 = std::chrono::steady_clock::now();
            bool ok = toks.empty() ? true : eval_tokens(seq, toks, false);
            double ms = ms_since(t0);
            resp = {{"ok", ok}, {"seq", seq}, {"n_tokens", (int)toks.size()}, {"pos", seq_pos[seq]}, {"ms", ms}};
        } else if (op == "prune") {
            auto seqs = req.at("seqs").get<std::vector<int>>();
            for (int s : seqs) {
                llama_memory_seq_rm(mem, s, -1, -1);
                seq_pos.erase(s);
            }
            resp = {{"ok", true}, {"pruned", seqs}};
        } else if (op == "generate_batch") {
            auto seqs = req.at("seqs").get<std::vector<int>>();
            auto suffixes = req.value("suffixes", std::vector<std::string>(seqs.size(), ""));
            int max_tokens = req.value("max_tokens", 256);
            float temp = req.value("temperature", 0.6f);
            float top_p = req.value("top_p", 0.95f);
            uint32_t base_seed = req.value("seed", 42u);
            auto stops = req.value("stop", std::vector<std::string>{});
            bool stream_events = req.value("stream_events", false);

            int B = (int)seqs.size();
            auto t_ext = std::chrono::steady_clock::now();
            std::vector<llama_token> next_tok(B);
            bool ok = true;
            for (int i = 0; i < B; ++i) {
                auto toks = tokenize_str(vocab, suffixes[i], false);
                if (toks.empty()) toks = tokenize_str(vocab, "\n", false);
                if (toks.size() > 1) {
                    std::vector<llama_token> head(toks.begin(), toks.end() - 1);
                    if (!eval_tokens(seqs[i], head, false)) { ok = false; break; }
                }
                next_tok[i] = toks.back();
            }
            double ext_ms = ms_since(t_ext);
            if (!ok) {
                std::cout << json({{"ok", false}, {"error", "suffix prefill failed"}}).dump() << "\n" << std::flush;
                continue;
            }

            std::vector<llama_sampler *> samplers(B);
            for (int i = 0; i < B; ++i) {
                auto sparams = llama_sampler_chain_default_params();
                samplers[i] = llama_sampler_chain_init(sparams);
                if (temp <= 0.0f) {
                    llama_sampler_chain_add(samplers[i], llama_sampler_init_greedy());
                } else {
                    llama_sampler_chain_add(samplers[i], llama_sampler_init_top_p(top_p, 1));
                    llama_sampler_chain_add(samplers[i], llama_sampler_init_temp(temp));
                    llama_sampler_chain_add(samplers[i], llama_sampler_init_dist(base_seed + (uint32_t)i * 1009u));
                }
            }

            std::vector<bool> active(B, true);
            std::vector<bool> canceled(B, false);
            std::vector<std::string> outputs(B);
            std::vector<int> gen_counts(B, 0);
            llama_batch dbatch = llama_batch_init(B, 0, 1);

            auto t_dec = std::chrono::steady_clock::now();
            int total_gen = 0;
            for (int step = 0; step < max_tokens; ++step) {
                // Check for async cancel commands from verifier when streaming
                if (stream_events) {
                    std::string cmd_line;
                    while (reader.try_read_line(cmd_line)) {
                        if (cmd_line.empty()) continue;
                        try {
                            json cmd = json::parse(cmd_line);
                            if (cmd.value("op", "") == "cancel_all") {
                                for (int i = 0; i < B; ++i) {
                                    if (active[i]) { active[i] = false; canceled[i] = true; }
                                }
                            } else if (cmd.value("op", "") == "cancel") {
                                for (int cs : cmd.value("seqs", std::vector<int>{})) {
                                    for (int i = 0; i < B; ++i) {
                                        if (seqs[i] == cs && active[i]) {
                                            active[i] = false;
                                            canceled[i] = true;
                                        }
                                    }
                                }
                            }
                        } catch (...) {}
                    }
                }

                std::vector<int> active_idx;
                for (int i = 0; i < B; ++i) if (active[i]) active_idx.push_back(i);
                if (active_idx.empty()) break;

                dbatch.n_tokens = (int)active_idx.size();
                for (int k = 0; k < (int)active_idx.size(); ++k) {
                    int i = active_idx[k];
                    dbatch.token[k]     = next_tok[i];
                    dbatch.pos[k]       = seq_pos[seqs[i]]++;
                    dbatch.n_seq_id[k]  = 1;
                    dbatch.seq_id[k][0] = seqs[i];
                    dbatch.logits[k]    = 1;
                }
                if (llama_decode(ctx, dbatch) != 0) { ok = false; break; }

                for (int k = 0; k < (int)active_idx.size(); ++k) {
                    int i = active_idx[k];
                    llama_token tok = llama_sampler_sample(samplers[i], ctx, k);
                    bool finished = false;
                    if (llama_vocab_is_eog(vocab, tok)) {
                        finished = true;
                    } else {
                        outputs[i] += detok_piece(vocab, tok);
                        gen_counts[i]++;
                        total_gen++;
                        next_tok[i] = tok;
                        for (const auto & st : stops) {
                            if (!st.empty() && outputs[i].size() >= st.size() &&
                                outputs[i].compare(outputs[i].size() - st.size(), st.size(), st) == 0) {
                                outputs[i].resize(outputs[i].size() - st.size());
                                finished = true;
                                break;
                            }
                        }
                    }
                    if (finished) {
                        active[i] = false;
                        if (stream_events) {
                            std::cout << json({
                                {"event", "branch_done"},
                                {"seq", seqs[i]},
                                {"text", outputs[i]},
                                {"tokens", gen_counts[i]},
                                {"elapsed_s", ms_since(t_dec) / 1000.0},
                            }).dump() << "\n" << std::flush;
                        }
                    }
                }
            }
            // Emit any remaining branches that hit max_tokens without EOG
            if (stream_events) {
                for (int i = 0; i < B; ++i) {
                    if (active[i]) {
                        active[i] = false;
                        std::cout << json({
                            {"event", "branch_done"},
                            {"seq", seqs[i]},
                            {"text", outputs[i]},
                            {"tokens", gen_counts[i]},
                            {"elapsed_s", ms_since(t_dec) / 1000.0},
                        }).dump() << "\n" << std::flush;
                    }
                }
            }

            double dec_s = ms_since(t_dec) / 1000.0;
            llama_batch_free(dbatch);
            for (int i = 0; i < B; ++i) llama_sampler_free(samplers[i]);

            json out_map = json::object();
            json tok_map = json::object();
            int n_canceled = 0;
            for (int i = 0; i < B; ++i) {
                out_map[std::to_string(seqs[i])] = outputs[i];
                tok_map[std::to_string(seqs[i])] = gen_counts[i];
                if (canceled[i]) n_canceled++;
            }
            resp = {
                {"ok", ok},
                {"event", "batch_done"},
                {"ext_ms", ext_ms},
                {"dec_s", dec_s},
                {"total_gen", total_gen},
                {"agg_tps", dec_s > 0 ? total_gen / dec_s : 0.0},
                {"canceled_count", n_canceled},
                {"outputs", out_map},
                {"tokens", tok_map},
            };
        } else if (op == "cancel" || op == "cancel_all") {
            // Late fire-and-forget cancel signal after batch already finished: ignore without replying
            continue;
        } else if (op == "quit") {
            std::cout << json({{"ok", true}}).dump() << "\n" << std::flush;
            break;
        } else {
            resp = {{"ok", false}, {"error", "unknown op: " + op}};
        }
        std::cout << resp.dump() << "\n" << std::flush;
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
