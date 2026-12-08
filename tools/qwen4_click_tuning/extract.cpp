// Extract Qwen4's four residual streams immediately before the output mixer.
#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"
#include "attention_capture.hpp"

#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

template <typename T>
T read(std::istream & file) {
    T value;
    if (!file.read(reinterpret_cast<char *>(&value), sizeof(value))) {
        throw std::runtime_error("incomplete request record");
    }
    return value;
}

std::string text(std::istream & file) {
    const uint32_t size = read<uint32_t>(file);
    if (size > 65536) {
        throw std::runtime_error("unexpected prompt string size");
    }
    std::string value(size, '\0');
    if (!file.read(value.data(), value.size())) {
        throw std::runtime_error("incomplete prompt string");
    }
    return value;
}

void tokenize(const llama_vocab * vocabulary, const std::string & text, std::vector<llama_token> & tokens, bool special = false) {
    const auto offset = tokens.size();
    tokens.resize(offset + text.size() + 16);
    const int count = llama_tokenize(vocabulary, text.data(), text.size(), tokens.data() + offset,
                                    tokens.size() - offset, false, special);
    if (count <= 0) {
        throw std::runtime_error("could not tokenize prompt segment");
    }
    tokens.resize(offset + count);
}

int main(int argc, char ** argv) {
    try {
        if (argc < 4 || argc > 6) {
            throw std::runtime_error("usage: extract MODEL INPUT OUTPUT [ADAPTER|base|attention|-] [MAX_REQUESTS]");
        }
        const bool capture = argc < 5 || std::string(argv[4]) == "-";
        const bool capture_attention = !capture && std::string(argv[4]) == "attention";
        const bool adapted = !capture && !capture_attention && std::string(argv[4]) != "base";
        const bool stream = std::string(argv[2]) == "-" && std::string(argv[3]) == "-";
        const unsigned limit = argc == 6 ? std::stoul(argv[5]) : std::numeric_limits<unsigned>::max();
        ggml_backend_load_all();
        llama_backend_init();
        auto model_params = llama_model_default_params();
        const llama_model_tensor_buft_override overrides[] = {
            {"per_layer_token_embd", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}
        };
        model_params.n_gpu_layers = 99;
        model_params.tensor_buft_overrides = overrides;
        auto * model = llama_model_load_from_file(argv[1], model_params);
        if (!model) {
            throw std::runtime_error("could not load Qwen4 model");
        }
        auto options = llama_context_default_params();
        options.n_ctx = 2048;
        options.n_batch = options.n_ctx;
        options.n_ubatch = 1024;
        options.n_seq_max = 1;
        options.kv_unified = true;
        options.n_threads = 4;
        options.n_threads_batch = 4;
        options.pooling_type = LLAMA_POOLING_TYPE_NONE;
        AttentionCapture attention;
        if (capture_attention) {
            options.n_ubatch = options.n_batch;
            options.cb_eval = AttentionCapture::callback;
            options.cb_eval_user_data = &attention;
        }
        auto * context = llama_init_from_model(model, options);
        if (!context) {
            throw std::runtime_error("could not initialize Qwen4 context");
        }
        const int width = llama_model_n_embd_out(model);
        if (width != 8192) {
            throw std::runtime_error("expected four Qwen4 residual streams");
        }
        if (capture) {
            llama_set_embeddings_nextn(context, true, true);
        } else if (adapted) {
            llama_adapter_lora * adapter = llama_adapter_lora_init(model, argv[4]);
            float scale = 1.0f;
            if (!adapter || llama_set_adapters_lora(context, &adapter, 1, &scale) != 0) {
                throw std::runtime_error("could not apply Qwen4 adapter");
            }
        }
        const auto * vocab = llama_model_get_vocab(model);
        std::vector<llama_token> yes, no;
        tokenize(vocab, "是", yes);
        tokenize(vocab, "否", no);
        if (yes.size() != 1 || no.size() != 1 || yes[0] == no[0]) {
            throw std::runtime_error("expected distinct single-token click labels");
        }
        std::ifstream input_file;
        std::ofstream output_file;
        if (!stream) {
            input_file.open(argv[2], std::ios::binary);
            output_file.open(argv[3], std::ios::binary | std::ios::trunc);
        }
        std::istream & file = stream ? std::cin : input_file;
        std::ostream & output = stream ? std::cout : output_file;
        std::ostream & log = stream ? std::cerr : std::cout;
        log << "width=" << width << " yes=" << yes[0] << " no=" << no[0] << std::endl;
        if (!file || !output) {
            throw std::runtime_error("could not open request or feature file");
        }
        if (stream) {
            output.write("QWR1", 4).flush();
        }
        auto batch = llama_batch_init(options.n_batch, 0, 1);
        std::vector<ggml_fp16_t> half(width);
        std::vector<llama_token> tokens;
        std::vector<int> markers;
        unsigned done = 0;
        const auto started = std::chrono::steady_clock::now();
        while (done < limit && file.peek() != EOF) {
            const auto qid = read<uint32_t>(file);
            const auto count = read<uint32_t>(file);
            if (count < 2 || count > 10) {
                throw std::runtime_error("unexpected candidate count");
            }
            tokens.clear();
            markers.clear();
            tokenize(vocab, text(file), tokens, true);
            for (unsigned i = 0; i < count; ++i) {
                tokenize(vocab, text(file), tokens);
                markers.push_back(tokens.size() - 1);
            }
            if (tokens.size() > options.n_batch) {
                if (stream) {
                    const uint32_t rejected = 0;
                    output.write(reinterpret_cast<const char *>(&qid), sizeof(qid));
                    output.write(reinterpret_cast<const char *>(&rejected), sizeof(rejected)).flush();
                    continue;
                }
                throw std::runtime_error("request exceeds context at " + std::to_string(qid));
            }
            if (capture_attention) {
                attention.begin(tokens.size(), markers);
            }
            llama_memory_clear(llama_get_memory(context), false);
            batch.n_tokens = tokens.size();
            unsigned next = 0;
            for (int i = 0; i < batch.n_tokens; ++i) {
                batch.token[i] = tokens[i];
                batch.pos[i] = i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = next < count && i == markers[next];
                next += batch.logits[i] != 0;
            }
            if (llama_decode(context, batch) != 0) {
                throw std::runtime_error("Qwen4 decode failed at " + std::to_string(qid));
            }
            output.write(reinterpret_cast<const char *>(&qid), sizeof(qid));
            output.write(reinterpret_cast<const char *>(&count), sizeof(count));
            if (capture_attention) {
                attention.write(output);
            }
            for (int marker : markers) {
                const float * logits = llama_get_logits_ith(context, marker);
                if (!logits) {
                    throw std::runtime_error("missing logits");
                }
                const float margin = logits[yes[0]] - logits[no[0]];
                if (!std::isfinite(margin)) {
                    throw std::runtime_error("invalid click margin");
                }
                output.write(reinterpret_cast<const char *>(&margin), sizeof(margin));
                if (capture) {
                    const float * residual = llama_get_embeddings_nextn_ith(context, marker);
                    if (!residual) {
                        throw std::runtime_error("missing residual streams");
                    }
                    ggml_fp32_to_fp16_row(residual, half.data(), width);
                    output.write(reinterpret_cast<const char *>(half.data()), width * sizeof(half[0]));
                }
            }
            if (!output) {
                throw std::runtime_error("could not write feature record");
            }
            if (stream) {
                output.flush();
            }
            if (++done % 100 == 0) {
                output.flush();
                log << "requests=" << done << std::endl;
            }
        }
        llama_batch_free(batch);
        llama_free(context);
        llama_model_free(model);
        llama_backend_free();
        const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        log << "completed=" << done << " seconds=" << elapsed << std::endl;
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << std::endl;
        return EXIT_FAILURE;
    }
}
