// Cache inputs to Qwen4's last full-attention block with the frozen trunk.
#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <ostream>
#include <stdexcept>
#include <string_view>
#include <vector>

struct AttentionCapture {
    static constexpr size_t width = 2048;
    static constexpr size_t streams = 4;
    std::vector<ggml_fp16_t> input;
    std::vector<ggml_fp16_t> residual;
    std::vector<float> inject;
    std::vector<float> staging;
    const std::vector<int> * markers = nullptr;
    unsigned tokens = 0;
    bool invalid = false;

    void begin(unsigned length, const std::vector<int> & outputs) {
        tokens = length;
        markers = &outputs;
        input.clear();
        residual.clear();
        inject.clear();
        invalid = false;
    }

    static bool callback(ggml_tensor * tensor, bool ask, void * self) {
        auto & capture = *static_cast<AttentionCapture *>(self);
        return capture.receive(tensor, ask);
    }

    bool receive(ggml_tensor * tensor, bool ask) {
        if (!markers) {
            return !ask;
        }
        const std::string_view name(tensor->name);
        const bool attention_input = name == "Qcur_full-39" && input.empty();
        const bool pre_attention = name == "l_last-38" && residual.empty();
        const bool attention_inject = name == "hc_inject-39" && inject.empty();
        if (ask) {
            return attention_input || pre_attention || attention_inject;
        }
        if (attention_input) {
            const auto * x = tensor->src[1];
            if (!x || x->type != GGML_TYPE_F32 || x->ne[0] != width || x->ne[1] != tokens ||
                !ggml_is_contiguous(x)) {
                invalid = true;
                return false;
            }
            staging.resize(tokens * width);
            ggml_backend_tensor_get(x, staging.data(), 0, staging.size() * sizeof(float));
            input.resize(staging.size());
            ggml_fp32_to_fp16_row(staging.data(), input.data(), input.size());
        } else if (pre_attention) {
            if (tensor->type != GGML_TYPE_F32 || tensor->ne[0] != width ||
                tensor->ne[1] != streams || tensor->ne[2] != tokens || !ggml_is_contiguous(tensor)) {
                invalid = true;
                return false;
            }
            const size_t stride = streams * width;
            staging.resize(stride);
            residual.resize(markers->size() * stride);
            for (size_t i = 0; i < markers->size(); ++i) {
                ggml_backend_tensor_get(tensor, staging.data(), (*markers)[i] * tensor->nb[2],
                                        stride * sizeof(float));
                ggml_fp32_to_fp16_row(staging.data(), residual.data() + i * stride, stride);
            }
        } else if (attention_inject) {
            if (tensor->type != GGML_TYPE_F32 || tensor->ne[0] != streams || tensor->ne[1] != tokens) {
                invalid = true;
                return false;
            }
            inject.resize(markers->size() * streams);
            for (size_t i = 0; i < markers->size(); ++i) {
                ggml_backend_tensor_get(tensor, inject.data() + i * streams,
                                        (*markers)[i] * tensor->nb[1], streams * sizeof(float));
            }
        }
        return true;
    }

    void write(std::ostream & output) {
        if (invalid || !markers || input.size() != tokens * width ||
            residual.size() != markers->size() * streams * width ||
            inject.size() != markers->size() * streams) {
            throw std::runtime_error("incomplete final-attention input capture");
        }
        const uint32_t length = tokens;
        output.write(reinterpret_cast<const char *>(&length), sizeof(length));
        for (int marker : *markers) {
            const uint32_t position = marker;
            output.write(reinterpret_cast<const char *>(&position), sizeof(position));
        }
        output.write(reinterpret_cast<const char *>(input.data()), input.size() * sizeof(input[0]));
        output.write(reinterpret_cast<const char *>(residual.data()), residual.size() * sizeof(residual[0]));
        output.write(reinterpret_cast<const char *>(inject.data()), inject.size() * sizeof(inject[0]));
        markers = nullptr;
    }
};
