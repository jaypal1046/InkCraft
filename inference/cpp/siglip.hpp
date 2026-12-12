#pragma once

#include "fetch.hpp"
#include "json.hpp"
#include "npz.hpp"
#include "ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace inkcraft {

class SiglipTokenizer {
    struct AddedToken {
        std::string content;
        int32_t id = 0;
    };

    std::unordered_map<std::string, int32_t> vocab;
    // Key: (uint64_t(id_a) << 32) | uint32_t(id_b) -> {rank, merged_id}
    std::unordered_map<uint64_t, std::pair<int32_t, int32_t>> merges;
    std::vector<AddedToken> added_tokens;
    std::array<bool, 256> added_start{};
    int32_t byte_ids[256]{};
    int32_t pad_id = 0;
    int32_t eos_id = 1;
    int32_t unk_id = 3;
    int max_length = 64;
    bool byte_fallback = true;

    static std::string to_lower_utf8(const std::string& in) {
        std::string out;
        out.reserve(in.size());
        size_t i = 0;
        while (i < in.size()) {
            unsigned char b0 = static_cast<unsigned char>(in[i]);
            if (b0 < 0x80u) {
                if (b0 >= 'A' && b0 <= 'Z') out.push_back(static_cast<char>(b0 + ('a' - 'A')));
                else out.push_back(static_cast<char>(b0));
                ++i;
            } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < in.size()) {
                unsigned char b1 = static_cast<unsigned char>(in[i + 1]);
                uint32_t cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
                if (cp >= 0xC0u && cp <= 0xDEu && cp != 0xD7u) cp += 0x20u;
                out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                i += 2;
            } else {
                size_t clen = ((b0 & 0xF0u) == 0xE0u) ? 3 : (((b0 & 0xF8u) == 0xF0u) ? 4 : 1);
                size_t take = std::min(clen, in.size() - i);
                out.append(in, i, take);
                i += take;
            }
        }
        return out;
    }

    static std::string replace_space_metaspace(const std::string& in) {
        std::string out;
        out.reserve(in.size() + 16);
        for (char c : in) {
            if (c == ' ') out.append("\xE2\x96\x81");
            else out.push_back(c);
        }
        return out;
    }

    static uint64_t pair_key(int32_t a, int32_t b) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(b));
    }

    void bpe_encode_segment(const std::string& norm_seg, std::vector<int32_t>& out_ids) const {
        if (norm_seg.empty()) return;
        std::vector<int32_t> ids;
        ids.reserve(norm_seg.size());

        size_t i = 0;
        while (i < norm_seg.size()) {
            unsigned char b0 = static_cast<unsigned char>(norm_seg[i]);
            size_t clen = 1;
            if ((b0 & 0x80u) == 0) clen = 1;
            else if ((b0 & 0xE0u) == 0xC0u) clen = 2;
            else if ((b0 & 0xF0u) == 0xE0u) clen = 3;
            else if ((b0 & 0xF8u) == 0xF0u) clen = 4;
            clen = std::min(clen, norm_seg.size() - i);

            std::string ch(norm_seg, i, clen);
            auto it = vocab.find(ch);
            if (it != vocab.end()) {
                ids.push_back(it->second);
            } else if (byte_fallback) {
                for (size_t k = 0; k < clen; ++k) {
                    int32_t bid = byte_ids[static_cast<unsigned char>(ch[k])];
                    ids.push_back((bid >= 0) ? bid : unk_id);
                }
            } else {
                ids.push_back(unk_id);
            }
            i += clen;
        }

        while (ids.size() >= 2) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            int32_t best_merged = -1;
            int32_t best_a = -1, best_b = -1;
            for (size_t j = 0; j + 1 < ids.size(); ++j) {
                auto it = merges.find(pair_key(ids[j], ids[j + 1]));
                if (it != merges.end() && it->second.first < best_rank) {
                    best_rank = it->second.first;
                    best_merged = it->second.second;
                    best_a = ids[j];
                    best_b = ids[j + 1];
                }
            }
            if (best_merged < 0) break;

            std::vector<int32_t> next_ids;
            next_ids.reserve(ids.size());
            size_t j = 0;
            while (j < ids.size()) {
                if (j + 1 < ids.size() && ids[j] == best_a && ids[j + 1] == best_b) {
                    next_ids.push_back(best_merged);
                    j += 2;
                } else {
                    next_ids.push_back(ids[j]);
                    ++j;
                }
            }
            ids = std::move(next_ids);
        }

        out_ids.insert(out_ids.end(), ids.begin(), ids.end());
    }

    void finalize_vocab_specials() {
        if (auto it = vocab.find("<unk>"); it != vocab.end()) unk_id = it->second;
        if (auto it = vocab.find("<pad>"); it != vocab.end()) pad_id = it->second;
        if (auto it = vocab.find("<eos>"); it != vocab.end()) eos_id = it->second;
        for (int b = 0; b < 256; ++b) {
            char tag[8];
            std::snprintf(tag, sizeof(tag), "<0x%02X>", b);
            auto it = vocab.find(tag);
            if (it != vocab.end()) byte_ids[b] = it->second;
        }
    }

public:
    void init_from_json_str(const std::string& tok_str, int max_len, int32_t cfg_pad, int32_t cfg_eos) {
        max_length = max_len;
        pad_id = cfg_pad;
        eos_id = cfg_eos;
        byte_fallback = true;
        std::fill(std::begin(byte_ids), std::end(byte_ids), -1);
        added_start.fill(false);
        vocab.clear();
        merges.clear();
        added_tokens.clear();

        struct RawMerge {
            std::string a;
            std::string b;
        };
        std::vector<RawMerge> pending_merges;
        bool seen_vocab = false;
        bool seen_merges = false;

        minijson::Parser pr(tok_str);
        pr.expect('{');
        if (pr.next_char() != '}') {
            while (true) {
                std::string top_k = pr.read_string();
                pr.expect(':');
                if (top_k == "padding") {
                    auto p = pr.parse_value();
                    if (p.has("pad_id")) pad_id = p.get("pad_id").as_int(pad_id);
                } else if (top_k == "added_tokens") {
                    auto added = pr.parse_value();
                    if (added.is_array()) {
                        added_tokens.reserve(added.arr.size());
                        for (const auto& t : added.arr) {
                            std::string content = t.get("content").as_string();
                            int32_t id = t.get("id").as_int(-1);
                            if (!content.empty() && id >= 0) {
                                vocab[content] = id;
                                if (content == "<pad>") pad_id = id;
                                if (content == "<eos>") eos_id = id;
                                if (content == "<unk>") unk_id = id;
                                added_start[static_cast<unsigned char>(content[0])] = true;
                                added_tokens.push_back({std::move(content), id});
                            }
                        }
                    }
                } else if (top_k == "model") {
                    pr.expect('{');
                    if (pr.next_char() != '}') {
                        while (true) {
                            std::string mk = pr.read_string();
                            pr.expect(':');
                            if (mk == "byte_fallback") {
                                if (pr.next_char() == 'n') pr.skip_value();
                                else byte_fallback = pr.read_bool();
                            } else if (mk == "vocab") {
                                seen_vocab = true;
                                pr.expect('{');
                                if (vocab.bucket_count() < 262144) vocab.reserve(262144);
                                if (pr.next_char() != '}') {
                                    while (true) {
                                        std::string tok = pr.read_string();
                                        pr.expect(':');
                                        int32_t id = static_cast<int32_t>(pr.read_int64());
                                        vocab.emplace(std::move(tok), id);
                                        char sep = pr.next_char();
                                        if (sep == '}') {
                                            pr.expect('}');
                                            break;
                                        }
                                        pr.expect(',');
                                    }
                                } else {
                                    pr.expect('}');
                                }
                            } else if (mk == "merges") {
                                seen_merges = true;
                                pr.expect('[');
                                pending_merges.reserve(600000);
                                if (pr.next_char() != ']') {
                                    while (true) {
                                        char mc = pr.next_char();
                                        if (mc == '[') {
                                            pr.expect('[');
                                            std::string a = pr.read_string();
                                            pr.expect(',');
                                            std::string b = pr.read_string();
                                            while (pr.next_char() == ',') {
                                                pr.expect(',');
                                                pr.skip_value();
                                            }
                                            pr.expect(']');
                                            pending_merges.push_back({std::move(a), std::move(b)});
                                        } else if (mc == '"') {
                                            std::string s = pr.read_string();
                                            size_t sp = s.find(' ');
                                            if (sp != std::string::npos) {
                                                pending_merges.push_back({s.substr(0, sp), s.substr(sp + 1)});
                                            }
                                        } else {
                                            pr.skip_value();
                                        }
                                        char sep = pr.next_char();
                                        if (sep == ']') {
                                            pr.expect(']');
                                            break;
                                        }
                                        pr.expect(',');
                                    }
                                } else {
                                    pr.expect(']');
                                }
                            } else {
                                pr.skip_value();
                            }
                            char msep = pr.next_char();
                            if (msep == '}') {
                                pr.expect('}');
                                break;
                            }
                            pr.expect(',');
                        }
                    } else {
                        pr.expect('}');
                    }
                } else {
                    pr.skip_value();
                }
                char sep = pr.next_char();
                if (sep == '}') {
                    pr.expect('}');
                    break;
                }
                pr.expect(',');
            }
        } else {
            pr.expect('}');
        }

        if (!seen_vocab) throw std::runtime_error("SigLIP tokenizer JSON missing model.vocab");
        if (!seen_merges) throw std::runtime_error("SigLIP tokenizer JSON missing model.merges");

        std::sort(added_tokens.begin(), added_tokens.end(),
                  [](const AddedToken& a, const AddedToken& b) {
                      return a.content.size() > b.content.size();
                  });
        finalize_vocab_specials();

        merges.reserve(pending_merges.size());
        for (size_t r = 0; r < pending_merges.size(); ++r) {
            const auto& m = pending_merges[r];
            auto ia = vocab.find(m.a);
            auto ib = vocab.find(m.b);
            auto im = vocab.find(m.a + m.b);
            if (ia != vocab.end() && ib != vocab.end() && im != vocab.end()) {
                uint64_t key = pair_key(ia->second, ib->second);
                if (merges.find(key) == merges.end()) {
                    merges.emplace(key, std::make_pair(static_cast<int32_t>(r), im->second));
                }
            }
        }
    }

    std::vector<int32_t> encode(const std::string& text) const {
        std::string lower = to_lower_utf8(text);
        std::vector<int32_t> tokens;
        tokens.reserve(static_cast<size_t>(max_length));

        size_t pos = 0;
        size_t seg_start = 0;
        while (pos < lower.size()) {
            unsigned char ch = static_cast<unsigned char>(lower[pos]);
            int matched_idx = -1;
            if (added_start[ch]) {
                for (size_t k = 0; k < added_tokens.size(); ++k) {
                    const std::string& tok = added_tokens[k].content;
                    if (pos + tok.size() <= lower.size() &&
                        lower.compare(pos, tok.size(), tok) == 0) {
                        matched_idx = static_cast<int>(k);
                        break;
                    }
                }
            }
            if (matched_idx >= 0) {
                if (pos > seg_start) {
                    bpe_encode_segment(replace_space_metaspace(lower.substr(seg_start, pos - seg_start)), tokens);
                }
                tokens.push_back(added_tokens[static_cast<size_t>(matched_idx)].id);
                pos += added_tokens[static_cast<size_t>(matched_idx)].content.size();
                seg_start = pos;
            } else {
                ++pos;
            }
        }
        if (pos > seg_start) {
            bpe_encode_segment(replace_space_metaspace(lower.substr(seg_start, pos - seg_start)), tokens);
        }

        if (static_cast<int>(tokens.size()) >= max_length) {
            tokens.resize(static_cast<size_t>(max_length - 1));
        }
        tokens.push_back(eos_id);
        while (static_cast<int>(tokens.size()) < max_length) {
            tokens.push_back(pad_id);
        }
        return tokens;
    }
};

class SiglipTextEncoder {
    struct Layer {
        std::vector<float> ln1_w, ln1_b;
        Weight q_w, k_w, v_w, out_w;
        std::vector<float> q_b, k_b, v_b, out_b;
        std::vector<float> ln2_w, ln2_b;
        Weight fc1_w, fc2_w;
        std::vector<float> fc1_b, fc2_b;
    };

    int D = 1152;
    int I = 4304;
    int H = 16;
    int hd = 72;
    int T = 64;
    int n_layer = 27;
    int proj_size = 1152;
    float eps = 1e-6f;

    SiglipTokenizer tokenizer;
    std::vector<int32_t> remap;
    Weight tok_emb, pos_emb, head_w;
    std::vector<float> final_ln_w, final_ln_b, head_b;
    std::vector<Layer> layers;

    static void layer_norm_rows(const float* x, const float* w, const float* b, float* out, int rows, int dim, float eps_val) {
        for (int t = 0; t < rows; ++t) {
            const float* xr = x + static_cast<size_t>(t) * dim;
            float* orow = out + static_cast<size_t>(t) * dim;
            float sum = 0.0f;
            for (int d = 0; d < dim; ++d) sum += xr[d];
            float mean = sum / static_cast<float>(dim);
            float var_sum = 0.0f;
            for (int d = 0; d < dim; ++d) {
                float diff = xr[d] - mean;
                var_sum += diff * diff;
            }
            float inv = 1.0f / std::sqrt(var_sum / static_cast<float>(dim) + eps_val);
            for (int d = 0; d < dim; ++d) {
                orow[d] = (xr[d] - mean) * inv * w[d] + b[d];
            }
        }
    }

    static void gelu_tanh_inplace(float* x, size_t n) {
        global_pool().parallel_for(0, static_cast<int>(n), 16384, [x](int a, int b) {
            constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
            for (int i = a; i < b; ++i) {
                float v = x[i];
                float c = SQRT_2_OVER_PI * (v + 0.044715f * v * v * v);
                x[i] = 0.5f * v * (1.0f + std::tanh(c));
            }
        });
    }

    static const npz::Array& find_arr(const std::map<std::string, npz::Array>& z, const std::string& key) {
        auto it = z.find(key);
        if (it != z.end()) return it->second;
        auto it2 = z.find("text_model." + key);
        if (it2 != z.end()) return it2->second;
        throw std::runtime_error("Missing SigLIP tensor: " + key);
    }

    static Weight load_siglip_w(const std::map<std::string, npz::Array>& z, const std::string& key) {
        if (z.count(key)) return Weight::from_npz(z, key);
        if (z.count("text_model." + key)) return Weight::from_npz(z, "text_model." + key);
        throw std::runtime_error("Missing SigLIP weight: " + key);
    }

public:
    explicit SiglipTextEncoder(const std::string& npz_path = "siglip-text.npz") {
        std::string resolved = fetch_util::resolve_model_path(npz_path, "siglip-text.npz");
        auto z = npz::load_npz(resolved);

        auto meta_strs = z.at("meta").as_strings();
        auto meta_root = minijson::parse(meta_strs.at(0));

        const auto& cfg = meta_root.get("config");
        D = cfg.has("hidden_size") ? cfg.get("hidden_size").as_int(1152) : 1152;
        I = cfg.has("intermediate_size") ? cfg.get("intermediate_size").as_int(4304) : 4304;
        H = cfg.has("num_attention_heads") ? cfg.get("num_attention_heads").as_int(16) : 16;
        T = cfg.has("max_position_embeddings") ? cfg.get("max_position_embeddings").as_int(64) : 64;
        n_layer = cfg.has("num_hidden_layers") ? cfg.get("num_hidden_layers").as_int(27) : 27;
        proj_size = cfg.has("projection_size") ? cfg.get("projection_size").as_int(D) : D;
        eps = static_cast<float>(cfg.has("layer_norm_eps") ? cfg.get("layer_norm_eps").as_double(1e-6) : 1e-6);
        hd = D / H;

        int32_t cfg_pad = cfg.has("pad_token_id") ? cfg.get("pad_token_id").as_int(0) : 0;
        int32_t cfg_eos = cfg.has("eos_token_id") ? cfg.get("eos_token_id").as_int(1) : 1;
        tokenizer.init_from_json_str(meta_root.get("tokenizer").as_string(), T, cfg_pad, cfg_eos);

        if (z.count("remap")) {
            remap = z.at("remap").as_int32();
        }

        tok_emb = load_siglip_w(z, "embeddings.token_embedding.weight");
        pos_emb = load_siglip_w(z, "embeddings.position_embedding.weight");
        final_ln_w = find_arr(z, "final_layer_norm.weight").as_float32();
        final_ln_b = find_arr(z, "final_layer_norm.bias").as_float32();
        head_w = load_siglip_w(z, "head.weight");
        head_b = find_arr(z, "head.bias").as_float32();

        layers.resize(static_cast<size_t>(n_layer));
        for (int i = 0; i < n_layer; ++i) {
            std::string p = "encoder.layers." + std::to_string(i) + ".";
            Layer& L = layers[static_cast<size_t>(i)];
            L.ln1_w = find_arr(z, p + "layer_norm1.weight").as_float32();
            L.ln1_b = find_arr(z, p + "layer_norm1.bias").as_float32();
            L.q_w = load_siglip_w(z, p + "self_attn.q_proj.weight");
            L.q_b = find_arr(z, p + "self_attn.q_proj.bias").as_float32();
            L.k_w = load_siglip_w(z, p + "self_attn.k_proj.weight");
            L.k_b = find_arr(z, p + "self_attn.k_proj.bias").as_float32();
            L.v_w = load_siglip_w(z, p + "self_attn.v_proj.weight");
            L.v_b = find_arr(z, p + "self_attn.v_proj.bias").as_float32();
            L.out_w = load_siglip_w(z, p + "self_attn.out_proj.weight");
            L.out_b = find_arr(z, p + "self_attn.out_proj.bias").as_float32();
            L.ln2_w = find_arr(z, p + "layer_norm2.weight").as_float32();
            L.ln2_b = find_arr(z, p + "layer_norm2.bias").as_float32();
            L.fc1_w = load_siglip_w(z, p + "mlp.fc1.weight");
            L.fc1_b = find_arr(z, p + "mlp.fc1.bias").as_float32();
            L.fc2_w = load_siglip_w(z, p + "mlp.fc2.weight");
            L.fc2_b = find_arr(z, p + "mlp.fc2.bias").as_float32();
        }
    }

    int output_dim() const { return proj_size; }

    std::vector<float> encode(const std::string& text) const {
        if (text.empty()) return std::vector<float>(static_cast<size_t>(proj_size), 0.0f);

        std::vector<int32_t> ids = tokenizer.encode(text);
        if (!remap.empty()) {
            for (int32_t& id : ids) {
                if (id >= 0 && static_cast<size_t>(id) < remap.size()) {
                    id = remap[static_cast<size_t>(id)];
                }
            }
        }

        std::vector<float> hidden(static_cast<size_t>(T) * D);
        std::vector<float> pos_row(static_cast<size_t>(D));
        for (int t = 0; t < T; ++t) {
            float* dst = hidden.data() + static_cast<size_t>(t) * D;
            tok_emb.copy_row(ids[static_cast<size_t>(t)], dst);
            pos_emb.copy_row(t, pos_row.data());
            for (int d = 0; d < D; ++d) dst[d] += pos_row[static_cast<size_t>(d)];
        }

        std::vector<float> norm(static_cast<size_t>(T) * D);
        std::vector<float> Q(static_cast<size_t>(T) * D);
        std::vector<float> K(static_cast<size_t>(T) * D);
        std::vector<float> V(static_cast<size_t>(T) * D);
        std::vector<float> attn_concat(static_cast<size_t>(T) * D);
        std::vector<float> proj(static_cast<size_t>(T) * D);
        std::vector<float> mlp_mid(static_cast<size_t>(T) * I);

        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

        for (int l = 0; l < n_layer; ++l) {
            const Layer& L = layers[static_cast<size_t>(l)];

            // Self-attention
            layer_norm_rows(hidden.data(), L.ln1_w.data(), L.ln1_b.data(), norm.data(), T, D, eps);
            linear_batch(L.q_w, L.q_b.data(), norm.data(), T, Q.data());
            linear_batch(L.k_w, L.k_b.data(), norm.data(), T, K.data());
            linear_batch(L.v_w, L.v_b.data(), norm.data(), T, V.data());

            global_pool().parallel_for(0, H, 1, [&](int h0, int h1) {
                std::vector<float> scores(static_cast<size_t>(T));
                for (int h = h0; h < h1; ++h) {
                    const int hoff = h * hd;
                    for (int qt = 0; qt < T; ++qt) {
                        const float* qh = Q.data() + static_cast<size_t>(qt) * D + hoff;
                        float max_s = -std::numeric_limits<float>::infinity();
                        for (int kt = 0; kt < T; ++kt) {
                            const float* kh = K.data() + static_cast<size_t>(kt) * D + hoff;
                            float s = dot_f32(qh, kh, hd) * attn_scale;
                            scores[static_cast<size_t>(kt)] = s;
                            if (s > max_s) max_s = s;
                        }
                        float sum_e = 0.0f;
                        for (int kt = 0; kt < T; ++kt) {
                            float e = std::exp(scores[static_cast<size_t>(kt)] - max_s);
                            scores[static_cast<size_t>(kt)] = e;
                            sum_e += e;
                        }
                        float inv_e = 1.0f / sum_e;
                        float* oh = attn_concat.data() + static_cast<size_t>(qt) * D + hoff;
                        std::fill(oh, oh + hd, 0.0f);
                        for (int kt = 0; kt < T; ++kt) {
                            float w = scores[static_cast<size_t>(kt)] * inv_e;
                            const float* vh = V.data() + static_cast<size_t>(kt) * D + hoff;
                            for (int d = 0; d < hd; ++d) oh[d] += w * vh[d];
                        }
                    }
                }
            });

            linear_batch(L.out_w, L.out_b.data(), attn_concat.data(), T, proj.data());
            for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += proj[i];

            // MLP
            layer_norm_rows(hidden.data(), L.ln2_w.data(), L.ln2_b.data(), norm.data(), T, D, eps);
            linear_batch(L.fc1_w, L.fc1_b.data(), norm.data(), T, mlp_mid.data());
            gelu_tanh_inplace(mlp_mid.data(), mlp_mid.size());
            linear_batch(L.fc2_w, L.fc2_b.data(), mlp_mid.data(), T, proj.data());
            for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += proj[i];
        }

        // Pool last token (index T - 1), apply final_layer_norm -> head -> L2 norm
        std::vector<float> pooled_in(static_cast<size_t>(D));
        layer_norm_rows(hidden.data() + static_cast<size_t>(T - 1) * D,
                        final_ln_w.data(), final_ln_b.data(), pooled_in.data(), 1, D, eps);

        std::vector<float> out(static_cast<size_t>(proj_size));
        matvec(head_w, pooled_in.data(), out.data());
        float norm_sq = 0.0f;
        for (int d = 0; d < proj_size; ++d) {
            out[static_cast<size_t>(d)] += head_b[static_cast<size_t>(d)];
            norm_sq += out[static_cast<size_t>(d)] * out[static_cast<size_t>(d)];
        }
        float inv_norm = (norm_sq > 0.0f) ? (1.0f / std::sqrt(norm_sq)) : 1.0f;
        for (float& v : out) v *= inv_norm;
        return out;
    }
};

}  // namespace inkcraft
