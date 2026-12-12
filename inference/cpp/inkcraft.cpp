#include "fetch.hpp"
#include "json.hpp"
#include "npz.hpp"
#include "ops.hpp"
#include "siglip.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace inkcraft {

static constexpr int DIRECTIONS[8][2] = {
    {1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}
};
static constexpr int DOWN = 8;
static constexpr int UP = 9;
static constexpr int N_BASE = 10;
static constexpr int N_STYLE = 19;  // 4 technique + 3 shape + 12 color
static constexpr int FORMAT = 3;
static constexpr float EPS = std::numeric_limits<float>::epsilon();
static constexpr double PI = 3.14159265358979323846;

static const char* const V2_COLORS[12] = {
    "#111111", "#ffffff", "#777777", "#d0d0d0",
    "#f5cba7", "#e74c3c", "#3498db", "#f1c40f",
    "#2ecc71", "#8e44ad", "#8d5524", "#e67e22"
};
static constexpr double V2_WIDTHS[4] = {1.2, 2.2, 3.8, 1.0};

struct Point3 {
    double x, y;
    int pen;  // 1 = down, 0 = up
};

struct Point2 {
    double x, y;
};

struct StyledStroke {
    std::vector<Point2> pts;
    int tech = 1;   // 0=thin, 1=med, 2=bold, 3=hatch
    int shape = 0;  // 0=stroke, 1=fill, 2=fill+stroke
    int color = 0;  // 0..11 index into V2_COLORS
};

struct LayerWeights {
    Weight attn_q, attn_kv, attn_proj;
    std::vector<float> attn_q_norm, attn_k_norm;
    Weight cross_q, cross_kv, cross_proj;
    std::vector<float> cross_q_norm, cross_k_norm;
    Weight fc, fc_out;
};

struct Meta {
    int format = 1;
    int vector = 0;
    std::string vectors;
    int n_layer = 0;
    int n_head = 0;
    int bands = 0;
    int block_size = 0;
    bool pen_rotary = false;
    double grid = 0.0125;
    int max_text_length = 0;
    bool text_end = false;
    int max_seq_length = 0;
    double label_drop = 0.0;
    double hint = 0.0;

    static Meta parse(const std::string& json) {
        auto root = minijson::parse(json);
        Meta m;
        if (root.has("format")) m.format = root.get("format").as_int(1);
        if (root.has("vector")) m.vector = root.get("vector").as_int(0);
        if (root.has("vectors")) m.vectors = root.get("vectors").as_string("");
        if (root.has("n_layer")) m.n_layer = root.get("n_layer").as_int(0);
        if (root.has("n_head")) m.n_head = root.get("n_head").as_int(0);
        if (root.has("bands")) m.bands = root.get("bands").as_int(0);
        if (root.has("block_size")) m.block_size = root.get("block_size").as_int(0);
        if (root.has("pen_rotary")) {
            const auto& v = root.get("pen_rotary");
            m.pen_rotary = v.is_bool() ? v.as_bool() : (v.as_int(0) != 0);
        }
        if (root.has("grid")) m.grid = root.get("grid").as_double(0.0125);
        if (root.has("max_text_length")) m.max_text_length = root.get("max_text_length").as_int(0);
        if (root.has("text_end")) {
            const auto& v = root.get("text_end");
            m.text_end = v.is_bool() ? v.as_bool() : (v.as_int(0) != 0);
        }
        if (root.has("max_seq_length")) m.max_seq_length = root.get("max_seq_length").as_int(0);
        if (root.has("label_drop")) m.label_drop = root.get("label_drop").as_double(0.0);
        if (root.has("hint")) m.hint = root.get("hint").as_double(0.0);
        return m;
    }
};

inline void rms_norm(const float* x, float* out, int dim) {
    float ss = 0.0f;
    for (int i = 0; i < dim; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + EPS);
    for (int i = 0; i < dim; ++i) out[i] = x[i] * inv;
}

// Curve smoothing / vectorization helpers (matching inference/pen.py)
inline std::vector<int> corners(const std::vector<Point2>& s, double tol) {
    int n = static_cast<int>(s.size());
    std::vector<uint8_t> keep(n, 0);
    keep[0] = 1;
    keep[n - 1] = 1;
    std::vector<std::pair<int, int>> todo = {{0, n - 1}};
    while (!todo.empty()) {
        auto [i, j] = todo.back();
        todo.pop_back();
        if (j - i < 2) continue;
        double dx = s[j].x - s[i].x;
        double dy = s[j].y - s[i].y;
        double L2 = dx * dx + dy * dy;
        double max_far = -1.0;
        int best_k = 0;
        for (int idx = i + 1; idx < j; ++idx) {
            double px = s[idx].x - s[i].x;
            double py = s[idx].y - s[i].y;
            double t = 0.0;
            if (L2 > 0.0) {
                t = std::clamp((px * dx + py * dy) / L2, 0.0, 1.0);
            }
            double ex = px - t * dx;
            double ey = py - t * dy;
            double dist = std::sqrt(ex * ex + ey * ey);
            if (dist > max_far) {
                max_far = dist;
                best_k = idx - (i + 1);
            }
        }
        if (max_far > tol) {
            int split = i + 1 + best_k;
            keep[split] = 1;
            todo.push_back({i, split});
            todo.push_back({split, j});
        }
    }
    std::vector<int> res;
    for (int i = 0; i < n; ++i) {
        if (keep[i]) res.push_back(i);
    }
    return res;
}

inline std::vector<Point2> chaikin(std::vector<Point2> c, bool closed = false, int times = 4) {
    for (int t = 0; t < times; ++t) {
        if (c.size() < 3) break;
        size_t m = closed ? c.size() : c.size() - 1;
        std::vector<Point2> cut(m * 2);
        for (size_t i = 0; i < m; ++i) {
            const Point2& a = c[i];
            const Point2& b = c[(i + 1) % c.size()];
            cut[2 * i] = {0.75 * a.x + 0.25 * b.x, 0.75 * a.y + 0.25 * b.y};
            cut[2 * i + 1] = {0.25 * a.x + 0.75 * b.x, 0.25 * a.y + 0.75 * b.y};
        }
        if (!closed) {
            cut.front() = c.front();
            cut.back() = c.back();
        }
        c = std::move(cut);
    }
    if (closed && !c.empty()) c.push_back(c.front());
    return c;
}

inline std::vector<double> lengths(const std::vector<Point2>& c) {
    std::vector<double> L(c.size(), 0.0);
    for (size_t i = 1; i < c.size(); ++i) {
        double dx = c[i].x - c[i - 1].x;
        double dy = c[i].y - c[i - 1].y;
        L[i] = L[i - 1] + std::sqrt(dx * dx + dy * dy);
    }
    return L;
}

inline std::vector<Point2> resample(const std::vector<Point2>& c, int n) {
    auto L = lengths(c);
    double total = L.back();
    std::vector<Point2> out(n + 1);
    for (int k = 0; k <= n; ++k) {
        double t = total * static_cast<double>(k) / static_cast<double>(n);
        auto it = std::lower_bound(L.begin() + 1, L.end(), t);
        size_t idx = static_cast<size_t>(it - (L.begin() + 1));
        if (idx > c.size() - 2) idx = c.size() - 2;
        double span = L[idx + 1] - L[idx];
        double f = (span > 0.0) ? std::min(1.0, (t - L[idx]) / span) : 0.0;
        out[k] = {c[idx].x + f * (c[idx + 1].x - c[idx].x),
                  c[idx].y + f * (c[idx + 1].y - c[idx].y)};
    }
    return out;
}

inline bool is_sharp(Point2 a, Point2 b) {
    double na = a.x * a.x + a.y * a.y;
    double nb = b.x * b.x + b.y * b.y;
    return (a.x * b.x + a.y * b.y) <= -0.5 * std::sqrt(na * nb);
}

inline std::vector<Point2> curve(const std::vector<Point2>& s, double grid) {
    std::vector<Point2> u;
    u.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (i == 0 || s[i].x != s[i - 1].x || s[i].y != s[i - 1].y) {
            u.push_back(s[i]);
        }
    }
    if (grid == 0.0 || u.size() < 3) return s;

    auto c_idx = corners(u, grid / 2.0);
    std::vector<Point2> c;
    c.reserve(c_idx.size());
    for (int idx : c_idx) c.push_back(u[idx]);
    int m = static_cast<int>(c.size());

    std::vector<int> cuts = {0};
    for (int i = 0; i < m - 2; ++i) {
        Point2 a = {c[i + 1].x - c[i].x, c[i + 1].y - c[i].y};
        Point2 b = {c[i + 2].x - c[i + 1].x, c[i + 2].y - c[i + 1].y};
        if (is_sharp(a, b)) cuts.push_back(1 + i);
    }
    cuts.push_back(m - 1);

    std::vector<std::vector<Point2>> pieces;
    Point2 gap = {c.back().x - c.front().x, c.back().y - c.front().y};
    if (m > 4 && cuts.size() == 2 && std::sqrt(gap.x * gap.x + gap.y * gap.y) < grid &&
        !is_sharp({c[0].x - c[m - 2].x, c[0].y - c[m - 2].y},
                  {c[1].x - c[0].x, c[1].y - c[0].y})) {
        std::vector<Point2> loop(c.begin(), c.end() - 1);
        pieces.push_back(chaikin(std::move(loop), true));
    } else {
        for (size_t k = 0; k + 1 < cuts.size(); ++k) {
            std::vector<Point2> seg(c.begin() + cuts[k], c.begin() + cuts[k + 1] + 1);
            pieces.push_back(chaikin(std::move(seg), false));
        }
    }

    std::vector<double> ends(pieces.size());
    double acc = 0.0;
    for (size_t i = 0; i < pieces.size(); ++i) {
        acc += lengths(pieces[i]).back();
        ends[i] = acc;
    }
    if (ends.back() == 0.0) return s;

    int target = static_cast<int>(s.size()) - 1;
    std::vector<int> n_pts(pieces.size());
    int prev_f = 0;
    for (size_t i = 0; i < pieces.size(); ++i) {
        int cur_f = static_cast<int>(std::floor(ends[i] / ends.back() * target + 0.5));
        n_pts[i] = std::max(cur_f - prev_f, 1);
        prev_f = cur_f;
    }
    while (std::accumulate(n_pts.begin(), n_pts.end(), 0) > target) {
        auto it = std::max_element(n_pts.begin(), n_pts.end());
        (*it)--;
    }

    std::vector<Point2> out;
    for (size_t i = 0; i < pieces.size(); ++i) {
        auto r = resample(pieces[i], n_pts[i]);
        out.insert(out.end(), r.begin() + (i > 0 ? 1 : 0), r.end());
    }
    return out;
}

inline std::vector<std::pair<int, int>> find_strokes(const std::vector<Point3>& pts) {
    std::vector<std::pair<int, int>> res;
    int n = static_cast<int>(pts.size());
    int start = -1;
    for (int i = 0; i < n; ++i) {
        if (pts[i].pen == 1 && start == -1) start = i;
        else if (pts[i].pen == 0 && start != -1) {
            res.push_back({start, i});
            start = -1;
        }
    }
    if (start != -1) res.push_back({start, n});
    return res;
}

inline void curves(std::vector<Point3>& pts, double grid) {
    for (auto [a, b] : find_strokes(pts)) {
        std::vector<Point2> seg;
        seg.reserve(b - a);
        for (int i = a; i < b; ++i) seg.push_back({pts[i].x, pts[i].y});
        auto sm = curve(seg, grid);
        // Note: sm.size() == b - a
        for (int i = a; i < b && (i - a) < static_cast<int>(sm.size()); ++i) {
            pts[i].x = sm[i - a].x;
            pts[i].y = sm[i - a].y;
        }
    }
}

class InkCraft {
public:
    Meta meta;
    std::vector<std::string> writers;
    int PAD = 0, END = 0, WORD = 0, BOS = 0;
    int style_base = -1;
    int C = 0, H = 0, hd = 0, vocab_size = 0;

    std::vector<std::vector<std::pair<int, int>>> paths;
    std::vector<std::pair<int, int>> deltas;

    // Weights
    Weight tok_emb, writer_emb, pen_pos_proj, head_w;
    Weight ctx_emb, ctx_pos_emb;
    Weight ctx_proj, ctx_slot, hint_proj;
    std::vector<float> resid_scale, x0_scale;
    std::vector<LayerWeights> layers;

    // Precomputed rotary/pos freqs
    std::vector<float> cos_table, sin_table;
    std::vector<float> freq, seq_freq, pen_freq;

    std::string model_dir;
    mutable std::string siglip_path = "siglip-text.npz";
    mutable std::mutex siglip_mtx;
    mutable std::shared_ptr<SiglipTextEncoder> siglip_encoder;
    mutable std::unordered_map<std::string, std::vector<float>> vec_cache;

    void set_siglip_path(const std::string& p) const {
        if (!p.empty()) siglip_path = p;
    }

    const std::vector<float>& encode_text_vector(const std::string& text) const {
        std::lock_guard<std::mutex> lk(siglip_mtx);
        auto it = vec_cache.find(text);
        if (it != vec_cache.end()) return it->second;
        if (!siglip_encoder) {
            std::string chosen = siglip_path;
            if (!std::filesystem::exists(chosen) && !model_dir.empty()) {
                auto sibling = (std::filesystem::path(model_dir) / chosen).string();
                if (std::filesystem::exists(sibling)) chosen = sibling;
            }
            siglip_encoder = std::make_shared<SiglipTextEncoder>(chosen);
        }
        if (meta.vector > 0 && siglip_encoder->output_dim() != meta.vector) {
            throw std::runtime_error("Model expects vector width " + std::to_string(meta.vector) +
                                     " but SigLIP outputs " + std::to_string(siglip_encoder->output_dim()));
        }
        auto vec = siglip_encoder->encode(text);
        return vec_cache.emplace(text, std::move(vec)).first->second;
    }

    explicit InkCraft(const std::string& raw_npz_path) {
        std::string npz_path = fetch_util::resolve_model_path(raw_npz_path);
        model_dir = std::filesystem::path(npz_path).parent_path().string();
        auto z = npz::load_npz(npz_path);

        auto meta_strs = z.at("meta").as_strings();
        meta = Meta::parse(meta_strs.at(0));
        if (meta.format > FORMAT) {
            throw std::runtime_error("Model format > supported format");
        }

        writers = z.at("writers").as_strings();
        auto merges_flat = z.at("merges").as_int32();
        size_t n_merges = merges_flat.size() / 3;
        int n = N_BASE + static_cast<int>(n_merges);
        style_base = (meta.format >= 3) ? n : -1;
        int extra = (meta.format >= 3) ? N_STYLE : 0;
        PAD = n + extra;
        END = n + extra + 1;
        WORD = n + extra + 2;
        BOS = n + extra + 3;

        paths.resize(BOS + 1);
        for (int i = 0; i < 8; ++i) {
            paths[i].push_back({DIRECTIONS[i][0], DIRECTIONS[i][1]});
        }
        for (size_t i = 0; i < n_merges; ++i) {
            int a = merges_flat[3 * i];
            int b = merges_flat[3 * i + 1];
            int merged = merges_flat[3 * i + 2];
            paths[merged] = paths[a];
            paths[merged].insert(paths[merged].end(), paths[b].begin(), paths[b].end());
        }
        deltas.resize(BOS + 1, {0, 0});
        for (int i = 0; i <= BOS; ++i) {
            int sx = 0, sy = 0;
            for (auto& p : paths[i]) {
                sx += p.first;
                sy += p.second;
                p = {sx, sy};  // cumsum
            }
            deltas[i] = {sx, sy};
        }

        auto load_w = [&](const std::string& name) -> Weight {
            return Weight::from_npz(z, name);
        };
        auto load_vec = [&](const std::string& name) -> std::vector<float> {
            return Weight::from_npz(z, name).data;
        };

        tok_emb = load_w("tok_emb.weight");
        vocab_size = tok_emb.rows;
        C = tok_emb.cols;
        H = meta.n_head;
        hd = C / H;

        writer_emb = load_w("writer_emb.weight");
        if (meta.bands > 0) pen_pos_proj = load_w("pen_pos_proj.weight");
        head_w = load_w("head.weight");
        resid_scale = z.at("resid_scale").as_float32();
        x0_scale = z.at("x0_scale").as_float32();

        if (meta.vector > 0) {
            ctx_proj = load_w("ctx_proj.weight");
            ctx_slot = load_w("ctx_slot.weight");
            if (z.count("hint_proj.weight")) hint_proj = load_w("hint_proj.weight");
        } else {
            ctx_emb = load_w("ctx_emb.weight");
            ctx_pos_emb = load_w("ctx_pos_emb.weight");
        }

        layers.resize(meta.n_layer);
        for (int i = 0; i < meta.n_layer; ++i) {
            std::string p = "blocks." + std::to_string(i) + ".";
            layers[i].attn_q = load_w(p + "attn.q.weight");
            layers[i].attn_kv = load_w(p + "attn.kv.weight");
            layers[i].attn_proj = load_w(p + "attn.proj.weight");
            layers[i].attn_q_norm = load_vec(p + "attn.q_norm.weight");
            layers[i].attn_k_norm = load_vec(p + "attn.k_norm.weight");
            layers[i].cross_q = load_w(p + "cross_attn.q.weight");
            layers[i].cross_kv = load_w(p + "cross_attn.kv.weight");
            layers[i].cross_proj = load_w(p + "cross_attn.proj.weight");
            layers[i].cross_q_norm = load_vec(p + "cross_attn.q_norm.weight");
            layers[i].cross_k_norm = load_vec(p + "cross_attn.k_norm.weight");
            layers[i].fc = load_w(p + "fc.weight");
            layers[i].fc_out = load_w(p + "fc_out.weight");
        }

        // Precompute rotary & pen_pos tables
        int half_hd = hd / 2;
        cos_table.resize(static_cast<size_t>(meta.block_size) * half_hd);
        sin_table.resize(static_cast<size_t>(meta.block_size) * half_hd);
        for (int t = 0; t < meta.block_size; ++t) {
            for (int k = 0; k < half_hd; ++k) {
                double inv_freq = std::pow(10000.0, -static_cast<double>(2 * k) / static_cast<double>(hd));
                double ang = static_cast<double>(t) * inv_freq;
                cos_table[static_cast<size_t>(t) * half_hd + k] = static_cast<float>(std::cos(ang));
                sin_table[static_cast<size_t>(t) * half_hd + k] = static_cast<float>(std::sin(ang));
            }
        }

        freq.resize(meta.bands);
        for (int b = 0; b < meta.bands; ++b) {
            freq[b] = static_cast<float>(PI / std::pow(2.0, b + 1));
        }
        int n_seq = hd / 4;
        int m_pen = (half_hd - n_seq) / 2;
        seq_freq.resize(n_seq);
        for (int i = 0; i < n_seq; ++i) {
            seq_freq[i] = static_cast<float>(std::pow(10000.0, -static_cast<double>(i) / static_cast<double>(n_seq)));
        }
        pen_freq.resize(m_pen);
        for (int i = 0; i < m_pen; ++i) {
            pen_freq[i] = static_cast<float>(2.0 * PI / (4.0 * std::pow(128.0, static_cast<double>(i) / std::max(m_pen - 1, 1))));
        }
    }

    int writer_index(const std::string& name) const {
        for (size_t i = 0; i < writers.size(); ++i) {
            if (writers[i] == name) return static_cast<int>(i);
        }
        throw std::runtime_error("Unknown writer/source: '" + name + "'");
    }

    void attend(const float* q, const float* K, const float* V, int T_kv, int kv_stride, float* out, float* scores) const {
        float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        for (int h = 0; h < H; ++h) {
            const float* qh = q + h * hd;
            const float* Kh = K + static_cast<size_t>(h) * kv_stride * hd;
            const float* Vh = V + static_cast<size_t>(h) * kv_stride * hd;
            float max_s = -std::numeric_limits<float>::infinity();
            for (int t = 0; t < T_kv; ++t) {
                const float* kt = Kh + static_cast<size_t>(t) * hd;
                float s = 0.0f;
                for (int d = 0; d < hd; ++d) s += kt[d] * qh[d];
                s *= scale;
                scores[t] = s;
                if (s > max_s) max_s = s;
            }
            float sum_exp = 0.0f;
            for (int t = 0; t < T_kv; ++t) {
                scores[t] = std::exp(scores[t] - max_s);
                sum_exp += scores[t];
            }
            float inv_sum = 1.0f / sum_exp;
            float* oh = out + h * hd;
            std::fill(oh, oh + hd, 0.0f);
            for (int t = 0; t < T_kv; ++t) {
                float w = scores[t] * inv_sum;
                const float* vt = Vh + static_cast<size_t>(t) * hd;
                for (int d = 0; d < hd; ++d) oh[d] += w * vt[d];
            }
        }
    }

    void apply_rotary(float* q, float* k, int t, int pen_x, int pen_y) const {
        int half_hd = hd / 2;
        const float* cos_p = nullptr;
        const float* sin_p = nullptr;
        std::vector<float> dyn_cos, dyn_sin;
        if (!meta.pen_rotary) {
            cos_p = cos_table.data() + static_cast<size_t>(t) * half_hd;
            sin_p = sin_table.data() + static_cast<size_t>(t) * half_hd;
        } else {
            dyn_cos.resize(half_hd);
            dyn_sin.resize(half_hd);
            int idx = 0;
            for (float sf : seq_freq) {
                float ang = static_cast<float>(t) * sf;
                dyn_cos[idx] = std::cos(ang);
                dyn_sin[idx] = std::sin(ang);
                idx++;
            }
            for (float pf : pen_freq) {
                float ang = static_cast<float>(pen_x) * pf;
                dyn_cos[idx] = std::cos(ang);
                dyn_sin[idx] = std::sin(ang);
                idx++;
            }
            for (float pf : pen_freq) {
                float ang = static_cast<float>(pen_y) * pf;
                dyn_cos[idx] = std::cos(ang);
                dyn_sin[idx] = std::sin(ang);
                idx++;
            }
            cos_p = dyn_cos.data();
            sin_p = dyn_sin.data();
        }
        for (int h = 0; h < H; ++h) {
            float* qh = q + h * hd;
            float* kh = k + h * hd;
            for (int d = 0; d < half_hd; ++d) {
                float c = cos_p[d], s = sin_p[d];
                float q0 = qh[d], q1 = qh[d + half_hd];
                qh[d] = q0 * c + q1 * s;
                qh[d + half_hd] = q1 * c - q0 * s;
                float k0 = kh[d], k1 = kh[d + half_hd];
                kh[d] = k0 * c + k1 * s;
                kh[d + half_hd] = k1 * c - k0 * s;
            }
        }
    }

    std::pair<std::vector<int>, bool> raw(
        const std::string& text,
        const float* writer_vec,
        const std::vector<int>& prefix = {},
        double temperature = 0.0,
        int top_k = 0,
        std::mt19937* rng = nullptr,
        double guidance = -1.0,
        double ink = -1.0,
        int strokes_hint = -1,
        const std::vector<float>* external_text_vec = nullptr
    ) const {
        if (guidance < 0.0) guidance = (meta.label_drop > 0.0) ? 2.0 : 1.0;
        if (guidance != 1.0 && meta.label_drop == 0.0) {
            throw std::runtime_error("guidance != 1 requires a model trained with label_drop");
        }
        const std::vector<float>* resolved_text_vec = external_text_vec;
        if (meta.vector > 0 && !text.empty() && resolved_text_vec == nullptr) {
            resolved_text_vec = &encode_text_vector(text);
        }

        // Hints
        std::vector<std::pair<int, int>> hints;
        if (meta.hint > 0.0) {
            int asked[2] = {
                (ink >= 0.0) ? std::clamp(static_cast<int>(std::llround(2.0 * ink)), 0, 99) : -1,
                (strokes_hint >= 0) ? std::clamp(strokes_hint, 0, 99) : -1
            };
            int k = 0;
            for (int a : asked) {
                if (a < 0) {
                    k += 2;
                    continue;
                }
                hints.push_back({meta.max_text_length + static_cast<int>(meta.text_end) - 4 + k, 258 + 10 * k + (a / 10)});
                k++;
                hints.push_back({meta.max_text_length + static_cast<int>(meta.text_end) - 4 + k, 258 + 10 * k + (a % 10)});
                k++;
            }
        }

        struct CrossLayer {
            int T_c;
            std::vector<float> K;  // H * T_c * hd
            std::vector<float> V;  // H * T_c * hd
        };

        auto build_context = [&](const std::string& txt, bool use_ext_vec) -> std::vector<CrossLayer> {
            std::vector<float> c_rows;
            int T_c = 0;
            std::vector<float> v_rms(C);
            rms_norm(writer_vec, v_rms.data(), C);
            c_rows.insert(c_rows.end(), v_rms.begin(), v_rms.end());
            T_c += 1;

            if (meta.vector > 0) {
                if (use_ext_vec && resolved_text_vec && !resolved_text_vec->empty()) {
                    bool any_nonzero = false;
                    for (float v : *resolved_text_vec) {
                        if (v != 0.0f) {
                            any_nonzero = true;
                            break;
                        }
                    }
                    if (any_nonzero) {
                        std::vector<float> proj(ctx_proj.rows);
                        matvec(ctx_proj, resolved_text_vec->data(), proj.data());
                        std::vector<float> slot_bias(ctx_slot.cols);
                        ctx_slot.copy_row(0, slot_bias.data());
                        for (int i = 0; i < ctx_proj.rows; ++i) proj[i] += slot_bias[static_cast<size_t>(i)];
                        for (int slot = 0; slot < 4; ++slot) {
                            std::vector<float> r(C);
                            rms_norm(proj.data() + slot * C, r.data(), C);
                            c_rows.insert(c_rows.end(), r.begin(), r.end());
                            T_c++;
                        }
                    }
                }
                if (!hints.empty()) {
                    std::vector<float> flags(40, 0.0f);
                    for (auto [_, idx] : hints) flags[idx - 258] = 1.0f;
                    std::vector<float> hp(C), r(C);
                    matvec(hint_proj, flags.data(), hp.data());
                    rms_norm(hp.data(), r.data(), C);
                    c_rows.insert(c_rows.end(), r.begin(), r.end());
                    T_c++;
                }
            } else {
                int max_len = meta.max_text_length - 4 * (meta.hint > 0.0 ? 1 : 0);
                int txt_len = std::min(static_cast<int>(txt.size()), max_len);
                std::vector<int> ids;
                ids.reserve(txt_len + (meta.text_end ? 1 : 0) + hints.size());
                std::vector<int> at;
                at.reserve(ids.capacity());
                for (int i = 0; i < txt_len; ++i) {
                    ids.push_back(static_cast<uint8_t>(txt[i]) + 1);
                    at.push_back(i);
                }
                if (meta.text_end) {
                    ids.push_back(257);
                    at.push_back(txt_len);
                }
                for (auto [pos, id] : hints) {
                    at.push_back(pos);
                    ids.push_back(id);
                }
                std::vector<float> ce(C), pe(C), sum(C), r(C);
                for (size_t i = 0; i < ids.size(); ++i) {
                    ctx_emb.copy_row(ids[i], ce.data());
                    ctx_pos_emb.copy_row(at[i], pe.data());
                    for (int d = 0; d < C; ++d) sum[d] = ce[d] + pe[d];
                    rms_norm(sum.data(), r.data(), C);
                    c_rows.insert(c_rows.end(), r.begin(), r.end());
                    T_c++;
                }
            }

            std::vector<CrossLayer> out(meta.n_layer);
            std::vector<float> kv(2 * C);
            std::vector<float> k_head(hd);
            for (int l = 0; l < meta.n_layer; ++l) {
                out[l].T_c = T_c;
                out[l].K.resize(static_cast<size_t>(H) * T_c * hd);
                out[l].V.resize(static_cast<size_t>(H) * T_c * hd);
                for (int tc = 0; tc < T_c; ++tc) {
                    matvec(layers[l].cross_kv, c_rows.data() + static_cast<size_t>(tc) * C, kv.data());
                    for (int h = 0; h < H; ++h) {
                        rms_norm(kv.data() + h * hd, k_head.data(), hd);
                        float* k_dst = out[l].K.data() + (static_cast<size_t>(h) * T_c + tc) * hd;
                        float* v_dst = out[l].V.data() + (static_cast<size_t>(h) * T_c + tc) * hd;
                        for (int d = 0; d < hd; ++d) {
                            k_dst[d] = k_head[d] * layers[l].cross_k_norm[d];
                            v_dst[d] = kv[C + h * hd + d];
                        }
                    }
                }
            }
            return out;
        };

        std::vector<std::vector<CrossLayer>> cross;
        cross.push_back(build_context(text, true));
        if (guidance != 1.0) {
            cross.push_back(build_context("", false));
        }
        int S = static_cast<int>(cross.size());
        int n = std::min(meta.max_seq_length, meta.block_size);

        std::vector<int> seq = {BOS};
        seq.insert(seq.end(), prefix.begin(), prefix.end());

        // Self-attention KV cache: [n_layer][S][H][n][hd]
        size_t kv_layer_stride = static_cast<size_t>(S) * H * n * hd;
        size_t kv_s_stride = static_cast<size_t>(H) * n * hd;
        std::vector<float> K_cache(static_cast<size_t>(meta.n_layer) * kv_layer_stride, 0.0f);
        std::vector<float> V_cache(static_cast<size_t>(meta.n_layer) * kv_layer_stride, 0.0f);

        int pen_x = 0, pen_y = 0;
        std::vector<float> x0(C), x(S * C), a(C), q(C), k(C), kv(2 * C), attn_out(C), proj_out(C);
        std::vector<float> fc_buf(layers[0].fc.rows);
        std::vector<float> pos_feats(4 * meta.bands);
        std::vector<float> scores_buf(static_cast<size_t>(std::max(n, 64)));
        std::vector<float> logits(S * vocab_size);
        std::vector<float> mixed(vocab_size);

        for (int t = 0; t < n - 1; ++t) {
            int tok = seq[t];
            pen_x += deltas[tok].first;
            pen_y += deltas[tok].second;

            // x0 = rms(tok_emb[tok] + pen_pos_proj @ [sin, cos])
            tok_emb.copy_row(tok, x0.data());
            if (meta.bands > 0) {
                for (int b = 0; b < meta.bands; ++b) {
                    pos_feats[b] = std::sin(static_cast<float>(pen_x) * freq[b]);
                    pos_feats[meta.bands + b] = std::cos(static_cast<float>(pen_x) * freq[b]);
                    pos_feats[2 * meta.bands + b] = std::sin(static_cast<float>(pen_y) * freq[b]);
                    pos_feats[3 * meta.bands + b] = std::cos(static_cast<float>(pen_y) * freq[b]);
                }
                matvec_add(pen_pos_proj, pos_feats.data(), x0.data());
            }
            rms_norm(x0.data(), x0.data(), C);

            for (int s = 0; s < S; ++s) {
                std::copy(x0.begin(), x0.end(), x.begin() + s * C);
            }

            for (int l = 0; l < meta.n_layer; ++l) {
                const auto& L = layers[l];
                float rs = resid_scale[l];
                float xs = x0_scale[l];

                for (int s = 0; s < S; ++s) {
                    float* xs_ptr = x.data() + s * C;
                    for (int d = 0; d < C; ++d) {
                        xs_ptr[d] = rs * xs_ptr[d] + xs * x0[d];
                    }

                    // Self-attention
                    rms_norm(xs_ptr, a.data(), C);
                    matvec(L.attn_q, a.data(), q.data());
                    matvec(L.attn_kv, a.data(), kv.data());
                    for (int h = 0; h < H; ++h) {
                        rms_norm(q.data() + h * hd, q.data() + h * hd, hd);
                        rms_norm(kv.data() + h * hd, k.data() + h * hd, hd);
                        for (int d = 0; d < hd; ++d) {
                            q[h * hd + d] *= L.attn_q_norm[d];
                            k[h * hd + d] *= L.attn_k_norm[d];
                        }
                    }
                    apply_rotary(q.data(), k.data(), t, pen_x, pen_y);

                    float* Ks = K_cache.data() + l * kv_layer_stride + s * kv_s_stride;
                    float* Vs = V_cache.data() + l * kv_layer_stride + s * kv_s_stride;
                    for (int h = 0; h < H; ++h) {
                        float* kt = Ks + (static_cast<size_t>(h) * n + t) * hd;
                        float* vt = Vs + (static_cast<size_t>(h) * n + t) * hd;
                        std::copy(k.data() + h * hd, k.data() + (h + 1) * hd, kt);
                        std::copy(kv.data() + C + h * hd, kv.data() + C + (h + 1) * hd, vt);
                    }

                    attend(q.data(), Ks, Vs, t + 1, n, attn_out.data(), scores_buf.data());
                    matvec(L.attn_proj, attn_out.data(), proj_out.data());
                    for (int d = 0; d < C; ++d) xs_ptr[d] += proj_out[d];

                    // Cross-attention
                    rms_norm(xs_ptr, a.data(), C);
                    matvec(L.cross_q, a.data(), q.data());
                    for (int h = 0; h < H; ++h) {
                        rms_norm(q.data() + h * hd, q.data() + h * hd, hd);
                        for (int d = 0; d < hd; ++d) {
                            q[h * hd + d] *= L.cross_q_norm[d];
                        }
                    }
                    const auto& cl = cross[s][l];
                    if (static_cast<int>(scores_buf.size()) < cl.T_c) scores_buf.resize(cl.T_c);
                    attend(q.data(), cl.K.data(), cl.V.data(), cl.T_c, cl.T_c, attn_out.data(), scores_buf.data());
                    matvec(L.cross_proj, attn_out.data(), proj_out.data());
                    for (int d = 0; d < C; ++d) xs_ptr[d] += proj_out[d];

                    // MLP (squared ReLU)
                    rms_norm(xs_ptr, a.data(), C);
                    matvec(L.fc, a.data(), fc_buf.data());
                    for (float& fv : fc_buf) fv = (fv > 0.0f) ? (fv * fv) : 0.0f;
                    matvec(L.fc_out, fc_buf.data(), proj_out.data());
                    for (int d = 0; d < C; ++d) xs_ptr[d] += proj_out[d];
                }
            }

            if (t < static_cast<int>(seq.size()) - 1) continue;

            for (int s = 0; s < S; ++s) {
                rms_norm(x.data() + s * C, a.data(), C);
                float* lg = logits.data() + s * vocab_size;
                matvec(head_w, a.data(), lg);
                float max_l = -std::numeric_limits<float>::infinity();
                for (int v = 0; v < vocab_size; ++v) {
                    lg[v] = 15.0f * std::tanh(lg[v] / 15.0f);
                    if (lg[v] > max_l) max_l = lg[v];
                }
                float sum_e = 0.0f;
                for (int v = 0; v < vocab_size; ++v) {
                    sum_e += std::exp(lg[v] - max_l);
                }
                float log_z = max_l + std::log(sum_e);
                for (int v = 0; v < vocab_size; ++v) lg[v] -= log_z;
            }

            if (S == 1) {
                std::copy(logits.begin(), logits.begin() + vocab_size, mixed.begin());
            } else {
                float g = static_cast<float>(guidance);
                for (int v = 0; v < vocab_size; ++v) {
                    mixed[v] = logits[vocab_size + v] + g * (logits[v] - logits[vocab_size + v]);
                }
            }

            int next_tok = 0;
            if (temperature > 0.0) {
                float inv_t = 1.0f / static_cast<float>(temperature);
                for (float& m : mixed) m *= inv_t;
                if (top_k > 0 && top_k < vocab_size) {
                    std::vector<float> tmp = mixed;
                    std::nth_element(tmp.begin(), tmp.end() - top_k, tmp.end());
                    float thresh = *(tmp.end() - top_k);
                    for (float& m : mixed) {
                        if (m < thresh) m = -std::numeric_limits<float>::infinity();
                    }
                }
                float max_m = *std::max_element(mixed.begin(), mixed.end());
                std::vector<double> probs(vocab_size);
                for (int v = 0; v < vocab_size; ++v) {
                    probs[v] = std::exp(static_cast<double>(mixed[v] - max_m));
                }
                std::discrete_distribution<int> dist(probs.begin(), probs.end());
                if (rng) next_tok = dist(*rng);
                else {
                    std::mt19937 local_rng(0);
                    next_tok = dist(local_rng);
                }
            } else {
                next_tok = static_cast<int>(std::max_element(mixed.begin(), mixed.end()) - mixed.begin());
            }
            seq.push_back(next_tok);
            if (next_tok == END) break;
        }

        bool done = (!seq.empty() && seq.back() == END);
        std::vector<int> out(seq.begin() + 1 + prefix.size(), seq.end());
        return {std::move(out), done};
    }

    std::vector<std::vector<int>> tokens(
        const std::string& text,
        const float* writer_vec,
        const std::vector<int>& prefix = {},
        double temperature = 0.0,
        int top_k = 0,
        std::mt19937* rng = nullptr
    ) const {
        auto [new_toks, done] = raw(text, writer_vec, prefix, temperature, top_k, rng, 1.0);
        size_t limit = done ? (new_toks.size() > 0 ? new_toks.size() - 1 : 0) : new_toks.size();
        std::vector<std::vector<int>> words;
        std::vector<int> cur;
        for (size_t i = 0; i < limit; ++i) {
            if (new_toks[i] == WORD) {
                if (!cur.empty()) {
                    words.push_back(std::move(cur));
                    cur.clear();
                }
            } else {
                cur.push_back(new_toks[i]);
            }
        }
        if (!cur.empty()) words.push_back(std::move(cur));
        if (!done && !words.empty()) words.pop_back();
        return words;
    }

    std::vector<Point3> decode(const std::vector<int>& toks) const {
        std::vector<Point3> out;
        int xy_x = 0, xy_y = 0;
        bool down = false;
        for (int t : toks) {
            if (t == DOWN) {
                down = true;
                out.push_back({static_cast<double>(xy_x), static_cast<double>(xy_y), 1});
            } else if (t == UP) {
                if (down) out.push_back({static_cast<double>(xy_x), static_cast<double>(xy_y), 0});
                down = false;
            } else if (t >= 0 && t < static_cast<int>(paths.size()) && !paths[t].empty()) {
                if (down) {
                    for (auto& p : paths[t]) {
                        out.push_back({static_cast<double>(xy_x + p.first), static_cast<double>(xy_y + p.second), 1});
                    }
                }
                xy_x += paths[t].back().first;
                xy_y += paths[t].back().second;
            }
        }
        for (auto& pt : out) {
            pt.x *= meta.grid;
            pt.y *= meta.grid;
        }
        for (auto [a, b] : find_strokes(out)) {
            if (b - a >= 3) {
                std::vector<Point2> orig(b - a);
                for (int i = a; i < b; ++i) orig[i - a] = {out[i].x, out[i].y};
                for (int i = a + 1; i < b - 1; ++i) {
                    out[i].x = (orig[i - a - 1].x + orig[i - a].x + orig[i - a + 1].x) / 3.0;
                    out[i].y = (orig[i - a - 1].y + orig[i - a].y + orig[i - a + 1].y) / 3.0;
                }
            }
        }
        curves(out, meta.grid);
        return out;
    }

    std::vector<std::vector<Point3>> write(
        const std::string& text,
        const float* writer_vec,
        double temperature = 0.0,
        int top_k = 0,
        uint32_t seed = 0,
        int n_at_a_time = 2
    ) const {
        std::mt19937 rng(seed);
        std::istringstream iss(text);
        std::vector<std::string> texts;
        std::string word_s;
        while (iss >> word_s) texts.push_back(word_s);

        std::vector<std::vector<Point3>> words;
        std::vector<std::string> prior;
        std::vector<int> prior_tokens;

        auto join_words = [](const std::vector<std::string>& v) {
            std::string s;
            for (size_t i = 0; i < v.size(); ++i) {
                if (i) s += ' ';
                s += v[i];
            }
            return s;
        };

        for (size_t i = 0; i < texts.size(); i += n_at_a_time) {
            std::vector<std::string> chunk(
                texts.begin() + i,
                texts.begin() + std::min(texts.size(), i + n_at_a_time)
            );
            std::vector<std::string> combined = prior;
            combined.insert(combined.end(), chunk.begin(), chunk.end());
            if (static_cast<int>(join_words(combined).size()) > meta.max_text_length) {
                prior.clear();
                prior_tokens.clear();
                combined = chunk;
            }
            auto toks = tokens(join_words(combined), writer_vec, prior_tokens, temperature, top_k, &rng);
            for (size_t j = toks.size(); j < chunk.size(); ++j) {
                auto single = tokens(chunk[j], writer_vec, {}, temperature, top_k, &rng);
                if (!single.empty()) toks.push_back(std::move(single[0]));
                else toks.push_back({});
            }
            size_t take = std::min(toks.size(), chunk.size());
            for (size_t j = 0; j < take; ++j) words.push_back(decode(toks[j]));
            bool all_nonempty = (take == chunk.size());
            for (size_t j = 0; j < take; ++j) {
                if (toks[j].empty()) all_nonempty = false;
            }
            if (all_nonempty && !chunk.empty()) {
                prior = {chunk.back()};
                prior_tokens = toks[take - 1];
                prior_tokens.push_back(WORD);
                prior_tokens.push_back(WORD);
            } else {
                prior.clear();
                prior_tokens.clear();
            }
        }
        return words;
    }

    std::vector<Point3> draw(
        const std::string& text,
        const float* writer_vec,
        double temperature = 0.6,
        int top_k = 0,
        std::mt19937* rng = nullptr,
        double guidance = -1.0,
        double ink = -1.0,
        int strokes_hint = -1,
        const std::vector<float>* external_text_vec = nullptr
    ) const {
        auto [new_toks, _] = raw(text, writer_vec, {}, temperature, top_k, rng, guidance, ink, strokes_hint, external_text_vec);
        std::vector<int> filtered;
        filtered.reserve(new_toks.size());
        for (int t : new_toks) {
            if (t < PAD) filtered.push_back(t);
        }
        return decode(filtered);
    }

    std::vector<StyledStroke> decode_styled(const std::vector<int>& toks) const {
        std::vector<StyledStroke> strokes_out;
        int xy_x = 0, xy_y = 0;
        bool down = false;
        int cur_tech = 1, cur_shape = 0, cur_color = 0;
        StyledStroke cur;
        for (int t : toks) {
            if (style_base >= 0 && t >= style_base && t < style_base + N_STYLE) {
                int off = t - style_base;
                if (off < 4) cur_tech = off;
                else if (off < 7) cur_shape = off - 4;
                else cur_color = off - 7;
            } else if (t == DOWN) {
                down = true;
                cur = StyledStroke{{Point2{static_cast<double>(xy_x), static_cast<double>(xy_y)}}, cur_tech, cur_shape, cur_color};
            } else if (t == UP) {
                if (down && !cur.pts.empty()) strokes_out.push_back(std::move(cur));
                down = false;
            } else if (t >= 0 && t < static_cast<int>(paths.size()) && !paths[t].empty()) {
                if (down) {
                    for (auto& p : paths[t]) {
                        cur.pts.push_back({static_cast<double>(xy_x + p.first), static_cast<double>(xy_y + p.second)});
                    }
                }
                xy_x += paths[t].back().first;
                xy_y += paths[t].back().second;
            }
        }
        if (down && !cur.pts.empty()) strokes_out.push_back(std::move(cur));

        for (auto& st : strokes_out) {
            for (auto& pt : st.pts) {
                pt.x *= meta.grid;
                pt.y *= meta.grid;
            }
            if (st.pts.size() >= 3) {
                std::vector<Point2> orig = st.pts;
                for (size_t i = 1; i + 1 < st.pts.size(); ++i) {
                    st.pts[i].x = (orig[i - 1].x + orig[i].x + orig[i + 1].x) / 3.0;
                    st.pts[i].y = (orig[i - 1].y + orig[i].y + orig[i + 1].y) / 3.0;
                }
            }
            if (st.shape == 0) {
                st.pts = curve(st.pts, meta.grid);
            }
        }
        return strokes_out;
    }

    std::vector<StyledStroke> draw_styled(
        const std::string& text,
        const float* writer_vec,
        double temperature = 0.6,
        int top_k = 0,
        std::mt19937* rng = nullptr,
        double guidance = -1.0,
        double ink = -1.0,
        int strokes_hint = -1,
        const std::vector<float>* external_text_vec = nullptr
    ) const {
        auto [new_toks, _] = raw(text, writer_vec, {}, temperature, top_k, rng, guidance, ink, strokes_hint, external_text_vec);
        std::vector<int> filtered;
        filtered.reserve(new_toks.size());
        for (int t : new_toks) {
            if (t < PAD) filtered.push_back(t);
        }
        return decode_styled(filtered);
    }
};

inline std::vector<std::vector<Point3>> sheet(
    const std::vector<std::vector<Point3>>& drawings,
    int cols,
    double gap = 0.3
) {
    std::vector<std::vector<Point3>> placed;
    for (size_t k = 0; k < drawings.size(); ++k) {
        const auto& p = drawings[k];
        if (p.empty()) continue;
        double min_x = p[0].x, max_x = p[0].x;
        double min_y = p[0].y, max_y = p[0].y;
        for (const auto& pt : p) {
            min_x = std::min(min_x, pt.x);
            max_x = std::max(max_x, pt.x);
            min_y = std::min(min_y, pt.y);
            max_y = std::max(max_y, pt.y);
        }
        double cx = (min_x + max_x) / 2.0;
        double cy = (min_y + max_y) / 2.0;
        double ox = static_cast<double>(k % cols) * (1.0 + gap);
        double oy = static_cast<double>(k / cols) * (1.0 + gap);
        std::vector<Point3> out = p;
        for (auto& pt : out) {
            pt.x = pt.x - cx + ox;
            pt.y = pt.y - cy + oy;
        }
        placed.push_back(std::move(out));
    }
    return placed;
}

inline std::vector<std::vector<Point3>> layout(
    const std::vector<std::vector<Point3>>& words,
    double line_width = 8.0,
    double line_height = 0.55,
    double space = 0.16
) {
    std::vector<std::vector<Point3>> placed;
    double x = 0.0, y = 0.0;
    for (const auto& w : words) {
        if (w.empty()) continue;
        double min_x = w[0].x, max_x = w[0].x;
        for (const auto& p : w) {
            min_x = std::min(min_x, p.x);
            max_x = std::max(max_x, p.x);
        }
        double width = max_x - min_x;
        if (x > 0.0 && x + width > line_width) {
            x = 0.0;
            y += line_height;
        }
        std::vector<Point3> pw = w;
        for (auto& p : pw) {
            p.x = p.x - min_x + x;
            p.y = p.y + y;
        }
        placed.push_back(std::move(pw));
        x += width + space;
    }
    return placed;
}

inline std::vector<std::vector<StyledStroke>> sheet_styled(
    const std::vector<std::vector<StyledStroke>>& drawings,
    int cols,
    double gap = 0.3
) {
    std::vector<std::vector<StyledStroke>> placed;
    for (size_t k = 0; k < drawings.size(); ++k) {
        const auto& dr = drawings[k];
        if (dr.empty()) continue;
        double min_x = std::numeric_limits<double>::infinity();
        double max_x = -std::numeric_limits<double>::infinity();
        double min_y = std::numeric_limits<double>::infinity();
        double max_y = -std::numeric_limits<double>::infinity();
        bool any = false;
        for (const auto& st : dr) {
            for (const auto& pt : st.pts) {
                min_x = std::min(min_x, pt.x);
                max_x = std::max(max_x, pt.x);
                min_y = std::min(min_y, pt.y);
                max_y = std::max(max_y, pt.y);
                any = true;
            }
        }
        if (!any) continue;
        double cx = (min_x + max_x) / 2.0, cy = (min_y + max_y) / 2.0;
        double ox = static_cast<double>(k % cols) * (1.0 + gap);
        double oy = static_cast<double>(k / cols) * (1.0 + gap);
        auto out = dr;
        for (auto& st : out) {
            for (auto& pt : st.pts) {
                pt.x = pt.x - cx + ox;
                pt.y = pt.y - cy + oy;
            }
        }
        placed.push_back(std::move(out));
    }
    return placed;
}

inline void write_styled_svg(
    const std::vector<std::vector<StyledStroke>>& drawings,
    const std::string& path,
    double scale = 160.0,
    double pad = 0.3
) {
    double min_x = std::numeric_limits<double>::infinity();
    double min_y = std::numeric_limits<double>::infinity();
    double max_x = -std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();
    bool any = false;
    for (const auto& dr : drawings) {
        for (const auto& st : dr) {
            for (const auto& p : st.pts) {
                min_x = std::min(min_x, p.x);
                min_y = std::min(min_y, p.y);
                max_x = std::max(max_x, p.x);
                max_y = std::max(max_y, p.y);
                any = true;
            }
        }
    }
    if (!any) throw std::runtime_error("No strokes generated to write to SVG");

    double lo_x = min_x - pad, lo_y = min_y - pad;
    double hi_x = max_x + pad, hi_y = max_y + pad;
    double W = (hi_x - lo_x) * scale;
    double H = (hi_y - lo_y) * scale;

    std::filesystem::path p_out(path);
    if (p_out.has_parent_path()) {
        std::filesystem::create_directories(p_out.parent_path());
    }
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open SVG output: " + path);
    out << std::fixed << std::setprecision(1);
    out << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 "
        << static_cast<int>(std::llround(W)) << " " << static_cast<int>(std::llround(H))
        << "\" width=\"" << static_cast<int>(std::llround(W))
        << "\" height=\"" << static_cast<int>(std::llround(H)) << "\">"
        << "<rect width=\"100%\" height=\"100%\" fill=\"white\"/>";

    for (const auto& dr : drawings) {
        for (const auto& st : dr) {
            if (st.pts.empty()) continue;
            const char* col = V2_COLORS[std::clamp(st.color, 0, 11)];
            double sw = V2_WIDTHS[std::clamp(st.tech, 0, 3)];
            std::string fill = (st.shape == 0) ? "none" : col;
            std::string stroke = (st.shape == 1) ? "none" : ((st.shape == 2) ? "#111111" : col);
            std::string dash = (st.tech == 3 && st.shape == 0) ? " stroke-dasharray=\"4,4\"" : "";

            out << "<path d=\"M";
            for (size_t i = 0; i < st.pts.size(); ++i) {
                double u = (st.pts[i].x - lo_x) * scale;
                double v = (st.pts[i].y - lo_y) * scale;
                if (i > 0) out << " L";
                out << u << " " << v;
            }
            if (st.pts.size() == 1) {
                double u = (st.pts[0].x - lo_x) * scale + 0.01;
                double v = (st.pts[0].y - lo_y) * scale + 0.01;
                out << " L" << u << " " << v;
            }
            if (st.shape != 0) out << " Z";
            out << "\" fill=\"" << fill << "\" stroke=\"" << stroke << "\" stroke-width=\"" << sw
                << "\" stroke-linecap=\"round\" stroke-linejoin=\"round\"" << dash << "/>";
        }
    }
    out << "</svg>";
}

inline void write_svg(
    const std::vector<std::vector<Point3>>& words,
    const std::string& path,
    double scale = 160.0,
    double pad = 0.3,
    double stroke = 2.2,
    const std::string& color = "#1a237e"
) {
    double min_x = std::numeric_limits<double>::infinity();
    double min_y = std::numeric_limits<double>::infinity();
    double max_x = -std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();
    bool any = false;
    for (const auto& w : words) {
        for (const auto& p : w) {
            min_x = std::min(min_x, p.x);
            min_y = std::min(min_y, p.y);
            max_x = std::max(max_x, p.x);
            max_y = std::max(max_y, p.y);
            any = true;
        }
    }
    if (!any) throw std::runtime_error("No strokes generated to write to SVG");

    double lo_x = min_x - pad, lo_y = min_y - pad;
    double hi_x = max_x + pad, hi_y = max_y + pad;
    double W = (hi_x - lo_x) * scale;
    double H = (hi_y - lo_y) * scale;

    std::filesystem::path p_out(path);
    if (p_out.has_parent_path()) {
        std::filesystem::create_directories(p_out.parent_path());
    }
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open SVG output: " + path);
    out << std::fixed << std::setprecision(1);
    out << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 "
        << static_cast<int>(std::llround(W)) << " " << static_cast<int>(std::llround(H))
        << "\" width=\"" << static_cast<int>(std::llround(W))
        << "\" height=\"" << static_cast<int>(std::llround(H)) << "\">"
        << "<rect width=\"100%\" height=\"100%\" fill=\"white\"/>"
        << "<g fill=\"none\" stroke=\"" << color << "\" stroke-width=\"" << stroke
        << "\" stroke-linecap=\"round\" stroke-linejoin=\"round\">";

    for (const auto& w : words) {
        for (auto [a, b] : find_strokes(w)) {
            out << "<path d=\"M";
            for (int i = a; i < b; ++i) {
                double u = (w[i].x - lo_x) * scale;
                double v = (w[i].y - lo_y) * scale;
                if (i > a) out << " L";
                out << u << " " << v;
            }
            if (b - a == 1) {
                double u = (w[a].x - lo_x) * scale + 0.01;
                double v = (w[a].y - lo_y) * scale + 0.01;
                out << " L" << u << " " << v;
            }
            out << "\"/>";
        }
    }
    out << "</g></svg>";
}

}  // namespace inkcraft

#ifdef INKCRAFT_SHARED
#ifdef _WIN32
#define INKCRAFT_API __declspec(dllexport)
#else
#define INKCRAFT_API __attribute__((visibility("default")))
#endif

extern "C" {

INKCRAFT_API void* ink_create(const char* npz_path) {
    try {
        return new inkcraft::InkCraft(npz_path);
    } catch (...) {
        return nullptr;
    }
}

INKCRAFT_API void ink_free(void* handle) {
    delete static_cast<inkcraft::InkCraft*>(handle);
}

INKCRAFT_API int ink_c_dim(void* handle) {
    return static_cast<inkcraft::InkCraft*>(handle)->C;
}

INKCRAFT_API int ink_raw(
    void* handle,
    const char* text,
    const float* writer_vec,
    const int* prefix,
    int prefix_len,
    double temperature,
    int top_k,
    uint32_t seed,
    double guidance,
    double ink,
    int strokes_hint,
    const float* ext_vec,
    int ext_vec_len,
    int* out_tokens,
    int max_out_tokens,
    int* out_done
) {
    try {
        auto* eng = static_cast<inkcraft::InkCraft*>(handle);
        std::vector<int> pref(prefix, prefix + prefix_len);
        std::mt19937 rng(seed);
        std::vector<float> ext;
        const std::vector<float>* ext_ptr = nullptr;
        if (ext_vec && ext_vec_len > 0) {
            ext.assign(ext_vec, ext_vec + ext_vec_len);
            ext_ptr = &ext;
        }
        auto [toks, done] = eng->raw(
            text ? text : "",
            writer_vec,
            pref,
            temperature,
            top_k,
            &rng,
            guidance,
            ink,
            strokes_hint,
            ext_ptr
        );
        int n = std::min(static_cast<int>(toks.size()), max_out_tokens);
        for (int i = 0; i < n; ++i) out_tokens[i] = toks[i];
        if (out_done) *out_done = done ? 1 : 0;
        return n;
    } catch (...) {
        return -1;
    }
}

}  // extern "C"

#else

#include "comic.hpp"

static std::vector<std::string> get_cli_args(int argc, char** argv) {
#ifdef _WIN32
    const wchar_t* wcmd = GetCommandLineW();
    if (wcmd && *wcmd) {
        std::vector<std::wstring> wargs;
        size_t i = 0;
        // Parse argv[0] without backslash escaping per Win32 convention
        while (wcmd[i] == L' ' || wcmd[i] == L'\t') ++i;
        if (wcmd[i]) {
            std::wstring cur;
            bool in_q = false;
            while (wcmd[i] && (in_q || (wcmd[i] != L' ' && wcmd[i] != L'\t'))) {
                if (wcmd[i] == L'"') in_q = !in_q;
                else cur.push_back(wcmd[i]);
                ++i;
            }
            wargs.push_back(std::move(cur));
        }
        // Parse argv[1..] with Win32 CommandLineToArgvW backslash+quote rules
        while (wcmd[i]) {
            while (wcmd[i] == L' ' || wcmd[i] == L'\t') ++i;
            if (!wcmd[i]) break;
            std::wstring cur;
            bool in_q = false;
            while (wcmd[i]) {
                if (!in_q && (wcmd[i] == L' ' || wcmd[i] == L'\t')) break;
                if (wcmd[i] == L'\\') {
                    size_t n_bs = 0;
                    while (wcmd[i + n_bs] == L'\\') ++n_bs;
                    if (wcmd[i + n_bs] == L'"') {
                        cur.append(n_bs / 2, L'\\');
                        if (n_bs & 1u) {
                            cur.push_back(L'"');
                            i += n_bs + 1;
                        } else {
                            if (in_q && wcmd[i + n_bs + 1] == L'"') {
                                cur.push_back(L'"');
                                i += n_bs + 2;
                            } else {
                                in_q = !in_q;
                                i += n_bs + 1;
                            }
                        }
                    } else {
                        cur.append(n_bs, L'\\');
                        i += n_bs;
                    }
                } else if (wcmd[i] == L'"') {
                    if (in_q && wcmd[i + 1] == L'"') {
                        cur.push_back(L'"');
                        i += 2;
                    } else {
                        in_q = !in_q;
                        ++i;
                    }
                } else {
                    cur.push_back(wcmd[i++]);
                }
            }
            wargs.push_back(std::move(cur));
        }
        std::vector<std::string> out;
        out.reserve(wargs.size());
        for (const auto& ws : wargs) {
            if (ws.empty()) {
                out.emplace_back();
                continue;
            }
            int len = WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), nullptr, 0, nullptr, nullptr);
            std::string u8(static_cast<size_t>(std::max(len, 0)), '\0');
            if (len > 0) WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), u8.data(), len, nullptr, nullptr);
            out.push_back(std::move(u8));
        }
        return out;
    }
#endif
    std::vector<std::string> out;
    out.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) out.emplace_back(argv[i]);
    return out;
}

int main(int argc, char** argv) {
    try {
        auto args = get_cli_args(argc, argv);
        int nargs = static_cast<int>(args.size());
        if (nargs < 2) {
            std::cerr << "Usage:\n"
                      << "  inkcraft write  \"text\" [--model hand.npz] [--writer name|me.npy] [--temperature 0] [--top_k 0] [--seed 0] [--writers] [--out out/hand.svg]\n"
                      << "  inkcraft draw   \"a|b\"  [--model sketch.npz] [--siglip siglip-text.npz] [--n 6] [--source name] [--text_vec vec.npy] [--temperature 0.6] [--guidance 2.0] [--ink X] [--strokes N] [--sources] [--out out/sketch.svg]\n"
                      << "  inkcraft comic  script.json [--siglip siglip-text.npz] [--out out/comic.svg]\n"
                      << "  inkcraft encode \"text\" [--model siglip-text.npz] [--out out/vec.npy]\n"
                      << "  inkcraft raw    \"text\" [--model hand.npz] [--siglip siglip-text.npz] [--writer name] [--guidance 1.0]\n";
            return 1;
        }
        const std::string& cmd = args[1];
        if (cmd == "comic") {
            std::string script_path;
            std::string siglip_override;
            std::string out_path = "out/comic.svg";
            for (int i = 2; i < nargs; ++i) {
                const std::string& arg = args[i];
                auto next = [&]() -> std::string {
                    if (i + 1 >= nargs) throw std::runtime_error("Missing value for " + arg);
                    return args[++i];
                };
                if (arg == "--out") out_path = next();
                else if (arg == "--siglip") siglip_override = next();
                else if (script_path.empty() && arg.rfind("--", 0) != 0) script_path = arg;
                else throw std::runtime_error("Unknown argument: " + arg);
            }
            if (script_path.empty()) throw std::runtime_error("Missing comic JSON script path");
            auto t0 = std::chrono::steady_clock::now();
            auto script = minijson::load_file(script_path);
            inkcraft::compose_comic(script, out_path, siglip_override);
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "Composed comic in " << std::fixed << std::setprecision(3) << secs << "s -> " << out_path << "\n";
            return 0;
        }
        if (cmd == "encode") {
            std::string text = "cat";
            std::string siglip_model = "siglip-text.npz";
            std::string out_path = "out/vec.npy";
            bool text_set = false;
            for (int i = 2; i < nargs; ++i) {
                const std::string& arg = args[i];
                auto next = [&]() -> std::string {
                    if (i + 1 >= nargs) throw std::runtime_error("Missing value for " + arg);
                    return args[++i];
                };
                if (arg == "--model") siglip_model = next();
                else if (arg == "--out") out_path = next();
                else if (!text_set && arg.rfind("--", 0) != 0) {
                    text = arg;
                    text_set = true;
                } else {
                    throw std::runtime_error("Unknown argument: " + arg);
                }
            }
            auto t0 = std::chrono::steady_clock::now();
            inkcraft::SiglipTextEncoder enc(siglip_model);
            auto vec = enc.encode(text);
            std::filesystem::path p_out(out_path);
            if (p_out.has_parent_path()) std::filesystem::create_directories(p_out.parent_path());
            // Save uncompressed little-endian 1D float32 NPY v1.0
            std::string dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(vec.size()) + ",), }";
            while ((10 + dict.size() + 1) % 64 != 0) dict.push_back(' ');
            dict.push_back('\n');
            std::ofstream nf(out_path, std::ios::binary);
            if (!nf) throw std::runtime_error("Cannot open NPY output: " + out_path);
            uint8_t hdr[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0,
                               static_cast<uint8_t>(dict.size() & 0xFFu),
                               static_cast<uint8_t>((dict.size() >> 8) & 0xFFu)};
            nf.write(reinterpret_cast<const char*>(hdr), 10);
            nf.write(dict.data(), static_cast<std::streamsize>(dict.size()));
            nf.write(reinterpret_cast<const char*>(vec.data()), static_cast<std::streamsize>(vec.size() * sizeof(float)));
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "Encoded " << vec.size() << "-d vector in " << std::fixed << std::setprecision(3)
                      << secs << "s -> " << out_path << "\n";
            return 0;
        }
        std::string text = (cmd == "write") ? "The quick brown fox jumps over the lazy dog" : "cat";
        std::string model_path = (cmd == "draw") ? "sketch.npz" : "hand.npz";
        std::string siglip_path = "siglip-text.npz";
        std::string writer = "";
        std::string text_vec_path = "";
        double temperature = -1.0;
        int top_k = 0;
        uint32_t seed = 0;
        double guidance = -1.0;
        double ink = -1.0;
        int strokes_hint = -1;
        int n_draw = 6;
        bool list_writers = false;
        std::string out_path = (cmd == "draw") ? "out/sketch.svg" : "out/hand.svg";
        bool text_set = false;

        for (int i = 2; i < nargs; ++i) {
            const std::string& arg = args[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= nargs) throw std::runtime_error("Missing value for " + arg);
                return args[++i];
            };
            if (arg == "--model") model_path = next();
            else if (arg == "--siglip") siglip_path = next();
            else if (arg == "--writer" || arg == "--source") writer = next();
            else if (arg == "--text_vec") text_vec_path = next();
            else if (arg == "--temperature") temperature = std::stod(next());
            else if (arg == "--top_k") top_k = std::stoi(next());
            else if (arg == "--seed") seed = static_cast<uint32_t>(std::stoul(next()));
            else if (arg == "--guidance") guidance = std::stod(next());
            else if (arg == "--ink") ink = std::stod(next());
            else if (arg == "--strokes") strokes_hint = std::stoi(next());
            else if (arg == "--n") n_draw = std::stoi(next());
            else if (arg == "--writers" || arg == "--sources") list_writers = true;
            else if (arg == "--out") out_path = next();
            else if (!text_set && arg.rfind("--", 0) != 0) {
                text = arg;
                text_set = true;
            } else {
                throw std::runtime_error("Unknown argument: " + arg);
            }
        }

        auto t0 = std::chrono::steady_clock::now();
        inkcraft::InkCraft eng(model_path);
        eng.set_siglip_path(siglip_path);

        if (list_writers) {
            for (size_t i = 1; i < eng.writers.size(); ++i) {
                std::cout << eng.writers[i] << "\n";
            }
            return 0;
        }

        std::vector<float> writer_vec(eng.C);
        if (writer.size() > 4 && writer.substr(writer.size() - 4) == ".npy") {
            auto style = npz::load_npy(writer).as_float32();
            if (static_cast<int>(style.size()) < eng.C + 1) {
                throw std::runtime_error("Style .npy has unexpected size");
            }
            std::copy(style.begin(), style.begin() + eng.C, writer_vec.begin());
            if (top_k == 0) top_k = 5;
            if (temperature < 0.0) temperature = static_cast<double>(style.back());
        } else {
            int w_idx = eng.writer_index(writer);
            eng.writer_emb.copy_row(w_idx, writer_vec.data());
        }
        if (temperature < 0.0) temperature = (cmd == "draw") ? 0.6 : 0.0;

        std::vector<float> ext_vec;
        if (!text_vec_path.empty()) {
            ext_vec = npz::load_npy(text_vec_path).as_float32();
        }

        if (cmd == "raw") {
            auto [toks, done] = eng.raw(text, writer_vec.data(), {}, temperature, top_k, nullptr, guidance, ink, strokes_hint, ext_vec.empty() ? nullptr : &ext_vec);
            std::cout << "tokens (" << toks.size() << ", done=" << (done ? "true" : "false") << "):";
            for (int t : toks) std::cout << " " << t;
            std::cout << "\n";
            return 0;
        }

        if (cmd == "draw") {
            std::mt19937 rng(seed);
            if (eng.meta.format >= 3) {
                std::vector<std::vector<inkcraft::StyledStroke>> drawings;
                std::istringstream iss(text);
                std::string label;
                while (std::getline(iss, label, '|')) {
                    for (int k = 0; k < n_draw; ++k) {
                        drawings.push_back(eng.draw_styled(label, writer_vec.data(), temperature, top_k, &rng, guidance, ink, strokes_hint, ext_vec.empty() ? nullptr : &ext_vec));
                    }
                }
                inkcraft::write_styled_svg(inkcraft::sheet_styled(drawings, n_draw), out_path);
                double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << drawings.size() << " styled drawings in " << std::fixed << std::setprecision(3)
                          << secs << "s -> " << out_path << "\n";
                return 0;
            }
            std::vector<std::vector<inkcraft::Point3>> drawings;
            std::istringstream iss(text);
            std::string label;
            while (std::getline(iss, label, '|')) {
                for (int k = 0; k < n_draw; ++k) {
                    drawings.push_back(eng.draw(label, writer_vec.data(), temperature, top_k, &rng, guidance, ink, strokes_hint, ext_vec.empty() ? nullptr : &ext_vec));
                }
            }
            inkcraft::write_svg(inkcraft::sheet(drawings, n_draw), out_path, 160.0, 0.3, 1.6, "#111");
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << drawings.size() << " drawings in " << std::fixed << std::setprecision(3)
                      << secs << "s -> " << out_path << "\n";
            return 0;
        }

        if (cmd == "write") {
            auto words = eng.write(text, writer_vec.data(), temperature, top_k, seed);
            inkcraft::write_svg(inkcraft::layout(words), out_path);
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << words.size() << " words in " << std::fixed << std::setprecision(3)
                      << secs << "s -> " << out_path << "\n";
            return 0;
        }

        throw std::runtime_error("Unknown command: " + cmd);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}

#endif  // PEN_SHARED
