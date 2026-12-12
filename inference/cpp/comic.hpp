#pragma once

#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace inkcraft {

inline std::vector<std::string> strokes_to_svg_paths(
    const std::vector<Point3>& pts,
    double ox = 0.0,
    double oy = 0.0,
    double sx = 1.0,
    double sy = 1.0
) {
    std::vector<std::string> out;
    if (pts.empty()) return out;
    for (auto [a, b] : find_strokes(pts)) {
        std::ostringstream d;
        d << std::fixed << std::setprecision(1) << "M";
        for (int i = a; i < b; ++i) {
            double u = pts[i].x * sx + ox;
            double v = pts[i].y * sy + oy;
            if (i > a) d << " L";
            d << u << " " << v;
        }
        if (b - a == 1) {
            double u = pts[a].x * sx + ox + 0.01;
            double v = pts[a].y * sy + oy + 0.01;
            d << " L" << u << " " << v;
        }
        out.push_back(d.str());
    }
    return out;
}

inline std::vector<StyledStroke> fit_styled(
    const std::vector<StyledStroke>& in,
    double cx,
    double cy,
    double target_w,
    double target_h,
    bool flip = false
) {
    if (in.empty()) return in;
    auto out = in;
    double min_x = std::numeric_limits<double>::infinity();
    double max_x = -std::numeric_limits<double>::infinity();
    double min_y = std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();
    bool any = false;
    for (auto& st : out) {
        for (auto& pt : st.pts) {
            if (flip) pt.x = -pt.x;
            min_x = std::min(min_x, pt.x);
            max_x = std::max(max_x, pt.x);
            min_y = std::min(min_y, pt.y);
            max_y = std::max(max_y, pt.y);
            any = true;
        }
    }
    if (!any) return out;
    double scale = std::min(target_w / std::max(max_x - min_x, 1e-6), target_h / std::max(max_y - min_y, 1e-6));
    double mid_x = (min_x + max_x) / 2.0, mid_y = (min_y + max_y) / 2.0;
    for (auto& st : out) {
        for (auto& pt : st.pts) {
            pt.x = (pt.x - mid_x) * scale + cx;
            pt.y = (pt.y - mid_y) * scale + cy;
        }
    }
    return out;
}

inline void append_styled_svg(std::ostringstream& body, const std::vector<StyledStroke>& strokes_in, bool mask = false, double alpha = 1.0) {
    auto emit = [&](const StyledStroke& st, bool as_mask) {
        if (st.pts.empty()) return;
        const char* col = V2_COLORS[std::clamp(st.color, 0, 11)];
        double sw = V2_WIDTHS[std::clamp(st.tech, 0, 3)];
        std::string fill = as_mask ? (st.shape == 0 ? "none" : "white") : (st.shape == 0 ? "none" : col);
        std::string stroke = as_mask ? "white" : (st.shape == 1 ? "none" : (st.shape == 2 ? "#111111" : col));
        double w_use = as_mask ? (sw + 8.0) : sw;
        std::string dash = (!as_mask && st.tech == 3 && st.shape == 0) ? " stroke-dasharray=\"4,4\"" : "";
        body << "<path d=\"M";
        for (size_t i = 0; i < st.pts.size(); ++i) {
            if (i > 0) body << " L";
            body << st.pts[i].x << " " << st.pts[i].y;
        }
        if (st.pts.size() == 1) body << " L" << (st.pts[0].x + 0.01) << " " << (st.pts[0].y + 0.01);
        if (st.shape != 0) body << " Z";
        body << "\" fill=\"" << fill << "\" stroke=\"" << stroke << "\" stroke-width=\"" << w_use
             << "\" stroke-linecap=\"round\" stroke-linejoin=\"round\"" << dash;
        if (!as_mask && alpha < 0.99) body << " opacity=\"" << alpha << "\"";
        body << "/>";
    };
    if (mask) {
        for (const auto& st : strokes_in) emit(st, true);
    }
    for (const auto& st : strokes_in) emit(st, false);
}

inline std::vector<Point3> fit_points(
    const std::vector<Point3>& pts_in,
    double cx,
    double cy,
    double target_w,
    double target_h,
    bool flip = false
) {
    if (pts_in.empty()) return pts_in;
    std::vector<Point3> pts = pts_in;
    if (flip) {
        for (auto& p : pts) p.x = -p.x;
    }
    double min_x = pts[0].x, max_x = pts[0].x;
    double min_y = pts[0].y, max_y = pts[0].y;
    for (const auto& p : pts) {
        min_x = std::min(min_x, p.x);
        max_x = std::max(max_x, p.x);
        min_y = std::min(min_y, p.y);
        max_y = std::max(max_y, p.y);
    }
    double span_x = std::max(max_x - min_x, 1e-6);
    double span_y = std::max(max_y - min_y, 1e-6);
    double scale = std::min(target_w / span_x, target_h / span_y);
    double mid_x = (min_x + max_x) / 2.0;
    double mid_y = (min_y + max_y) / 2.0;
    for (auto& p : pts) {
        p.x = (p.x - mid_x) * scale + cx;
        p.y = (p.y - mid_y) * scale + cy;
    }
    return pts;
}

inline std::vector<std::string> fx_paths(const std::string& kind, double pw, double ph, uint32_t seed = 0) {
    std::mt19937 rng(seed);
    std::vector<std::string> lines;
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(1);

    if (kind == "speed_lines") {
        double cx = pw * 0.5, cy = ph * 0.5;
        std::uniform_real_distribution<double> u_ang(0.0, 2.0 * PI);
        std::uniform_real_distribution<double> u_r(0.32, 0.45);
        double min_dim = std::min(pw, ph);
        double r1 = std::max(pw, ph) * 0.85;
        for (int i = 0; i < 36; ++i) {
            double ang = u_ang(rng);
            double r0 = u_r(rng) * min_dim;
            double x0 = cx + r0 * std::cos(ang), y0 = cy + r0 * std::sin(ang);
            double x1 = cx + r1 * std::cos(ang), y1 = cy + r1 * std::sin(ang);
            ss.str("");
            ss << "<path d=\"M" << x0 << " " << y0 << " L" << x1 << " " << y1
               << "\" stroke=\"#222\" stroke-width=\"1.3\"/>";
            lines.push_back(ss.str());
        }
    } else if (kind == "impact") {
        double cx = pw * 0.5, cy = ph * 0.48;
        double min_dim = std::min(pw, ph);
        ss << "<polygon points=\"";
        int n = 20;
        for (int i = 0; i < n; ++i) {
            double ang = 2.0 * PI * i / n;
            double r = ((i % 2 == 0) ? 0.36 : 0.18) * min_dim;
            if (i > 0) ss << " ";
            ss << (cx + r * std::cos(ang)) << " " << (cy + r * std::sin(ang));
        }
        ss << "\" fill=\"white\" stroke=\"#111\" stroke-width=\"2.2\" stroke-linejoin=\"round\"/>";
        lines.push_back(ss.str());
    } else if (kind == "sweat") {
        double cx = pw * 0.65, cy = ph * 0.25;
        ss << "<path d=\"M" << cx << " " << (cy - 14.0)
           << " Q" << (cx + 10.0) << " " << (cy + 4.0) << " " << cx << " " << (cy + 12.0)
           << " Q" << (cx - 10.0) << " " << (cy + 4.0) << " " << cx << " " << (cy - 14.0)
           << " Z\" fill=\"white\" stroke=\"#111\" stroke-width=\"2\"/>";
        lines.push_back(ss.str());
    } else if (kind == "rain") {
        std::uniform_real_distribution<double> u_x(0.0, pw);
        std::uniform_real_distribution<double> u_y(0.0, ph);
        std::uniform_real_distribution<double> u_l(14.0, 28.0);
        for (int i = 0; i < 40; ++i) {
            double x0 = u_x(rng), y0 = u_y(rng), ln = u_l(rng);
            ss.str("");
            ss << "<path d=\"M" << x0 << " " << y0 << " L" << (x0 - 4.0) << " " << (y0 + ln)
               << "\" stroke=\"#555\" stroke-width=\"1.0\"/>";
            lines.push_back(ss.str());
        }
    }
    return lines;
}

inline std::vector<float> get_writer_vec(const InkCraft& model, const std::string& writer) {
    std::vector<float> vec(model.C);
    if (writer.size() > 4 && writer.substr(writer.size() - 4) == ".npy") {
        auto style = npz::load_npy(writer).as_float32();
        if (static_cast<int>(style.size()) < model.C) {
            throw std::runtime_error("Style .npy has unexpected size: " + writer);
        }
        std::copy(style.begin(), style.begin() + model.C, vec.begin());
    } else {
        int idx = model.writer_index(writer);
        model.writer_emb.copy_row(idx, vec.data());
    }
    return vec;
}

inline std::vector<std::string> render_speech_bubble(
    const InkCraft& hand_model,
    const std::string& text,
    const std::string& writer,
    double cx,
    double cy,
    double max_w,
    bool has_tail,
    double tx,
    double ty,
    const std::string& style = "speech",
    uint32_t seed = 0
) {
    auto wvec = get_writer_vec(hand_model, writer);
    auto words = hand_model.write(text, wvec.data(), 0.0, 0, seed);
    auto placed = layout(words, 5.5, 0.55, 0.16);
    if (placed.empty()) return {};

    double min_x = std::numeric_limits<double>::infinity();
    double min_y = std::numeric_limits<double>::infinity();
    double max_x = -std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();
    for (const auto& w : placed) {
        for (const auto& p : w) {
            min_x = std::min(min_x, p.x);
            min_y = std::min(min_y, p.y);
            max_x = std::max(max_x, p.x);
            max_y = std::max(max_y, p.y);
        }
    }
    double span_x = std::max(max_x - min_x, 1e-4);
    double span_y = std::max(max_y - min_y, 1e-4);

    double scale = std::min(38.0, (max_w - 28.0) / span_x);
    double tw = span_x * scale;
    double th = span_y * scale;
    double bw = std::max(tw + 26.0, 56.0);
    double bh = std::max(th + 20.0, 34.0);
    double bx = cx - bw / 2.0;
    double by = cy - bh / 2.0;

    std::vector<std::string> elems;
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(1);

    if (style == "caption") {
        ss << "<rect x=\"" << bx << "\" y=\"" << by << "\" width=\"" << bw << "\" height=\"" << bh
           << "\" fill=\"#fffde7\" stroke=\"#111\" stroke-width=\"2\"/>";
        elems.push_back(ss.str());
    } else if (style != "sfx") {
        if (has_tail) {
            double dx = tx - cx;
            double ox1 = std::max(bx + 12.0, std::min(bx + bw - 22.0, cx + dx * 0.25 - 6.0));
            double ox2 = ox1 + 12.0;
            double oy = (ty >= cy) ? (by + bh - 2.0) : (by + 2.0);
            ss.str("");
            ss << "<polygon points=\"" << ox1 << "," << oy << " " << ox2 << "," << oy << " " << tx << "," << ty
               << "\" fill=\"white\" stroke=\"#111\" stroke-width=\"2\" stroke-linejoin=\"round\"/>";
            elems.push_back(ss.str());
        }
        double rx = (style == "thought") ? (bh * 0.45) : 14.0;
        std::string dash = (style == "thought") ? " stroke-dasharray=\"5,4\"" : "";
        ss.str("");
        ss << "<rect x=\"" << bx << "\" y=\"" << by << "\" width=\"" << bw << "\" height=\"" << bh
           << "\" rx=\"" << rx << "\" fill=\"white\" stroke=\"#111\" stroke-width=\"2\"" << dash << "/>";
        elems.push_back(ss.str());
        if (has_tail) {
            ss.str("");
            ss << "<rect x=\"" << (bx + 2.0) << "\" y=\"" << (by + 2.0)
               << "\" width=\"" << (bw - 4.0) << "\" height=\"" << (bh - 4.0)
               << "\" rx=\"" << std::max(rx - 2.0, 2.0) << "\" fill=\"white\"/>";
            elems.push_back(ss.str());
        }
    }

    double text_ox = cx - tw / 2.0 - min_x * scale;
    double text_oy = cy - th / 2.0 - min_y * scale;
    double sw = (style == "sfx") ? 2.6 : 1.8;
    for (const auto& w_pts : placed) {
        for (const auto& d : strokes_to_svg_paths(w_pts, text_ox, text_oy, scale, scale)) {
            ss.str("");
            ss << "<path d=\"" << d << "\" fill=\"none\" stroke=\"#111\" stroke-width=\"" << sw
               << "\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>";
            elems.push_back(ss.str());
        }
    }
    return elems;
}

inline void compose_comic(const minijson::Value& script, const std::string& out_path, const std::string& siglip_override = "") {
    int cols = script.has("cols") ? script.get("cols").as_int(2) : 2;
    double pw = script.has("panel_width") ? script.get("panel_width").as_double(360.0) : 360.0;
    double ph = script.has("panel_height") ? script.get("panel_height").as_double(280.0) : 280.0;
    double gap = script.has("gap") ? script.get("gap").as_double(18.0) : 18.0;
    double pad = script.has("pad") ? script.get("pad").as_double(24.0) : 24.0;
    std::string title = script.get("title").as_string("");
    double title_h = title.empty() ? 0.0 : 56.0;

    std::string hand_model = script.has("hand_model") ? script.get("hand_model").as_string("hand.npz") : "hand.npz";
    std::string sketch_model = script.has("sketch_model") ? script.get("sketch_model").as_string("sketch.npz") : "sketch.npz";
    std::string siglip_model = !siglip_override.empty() ? siglip_override
                                                         : (script.has("siglip_model") ? script.get("siglip_model").as_string("siglip-text.npz") : "siglip-text.npz");

    InkCraft hand_model_obj(hand_model);
    std::unique_ptr<InkCraft> sketch_model_obj;
    auto get_sketch = [&]() -> InkCraft& {
        if (!sketch_model_obj) {
            sketch_model_obj = std::make_unique<InkCraft>(sketch_model);
            sketch_model_obj->set_siglip_path(siglip_model);
        }
        return *sketch_model_obj;
    };

    const auto& characters = script.get("characters");
    const auto& panels = script.get("panels").arr;
    int rows = (static_cast<int>(panels.size()) + cols - 1) / std::max(cols, 1);

    double total_w = pad * 2.0 + cols * pw + (cols - 1) * gap;
    double total_h = pad * 2.0 + title_h + rows * ph + (rows - 1) * gap;

    std::ostringstream body;
    body << std::fixed << std::setprecision(1);
    body << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 "
         << static_cast<int>(std::llround(total_w)) << " " << static_cast<int>(std::llround(total_h))
         << "\" width=\"" << static_cast<int>(std::llround(total_w))
         << "\" height=\"" << static_cast<int>(std::llround(total_h)) << "\">"
         << "<rect width=\"100%\" height=\"100%\" fill=\"white\"/>";

    if (!title.empty()) {
        std::string title_writer = script.has("title_writer") ? script.get("title_writer").as_string("sam") : "sam";
        auto wvec = get_writer_vec(hand_model_obj, title_writer);
        auto t_words = hand_model_obj.write(title, wvec.data(), 0.0, 0, 0);
        auto t_placed = layout(t_words, 14.0);
        if (!t_placed.empty()) {
            double min_x = std::numeric_limits<double>::infinity();
            double min_y = std::numeric_limits<double>::infinity();
            double max_x = -std::numeric_limits<double>::infinity();
            double max_y = -std::numeric_limits<double>::infinity();
            for (const auto& w : t_placed) {
                for (const auto& p : w) {
                    min_x = std::min(min_x, p.x);
                    min_y = std::min(min_y, p.y);
                    max_x = std::max(max_x, p.x);
                    max_y = std::max(max_y, p.y);
                }
            }
            double span_x = std::max(max_x - min_x, 1e-4);
            double span_y = std::max(max_y - min_y, 1e-4);
            double scale = std::min(46.0, (total_w - 2.0 * pad) / span_x);
            double ox = total_w / 2.0 - (span_x * scale) / 2.0 - min_x * scale;
            double oy = pad + 26.0 - (span_y * scale) / 2.0 - min_y * scale;
            for (const auto& w_pts : t_placed) {
                for (const auto& d : strokes_to_svg_paths(w_pts, ox, oy, scale, scale)) {
                    body << "<path d=\"" << d << "\" fill=\"none\" stroke=\"#111\" stroke-width=\"2.6\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>";
                }
            }
        }
    }

    for (size_t idx = 0; idx < panels.size(); ++idx) {
        const auto& panel = panels[idx];
        int col = static_cast<int>(idx) % cols;
        int row = static_cast<int>(idx) / cols;
        double px = pad + col * (pw + gap);
        double py = pad + title_h + row * (ph + gap);
        std::string clip_id = "panel-clip-" + std::to_string(idx);

        body << "<defs><clipPath id=\"" << clip_id << "\"><rect x=\"0\" y=\"0\" width=\"" << pw << "\" height=\"" << ph << "\"/></clipPath></defs>"
             << "<g transform=\"translate(" << px << "," << py << ")\">"
             << "<rect x=\"0\" y=\"0\" width=\"" << pw << "\" height=\"" << ph << "\" fill=\"white\" stroke=\"#111\" stroke-width=\"2.5\"/>"
             << "<g clip-path=\"url(#" << clip_id << ")\">";

        // Layer 1: Background
        if (panel.has("background") && panel.get("background").is_object()) {
            const auto& bg = panel.get("background");
            InkCraft& sp = get_sketch();
            std::string source = bg.has("source") ? bg.get("source").as_string("") : "";
            auto svec = get_writer_vec(sp, source);
            double temp = bg.has("temperature") ? bg.get("temperature").as_double(0.5) : 0.5;
            double guidance = bg.has("guidance") ? bg.get("guidance").as_double(-1.0) : -1.0;
            double ink = bg.has("ink") ? bg.get("ink").as_double(-1.0) : -1.0;
            int strokes_h = bg.has("strokes") ? bg.get("strokes").as_int(-1) : -1;
            uint32_t seed = static_cast<uint32_t>(bg.has("seed") ? bg.get("seed").as_int(static_cast<int>(idx)) : static_cast<int>(idx));
            std::mt19937 rng(seed);
            if (sp.meta.format >= 3) {
                auto sts = sp.draw_styled(bg.get("prompt").as_string(""), svec.data(), temp, 0, &rng, guidance, ink, strokes_h);
                sts = fit_styled(sts, pw * 0.5, ph * 0.52, pw * 0.9, ph * 0.85);
                append_styled_svg(body, sts, false, 0.55);
            } else {
                auto pts = sp.draw(bg.get("prompt").as_string(""), svec.data(), temp, 0, &rng, guidance, ink, strokes_h);
                pts = fit_points(pts, pw * 0.5, ph * 0.52, pw * 0.9, ph * 0.85);
                std::string bg_col = bg.has("color") ? bg.get("color").as_string("#666") : "#666";
                double bg_sw = bg.has("stroke") ? bg.get("stroke").as_double(1.3) : 1.3;
                for (const auto& d : strokes_to_svg_paths(pts)) {
                    body << "<path d=\"" << d << "\" fill=\"none\" stroke=\"" << bg_col << "\" stroke-width=\"" << bg_sw << "\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>";
                }
            }
        }

        // Layer 2: Characters & Props
        if (panel.has("elements") && panel.get("elements").is_array()) {
            for (const auto& elem : panel.get("elements").arr) {
                std::string char_name = elem.get("character").as_string("");
                const auto& ch = characters.get(char_name);
                InkCraft& sp = get_sketch();
                std::string source = elem.has("source") ? elem.get("source").as_string("") : ch.get("source").as_string("");
                auto svec = get_writer_vec(sp, source);
                double temp = elem.has("temperature") ? elem.get("temperature").as_double(0.5) : 0.5;
                double guidance = elem.has("guidance") ? elem.get("guidance").as_double(-1.0) : -1.0;
                double ink = elem.has("ink") ? elem.get("ink").as_double(-1.0) : -1.0;
                int strokes_h = elem.has("strokes") ? elem.get("strokes").as_int(-1) : -1;
                uint32_t seed = static_cast<uint32_t>(elem.has("seed") ? elem.get("seed").as_int(static_cast<int>(idx) + 10) : (static_cast<int>(idx) + 10));
                std::mt19937 rng(seed);
                double sc = elem.has("scale") ? elem.get("scale").as_double(0.5) : 0.5;
                double cx = (elem.has("x") ? elem.get("x").as_double(0.5) : 0.5) * pw;
                double cy = (elem.has("y") ? elem.get("y").as_double(0.62) : 0.62) * ph;
                bool flip = elem.has("flip") ? elem.get("flip").as_bool(false) : false;
                bool mask = elem.has("mask") ? elem.get("mask").as_bool(true) : true;
                if (sp.meta.format >= 3) {
                    auto sts = sp.draw_styled(elem.get("prompt").as_string(""), svec.data(), temp, 0, &rng, guidance, ink, strokes_h);
                    sts = fit_styled(sts, cx, cy, pw * sc, ph * sc, flip);
                    append_styled_svg(body, sts, mask, 1.0);
                } else {
                    auto pts = sp.draw(elem.get("prompt").as_string(""), svec.data(), temp, 0, &rng, guidance, ink, strokes_h);
                    pts = fit_points(pts, cx, cy, pw * sc, ph * sc, flip);
                    double sw = elem.has("stroke") ? elem.get("stroke").as_double(2.2) : (ch.has("stroke") ? ch.get("stroke").as_double(2.2) : 2.2);
                    std::string col_c = elem.has("color") ? elem.get("color").as_string("#111") : (ch.has("color") ? ch.get("color").as_string("#111") : "#111");
                    auto svg_paths = strokes_to_svg_paths(pts);
                    if (mask) {
                        for (const auto& d : svg_paths) {
                            body << "<path d=\"" << d << "\" fill=\"none\" stroke=\"white\" stroke-width=\"" << (sw + 8.0) << "\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>";
                        }
                    }
                    for (const auto& d : svg_paths) {
                        body << "<path d=\"" << d << "\" fill=\"none\" stroke=\"" << col_c << "\" stroke-width=\"" << sw << "\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>";
                    }
                }
            }
        }

        // Layer 3: FX
        if (panel.has("fx") && panel.get("fx").is_array()) {
            for (const auto& fx : panel.get("fx").arr) {
                std::string kind = fx.is_string() ? fx.as_string() : fx.get("kind").as_string("");
                uint32_t seed = fx.is_object() && fx.has("seed") ? static_cast<uint32_t>(fx.get("seed").as_int()) : static_cast<uint32_t>(idx + 100);
                if (!kind.empty()) {
                    for (const auto& s : fx_paths(kind, pw, ph, seed)) body << s;
                }
            }
        }

        // Layer 4: Dialogue
        if (panel.has("dialogue") && panel.get("dialogue").is_array()) {
            for (const auto& dlg : panel.get("dialogue").arr) {
                std::string char_name = dlg.get("character").as_string("");
                const auto& ch = characters.get(char_name);
                std::string writer = dlg.has("writer") ? dlg.get("writer").as_string("sam") : (ch.has("writer") ? ch.get("writer").as_string("sam") : "sam");
                double cx = (dlg.has("x") ? dlg.get("x").as_double(0.5) : 0.5) * pw;
                double cy = (dlg.has("y") ? dlg.get("y").as_double(0.2) : 0.2) * ph;
                double max_w = dlg.has("max_width") ? dlg.get("max_width").as_double(pw * 0.72) : (pw * 0.72);
                bool has_tail = dlg.has("tail_to") && dlg.get("tail_to").is_array() && dlg.get("tail_to").arr.size() >= 2;
                double tx = has_tail ? dlg.get("tail_to").arr[0].as_double() * pw : 0.0;
                double ty = has_tail ? dlg.get("tail_to").arr[1].as_double() * ph : 0.0;
                std::string style = dlg.has("style") ? dlg.get("style").as_string("speech") : "speech";
                uint32_t seed = static_cast<uint32_t>(dlg.has("seed") ? dlg.get("seed").as_int(static_cast<int>(idx)) : static_cast<int>(idx));
                for (const auto& s : render_speech_bubble(hand_model_obj, dlg.get("text").as_string(""), writer, cx, cy, max_w, has_tail, tx, ty, style, seed)) {
                    body << s;
                }
            }
        }

        body << "</g>";
        body << "<rect x=\"0\" y=\"0\" width=\"" << pw << "\" height=\"" << ph << "\" fill=\"none\" stroke=\"#111\" stroke-width=\"2.5\"/>";
        body << "</g>";
    }

    body << "</svg>";
    std::filesystem::path p_out(out_path);
    if (p_out.has_parent_path()) {
        std::filesystem::create_directories(p_out.parent_path());
    }
    std::ofstream f(out_path);
    if (!f) throw std::runtime_error("Cannot open SVG output: " + out_path);
    f << body.str();
}

}  // namespace inkcraft
