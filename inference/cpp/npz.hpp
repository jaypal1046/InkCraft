#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace npz {

struct Array {
    std::string descr;
    std::vector<size_t> shape;
    std::vector<uint8_t> raw;

    size_t numel() const {
        size_t n = 1;
        for (size_t d : shape) n *= d;
        return n;
    }

    std::vector<float> as_float32() const {
        size_t n = numel();
        std::vector<float> out(n);
        if (descr == "<f4" || descr == "f4") {
            std::memcpy(out.data(), raw.data(), n * sizeof(float));
        } else if (descr == "<f8" || descr == "f8") {
            const double* p = reinterpret_cast<const double*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
        } else if (descr == "|i1" || descr == "i1") {
            const int8_t* p = reinterpret_cast<const int8_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
        } else if (descr == "<i2" || descr == "i2") {
            const int16_t* p = reinterpret_cast<const int16_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
        } else if (descr == "<i4" || descr == "i4") {
            const int32_t* p = reinterpret_cast<const int32_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
        } else {
            throw std::runtime_error("Unsupported dtype for float32 conversion: " + descr);
        }
        return out;
    }

    std::vector<int32_t> as_int32() const {
        size_t n = numel();
        std::vector<int32_t> out(n);
        if (descr == "<i2" || descr == "i2") {
            const int16_t* p = reinterpret_cast<const int16_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(p[i]);
        } else if (descr == "<i4" || descr == "i4") {
            std::memcpy(out.data(), raw.data(), n * sizeof(int32_t));
        } else if (descr == "<i8" || descr == "i8") {
            const int64_t* p = reinterpret_cast<const int64_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(p[i]);
        } else if (descr == "|i1" || descr == "i1") {
            const int8_t* p = reinterpret_cast<const int8_t*>(raw.data());
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(p[i]);
        } else {
            throw std::runtime_error("Unsupported dtype for int32 conversion: " + descr);
        }
        return out;
    }

    std::vector<std::string> as_strings() const {
        size_t n = numel();
        std::vector<std::string> out;
        out.reserve(n);
        if (descr.size() >= 2 && descr[1] == 'U') {
            size_t chars = std::stoul(descr.substr(2));
            size_t stride = chars * 4;
            for (size_t i = 0; i < n; ++i) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(raw.data() + i * stride);
                std::string s;
                for (size_t c = 0; c < chars; ++c) {
                    uint32_t cp = p[c];
                    if (cp == 0) continue;
                    if (cp < 0x80) {
                        s.push_back(static_cast<char>(cp));
                    } else if (cp < 0x800) {
                        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else if (cp < 0x10000) {
                        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else {
                        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                }
                while (!s.empty() && s.back() == '\0') s.pop_back();
                out.push_back(std::move(s));
            }
        } else if (descr.size() >= 2 && descr[1] == 'S') {
            size_t stride = std::stoul(descr.substr(2));
            for (size_t i = 0; i < n; ++i) {
                const char* p = reinterpret_cast<const char*>(raw.data() + i * stride);
                size_t len = 0;
                while (len < stride && p[len] != '\0') ++len;
                out.emplace_back(p, len);
            }
        } else {
            throw std::runtime_error("Unsupported dtype for string conversion: " + descr);
        }
        return out;
    }
};

namespace detail {

inline uint16_t u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

struct BitReader {
    const uint8_t* data;
    size_t size;
    size_t byte_pos = 0;
    uint32_t bit_buf = 0;
    int bit_cnt = 0;

    void fill(int n) {
        while (bit_cnt < n) {
            uint8_t b = (byte_pos < size) ? data[byte_pos++] : 0;
            bit_buf |= static_cast<uint32_t>(b) << bit_cnt;
            bit_cnt += 8;
        }
    }

    uint32_t read_bits(int n) {
        if (n == 0) return 0;
        fill(n);
        uint32_t v = bit_buf & ((1u << n) - 1u);
        bit_buf >>= n;
        bit_cnt -= n;
        return v;
    }

    void align_byte() {
        int drop = bit_cnt & 7;
        bit_buf >>= drop;
        bit_cnt -= drop;
    }

    uint16_t read_u16_aligned() {
        align_byte();
        uint16_t lo = static_cast<uint16_t>(read_bits(8));
        uint16_t hi = static_cast<uint16_t>(read_bits(8));
        return lo | (hi << 8);
    }
};

struct HuffTree {
    static constexpr int MAX_BITS = 15;
    std::vector<int> counts;
    std::vector<int> symbols;

    void build(const int* lengths, int num_syms) {
        counts.assign(MAX_BITS + 1, 0);
        for (int i = 0; i < num_syms; ++i) {
            if (lengths[i] > 0) counts[lengths[i]]++;
        }
        std::vector<int> offs(MAX_BITS + 1, 0);
        for (int len = 1; len < MAX_BITS; ++len) {
            offs[len + 1] = offs[len] + counts[len];
        }
        symbols.assign(num_syms, 0);
        for (int sym = 0; sym < num_syms; ++sym) {
            if (lengths[sym] > 0) {
                symbols[offs[lengths[sym]]++] = sym;
            }
        }
    }

    int decode(BitReader& br) const {
        int code = 0, first = 0, index = 0;
        for (int len = 1; len <= MAX_BITS; ++len) {
            code |= static_cast<int>(br.read_bits(1));
            int count = counts[len];
            if (code - count < first) {
                return symbols[index + (code - first)];
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        throw std::runtime_error("Invalid Huffman code in DEFLATE stream");
    }
};

inline std::vector<uint8_t> inflate(const uint8_t* src, size_t src_len, size_t expected_len) {
    static const int len_base[29] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static const int len_extra[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static const int dist_base[30] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
    };
    static const int dist_extra[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };
    static const int cl_order[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
    };

    BitReader br{src, src_len};
    std::vector<uint8_t> out;
    out.reserve(expected_len);

    bool bfinal = false;
    while (!bfinal) {
        bfinal = br.read_bits(1) != 0;
        uint32_t btype = br.read_bits(2);
        if (btype == 0) {
            uint16_t len = br.read_u16_aligned();
            uint16_t nlen = br.read_u16_aligned();
            if ((len ^ 0xFFFFu) != nlen) throw std::runtime_error("DEFLATE stored block len mismatch");
            for (uint16_t i = 0; i < len; ++i) {
                out.push_back(static_cast<uint8_t>(br.read_bits(8)));
            }
        } else if (btype == 1 || btype == 2) {
            HuffTree lit_tree, dist_tree;
            if (btype == 1) {
                int ll[288], dl[32];
                for (int i = 0; i <= 143; ++i) ll[i] = 8;
                for (int i = 144; i <= 255; ++i) ll[i] = 9;
                for (int i = 256; i <= 279; ++i) ll[i] = 7;
                for (int i = 280; i <= 287; ++i) ll[i] = 8;
                for (int i = 0; i < 32; ++i) dl[i] = 5;
                lit_tree.build(ll, 288);
                dist_tree.build(dl, 32);
            } else {
                int hlit = static_cast<int>(br.read_bits(5)) + 257;
                int hdist = static_cast<int>(br.read_bits(5)) + 1;
                int hclen = static_cast<int>(br.read_bits(4)) + 4;
                int cl_lens[19] = {};
                for (int i = 0; i < hclen; ++i) cl_lens[cl_order[i]] = static_cast<int>(br.read_bits(3));
                HuffTree cl_tree;
                cl_tree.build(cl_lens, 19);

                std::vector<int> lens(hlit + hdist, 0);
                int idx = 0;
                while (idx < hlit + hdist) {
                    int sym = cl_tree.decode(br);
                    if (sym < 16) {
                        lens[idx++] = sym;
                    } else {
                        int rep = 0, val = 0;
                        if (sym == 16) {
                            val = lens[idx - 1];
                            rep = static_cast<int>(br.read_bits(2)) + 3;
                        } else if (sym == 17) {
                            rep = static_cast<int>(br.read_bits(3)) + 3;
                        } else {
                            rep = static_cast<int>(br.read_bits(7)) + 11;
                        }
                        for (int r = 0; r < rep; ++r) lens[idx++] = val;
                    }
                }
                lit_tree.build(lens.data(), hlit);
                dist_tree.build(lens.data() + hlit, hdist);
            }

            while (true) {
                int sym = lit_tree.decode(br);
                if (sym < 256) {
                    out.push_back(static_cast<uint8_t>(sym));
                } else if (sym == 256) {
                    break;
                } else {
                    int lidx = sym - 257;
                    int length = len_base[lidx] + static_cast<int>(br.read_bits(len_extra[lidx]));
                    int didx = dist_tree.decode(br);
                    int dist = dist_base[didx] + static_cast<int>(br.read_bits(dist_extra[didx]));
                    size_t pos = out.size() - static_cast<size_t>(dist);
                    for (int k = 0; k < length; ++k) {
                        out.push_back(out[pos + k]);
                    }
                }
            }
        } else {
            throw std::runtime_error("Unsupported DEFLATE block type");
        }
    }
    return out;
}

inline Array parse_npy(const uint8_t* data, size_t size) {
    if (size < 10 || std::memcmp(data, "\x93NUMPY", 6) != 0) {
        throw std::runtime_error("Invalid NPY magic");
    }
    uint8_t major = data[6];
    size_t hdr_len = 0, hdr_off = 0;
    if (major == 1) {
        hdr_len = u16(data + 8);
        hdr_off = 10;
    } else if (major == 2 || major == 3) {
        hdr_len = u32(data + 8);
        hdr_off = 12;
    } else {
        throw std::runtime_error("Unsupported NPY version");
    }
    std::string hdr(reinterpret_cast<const char*>(data + hdr_off), hdr_len);

    auto extract_str = [&](const std::string& key) -> std::string {
        size_t p = hdr.find("'" + key + "'");
        if (p == std::string::npos) p = hdr.find("\"" + key + "\"");
        if (p == std::string::npos) throw std::runtime_error("Missing key in NPY header: " + key);
        size_t q1 = hdr.find_first_of("'\"", p + key.size() + 2);
        char quote = hdr[q1];
        size_t q2 = hdr.find(quote, q1 + 1);
        return hdr.substr(q1 + 1, q2 - q1 - 1);
    };

    Array arr;
    arr.descr = extract_str("descr");

    size_t sp = hdr.find("'shape'");
    if (sp == std::string::npos) sp = hdr.find("\"shape\"");
    size_t p1 = hdr.find('(', sp);
    size_t p2 = hdr.find(')', p1);
    std::string shape_str = hdr.substr(p1 + 1, p2 - p1 - 1);
    size_t i = 0;
    while (i < shape_str.size()) {
        while (i < shape_str.size() && (shape_str[i] == ' ' || shape_str[i] == ',')) ++i;
        if (i >= shape_str.size()) break;
        size_t j = i;
        while (j < shape_str.size() && std::isdigit(static_cast<unsigned char>(shape_str[j]))) ++j;
        if (j > i) arr.shape.push_back(std::stoull(shape_str.substr(i, j - i)));
        i = j;
    }

    size_t payload_off = hdr_off + hdr_len;
    arr.raw.assign(data + payload_off, data + size);
    return arr;
}

}  // namespace detail

inline Array load_npy(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open NPY file: " + path);
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<uint8_t> buf(sz);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    return detail::parse_npy(buf.data(), buf.size());
}

inline std::map<std::string, Array> load_npz(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open NPZ file: " + path);
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<uint8_t> buf(sz);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));

    // Find End of Central Directory (EOCD: 0x06054b50)
    size_t eocd = std::string::npos;
    size_t min_off = (sz > 65557) ? (sz - 65557) : 0;
    for (size_t i = sz - 22;; --i) {
        if (detail::u32(buf.data() + i) == 0x06054b50u) {
            eocd = i;
            break;
        }
        if (i == min_off) break;
    }
    if (eocd == std::string::npos) throw std::runtime_error("Invalid ZIP/NPZ: EOCD not found");

    uint16_t num_entries = detail::u16(buf.data() + eocd + 10);
    uint32_t cd_offset = detail::u32(buf.data() + eocd + 16);

    std::map<std::string, Array> result;
    size_t p = cd_offset;
    for (uint16_t idx = 0; idx < num_entries; ++idx) {
        if (detail::u32(buf.data() + p) != 0x02014b50u) {
            throw std::runtime_error("Invalid ZIP central directory header");
        }
        uint16_t method = detail::u16(buf.data() + p + 10);
        uint32_t comp_sz = detail::u32(buf.data() + p + 20);
        uint32_t uncomp_sz = detail::u32(buf.data() + p + 24);
        uint16_t name_len = detail::u16(buf.data() + p + 28);
        uint16_t extra_len = detail::u16(buf.data() + p + 30);
        uint16_t comment_len = detail::u16(buf.data() + p + 32);
        uint32_t local_off = detail::u32(buf.data() + p + 42);

        std::string name(reinterpret_cast<const char*>(buf.data() + p + 46), name_len);
        p += 46 + name_len + extra_len + comment_len;

        if (detail::u32(buf.data() + local_off) != 0x04034b50u) {
            throw std::runtime_error("Invalid ZIP local file header");
        }
        uint16_t l_name_len = detail::u16(buf.data() + local_off + 26);
        uint16_t l_extra_len = detail::u16(buf.data() + local_off + 28);
        const uint8_t* comp_data = buf.data() + local_off + 30 + l_name_len + l_extra_len;

        std::vector<uint8_t> npy_bytes;
        if (method == 0) {
            npy_bytes.assign(comp_data, comp_data + uncomp_sz);
        } else if (method == 8) {
            npy_bytes = detail::inflate(comp_data, comp_sz, uncomp_sz);
        } else {
            throw std::runtime_error("Unsupported ZIP compression method for " + name);
        }

        if (name.size() > 4 && name.substr(name.size() - 4) == ".npy") {
            name = name.substr(0, name.size() - 4);
        }
        result.emplace(std::move(name), detail::parse_npy(npy_bytes.data(), npy_bytes.size()));
    }
    return result;
}

}  // namespace npz
