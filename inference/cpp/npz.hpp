#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace npz {

namespace detail {

inline uint16_t bswap16(uint16_t v) {
    return static_cast<uint16_t>((v >> 8) | (v << 8));
}

inline uint32_t bswap32(uint32_t v) {
    return ((v & 0x000000FFu) << 24) |
           ((v & 0x0000FF00u) << 8) |
           ((v & 0x00FF0000u) >> 8) |
           ((v & 0xFF000000u) >> 24);
}

inline uint64_t bswap64(uint64_t v) {
    return ((v & 0x00000000000000FFull) << 56) |
           ((v & 0x000000000000FF00ull) << 40) |
           ((v & 0x0000000000FF0000ull) << 24) |
           ((v & 0x00000000FF000000ull) << 8) |
           ((v & 0x000000FF00000000ull) >> 8) |
           ((v & 0x0000FF0000000000ull) >> 24) |
           ((v & 0x00FF000000000000ull) >> 40) |
           ((v & 0xFF00000000000000ull) >> 56);
}

inline uint16_t u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t u64(const uint8_t* p) {
    return static_cast<uint64_t>(u32(p)) | (static_cast<uint64_t>(u32(p + 4)) << 32);
}

inline uint16_t read_u16_end(const uint8_t* p, bool big) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return big ? bswap16(v) : v;
}

inline uint32_t read_u32_end(const uint8_t* p, bool big) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return big ? bswap32(v) : v;
}

inline uint64_t read_u64_end(const uint8_t* p, bool big) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return big ? bswap64(v) : v;
}

inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            // Subnormal binary16 -> normalize to binary32
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f_bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        // Inf / NaN
        f_bits = sign | 0x7F800000u | (mant << 13);
        if (mant != 0) f_bits |= 0x00400000u;  // quiet NaN
    } else {
        f_bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f_bits, sizeof(out));
    return out;
}

inline bool parse_dtype(const std::string& descr, char& endian, char& kind, size_t& itemsize) {
    if (descr.size() < 2) return false;
    size_t pos = 0;
    if (descr[0] == '<' || descr[0] == '>' || descr[0] == '|' || descr[0] == '=') {
        endian = descr[0];
        pos = 1;
    } else {
        endian = '=';
    }
    if (pos >= descr.size()) return false;
    kind = descr[pos++];
    if (pos >= descr.size()) return false;
    for (size_t i = pos; i < descr.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(descr[i]))) return false;
    }
    itemsize = static_cast<size_t>(std::stoull(descr.substr(pos)));
    return true;
}

}  // namespace detail

struct Array {
    std::string descr;
    std::vector<size_t> shape;
    std::vector<uint8_t> raw;
    bool fortran_order = false;

    size_t numel() const {
        size_t n = 1;
        for (size_t d : shape) {
            if (d > 0 && n > std::numeric_limits<size_t>::max() / d) {
                throw std::runtime_error("NPY array shape overflow");
            }
            n *= d;
        }
        return n;
    }

    size_t element_size() const {
        char endian = '=', kind = 0;
        size_t item = 0;
        if (!detail::parse_dtype(descr, endian, kind, item)) return 0;
        return (kind == 'U') ? (item * 4) : item;
    }

    std::vector<float> as_float32() const {
        char endian = '=', kind = 0;
        size_t item = 0;
        if (!detail::parse_dtype(descr, endian, kind, item)) {
            throw std::runtime_error("Invalid NPY descr: " + descr);
        }
        bool big = (endian == '>');
        size_t n = numel();
        size_t needed = n * ((kind == 'U') ? item * 4 : item);
        if (raw.size() < needed) {
            throw std::runtime_error("Truncated NPY buffer for dtype " + descr);
        }
        std::vector<float> out(n);
        const uint8_t* p = raw.data();
        if (kind == 'f' && item == 4) {
            if (!big) {
                std::memcpy(out.data(), p, n * sizeof(float));
            } else {
                for (size_t i = 0; i < n; ++i) {
                    uint32_t bits = detail::read_u32_end(p + i * 4, true);
                    std::memcpy(&out[i], &bits, sizeof(float));
                }
            }
        } else if (kind == 'f' && item == 2) {
            for (size_t i = 0; i < n; ++i) {
                uint16_t h = detail::read_u16_end(p + i * 2, big);
                out[i] = detail::fp16_to_f32(h);
            }
        } else if (kind == 'f' && item == 8) {
            for (size_t i = 0; i < n; ++i) {
                uint64_t bits = detail::read_u64_end(p + i * 8, big);
                double dv;
                std::memcpy(&dv, &bits, sizeof(double));
                out[i] = static_cast<float>(dv);
            }
        } else if (kind == 'i' && item == 1) {
            const int8_t* sp = reinterpret_cast<const int8_t*>(p);
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(sp[i]);
        } else if (kind == 'u' && item == 1) {
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
        } else if (kind == 'b' && item == 1) {
            for (size_t i = 0; i < n; ++i) out[i] = p[i] ? 1.0f : 0.0f;
        } else if (kind == 'i' && item == 2) {
            for (size_t i = 0; i < n; ++i) {
                int16_t v = static_cast<int16_t>(detail::read_u16_end(p + i * 2, big));
                out[i] = static_cast<float>(v);
            }
        } else if (kind == 'u' && item == 2) {
            for (size_t i = 0; i < n; ++i) {
                out[i] = static_cast<float>(detail::read_u16_end(p + i * 2, big));
            }
        } else if (kind == 'i' && item == 4) {
            for (size_t i = 0; i < n; ++i) {
                int32_t v = static_cast<int32_t>(detail::read_u32_end(p + i * 4, big));
                out[i] = static_cast<float>(v);
            }
        } else if (kind == 'u' && item == 4) {
            for (size_t i = 0; i < n; ++i) {
                out[i] = static_cast<float>(detail::read_u32_end(p + i * 4, big));
            }
        } else if (kind == 'i' && item == 8) {
            for (size_t i = 0; i < n; ++i) {
                int64_t v = static_cast<int64_t>(detail::read_u64_end(p + i * 8, big));
                out[i] = static_cast<float>(v);
            }
        } else if (kind == 'u' && item == 8) {
            for (size_t i = 0; i < n; ++i) {
                out[i] = static_cast<float>(detail::read_u64_end(p + i * 8, big));
            }
        } else {
            throw std::runtime_error("Unsupported dtype for float32 conversion: " + descr);
        }
        return out;
    }

    std::vector<int8_t> as_int8() const {
        char endian = '=', kind = 0;
        size_t item = 0;
        if (!detail::parse_dtype(descr, endian, kind, item) || kind != 'i' || item != 1) {
            throw std::runtime_error("Expected int8 dtype (|i1), got: " + descr);
        }
        size_t n = numel();
        if (raw.size() < n) throw std::runtime_error("Truncated int8 NPY buffer");
        std::vector<int8_t> out(n);
        if (n > 0) std::memcpy(out.data(), raw.data(), n);
        return out;
    }

    std::vector<int32_t> as_int32() const {
        char endian = '=', kind = 0;
        size_t item = 0;
        if (!detail::parse_dtype(descr, endian, kind, item)) {
            throw std::runtime_error("Invalid NPY descr: " + descr);
        }
        bool big = (endian == '>');
        size_t n = numel();
        if (raw.size() < n * item) {
            throw std::runtime_error("Truncated NPY buffer for dtype " + descr);
        }
        std::vector<int32_t> out(n);
        const uint8_t* p = raw.data();
        if (kind == 'i' && item == 4 && !big) {
            if (n > 0) std::memcpy(out.data(), p, n * sizeof(int32_t));
        } else if (kind == 'i' && item == 4) {
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(detail::read_u32_end(p + i * 4, true));
        } else if (kind == 'i' && item == 2) {
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(static_cast<int16_t>(detail::read_u16_end(p + i * 2, big)));
        } else if (kind == 'i' && item == 8) {
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(static_cast<int64_t>(detail::read_u64_end(p + i * 8, big)));
        } else if (kind == 'i' && item == 1) {
            const int8_t* sp = reinterpret_cast<const int8_t*>(p);
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(sp[i]);
        } else if (kind == 'u' && item == 1) {
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(p[i]);
        } else if (kind == 'u' && item == 2) {
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(detail::read_u16_end(p + i * 2, big));
        } else if (kind == 'u' && item == 4) {
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(detail::read_u32_end(p + i * 4, big));
        } else if (kind == 'b' && item == 1) {
            for (size_t i = 0; i < n; ++i) out[i] = p[i] ? 1 : 0;
        } else {
            throw std::runtime_error("Unsupported dtype for int32 conversion: " + descr);
        }
        return out;
    }

    std::vector<std::string> as_strings() const {
        char endian = '=', kind = 0;
        size_t chars = 0;
        if (!detail::parse_dtype(descr, endian, kind, chars)) {
            throw std::runtime_error("Invalid NPY descr: " + descr);
        }
        bool big = (endian == '>');
        size_t n = numel();
        std::vector<std::string> out;
        out.reserve(n);
        if (kind == 'U') {
            size_t stride = chars * 4;
            if (raw.size() < n * stride) throw std::runtime_error("Truncated U-string NPY buffer");
            for (size_t i = 0; i < n; ++i) {
                const uint8_t* base = raw.data() + i * stride;
                size_t len = chars;
                while (len > 0 && detail::read_u32_end(base + (len - 1) * 4, big) == 0) --len;
                std::string s;
                s.reserve(len);
                for (size_t c = 0; c < len; ++c) {
                    uint32_t cp = detail::read_u32_end(base + c * 4, big);
                    if (cp == 0) continue;
                    if (cp < 0x80u) {
                        s.push_back(static_cast<char>(cp));
                    } else if (cp < 0x800u) {
                        s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    } else if (cp < 0x10000u) {
                        s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                        s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    } else {
                        s.push_back(static_cast<char>(0xF0u | (cp >> 18)));
                        s.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
                        s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    }
                }
                out.push_back(std::move(s));
            }
        } else if (kind == 'S') {
            size_t stride = chars;
            if (raw.size() < n * stride) throw std::runtime_error("Truncated S-string NPY buffer");
            for (size_t i = 0; i < n; ++i) {
                const char* p = reinterpret_cast<const char*>(raw.data() + i * stride);
                size_t len = stride;
                while (len > 0 && p[len - 1] == '\0') --len;
                out.emplace_back(p, len);
            }
        } else {
            throw std::runtime_error("Unsupported dtype for string conversion: " + descr);
        }
        return out;
    }
};

namespace detail {

struct BitReader {
    const uint8_t* data;
    size_t size;
    size_t byte_pos = 0;
    uint64_t bit_buf = 0;
    int bit_cnt = 0;

    void fill(int n) {
        while (bit_cnt < n) {
            uint8_t b = (byte_pos < size) ? data[byte_pos++] : 0;
            bit_buf |= static_cast<uint64_t>(b) << bit_cnt;
            bit_cnt += 8;
        }
    }

    uint32_t read_bits(int n) {
        if (n == 0) return 0;
        fill(n);
        uint32_t v = static_cast<uint32_t>(bit_buf & ((1ULL << n) - 1ULL));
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
        return static_cast<uint16_t>(lo | (hi << 8));
    }

    void copy_aligned_bytes(uint8_t* dst, size_t n) {
        align_byte();
        size_t from_buf = std::min(n, static_cast<size_t>(bit_cnt / 8));
        for (size_t i = 0; i < from_buf; ++i) {
            dst[i] = static_cast<uint8_t>(bit_buf & 0xFFu);
            bit_buf >>= 8;
            bit_cnt -= 8;
        }
        size_t rem = n - from_buf;
        if (rem > 0) {
            if (byte_pos + rem > size) throw std::runtime_error("Truncated DEFLATE stored block");
            std::memcpy(dst + from_buf, data + byte_pos, rem);
            byte_pos += rem;
        }
    }
};

struct HuffTree {
    static constexpr int MAX_BITS = 15;
    std::vector<int> counts;
    std::vector<int> symbols;

    void build(const int* lengths, int num_syms) {
        counts.assign(MAX_BITS + 1, 0);
        for (int i = 0; i < num_syms; ++i) {
            if (lengths[i] < 0 || lengths[i] > MAX_BITS) {
                throw std::runtime_error("Invalid Huffman code length in DEFLATE stream");
            }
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
                int sym_idx = index + (code - first);
                if (sym_idx < 0 || static_cast<size_t>(sym_idx) >= symbols.size()) {
                    throw std::runtime_error("Corrupt Huffman table in DEFLATE stream");
                }
                return symbols[sym_idx];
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
    if (expected_len > 0 && expected_len <= 1024ULL * 1024ULL * 1024ULL) {
        out.reserve(expected_len);
    }

    bool bfinal = false;
    while (!bfinal) {
        bfinal = br.read_bits(1) != 0;
        uint32_t btype = br.read_bits(2);
        if (btype == 0) {
            uint16_t len = br.read_u16_aligned();
            uint16_t nlen = br.read_u16_aligned();
            if ((len ^ 0xFFFFu) != nlen) throw std::runtime_error("DEFLATE stored block len mismatch");
            size_t prev = out.size();
            out.resize(prev + len);
            br.copy_aligned_bytes(out.data() + prev, len);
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
                if (hlit > 286 || hdist > 30) throw std::runtime_error("Invalid DEFLATE header counts");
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
                            if (idx == 0) throw std::runtime_error("Invalid DEFLATE repeat code at start");
                            val = lens[idx - 1];
                            rep = static_cast<int>(br.read_bits(2)) + 3;
                        } else if (sym == 17) {
                            rep = static_cast<int>(br.read_bits(3)) + 3;
                        } else {
                            rep = static_cast<int>(br.read_bits(7)) + 11;
                        }
                        if (idx + rep > hlit + hdist) throw std::runtime_error("DEFLATE code length overflow");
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
                    if (lidx < 0 || lidx >= 29) throw std::runtime_error("Invalid DEFLATE length code");
                    int length = len_base[lidx] + static_cast<int>(br.read_bits(len_extra[lidx]));
                    int didx = dist_tree.decode(br);
                    if (didx < 0 || didx >= 30) throw std::runtime_error("Invalid DEFLATE dist code");
                    size_t dist = static_cast<size_t>(dist_base[didx]) + br.read_bits(dist_extra[didx]);
                    if (dist == 0 || dist > out.size()) throw std::runtime_error("Invalid DEFLATE back-reference distance");
                    size_t pos = out.size() - dist;
                    out.reserve(out.size() + static_cast<size_t>(length));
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

inline void transpose_fortran_to_c(Array& arr) {
    if (!arr.fortran_order || arr.shape.size() < 2) return;
    size_t es = arr.element_size();
    if (es == 0) return;
    size_t n = arr.numel();
    if (n == 0 || arr.raw.size() < n * es) return;

    size_t nd = arr.shape.size();
    std::vector<size_t> f_stride(nd, 1);
    for (size_t d = 1; d < nd; ++d) f_stride[d] = f_stride[d - 1] * arr.shape[d - 1];

    std::vector<uint8_t> reordered(n * es);
    std::vector<size_t> idx(nd, 0);
    for (size_t c_lin = 0; c_lin < n; ++c_lin) {
        size_t f_lin = 0;
        for (size_t d = 0; d < nd; ++d) f_lin += idx[d] * f_stride[d];
        std::memcpy(reordered.data() + c_lin * es, arr.raw.data() + f_lin * es, es);
        for (size_t d = nd; d-- > 0;) {
            if (++idx[d] < arr.shape[d]) break;
            idx[d] = 0;
        }
    }
    arr.raw = std::move(reordered);
    arr.fortran_order = false;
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
        if (size < 12) throw std::runtime_error("Truncated NPY v2/v3 header");
        hdr_len = u32(data + 8);
        hdr_off = 12;
    } else {
        throw std::runtime_error("Unsupported NPY version: " + std::to_string(major));
    }
    if (hdr_off + hdr_len > size) {
        throw std::runtime_error("Truncated NPY header payload");
    }
    std::string hdr(reinterpret_cast<const char*>(data + hdr_off), hdr_len);

    auto find_key = [&](const std::string& key) -> size_t {
        size_t p = hdr.find("'" + key + "'");
        if (p == std::string::npos) p = hdr.find("\"" + key + "\"");
        return p;
    };

    auto extract_str = [&](const std::string& key) -> std::string {
        size_t p = find_key(key);
        if (p == std::string::npos) throw std::runtime_error("Missing key in NPY header: " + key);
        size_t colon = hdr.find(':', p + key.size() + 2);
        if (colon == std::string::npos) throw std::runtime_error("Malformed NPY header for key: " + key);
        size_t q1 = hdr.find_first_of("'\"", colon + 1);
        if (q1 == std::string::npos) throw std::runtime_error("Expected string value in NPY header: " + key);
        char quote = hdr[q1];
        size_t q2 = hdr.find(quote, q1 + 1);
        if (q2 == std::string::npos) throw std::runtime_error("Unterminated string in NPY header: " + key);
        return hdr.substr(q1 + 1, q2 - q1 - 1);
    };

    Array arr;
    arr.descr = extract_str("descr");

    size_t fp = find_key("fortran_order");
    if (fp != std::string::npos) {
        size_t colon = hdr.find(':', fp + 15);
        if (colon != std::string::npos) {
            size_t val_s = hdr.find_first_not_of(" \t\r\n", colon + 1);
            if (val_s != std::string::npos && hdr.compare(val_s, 4, "True") == 0) {
                arr.fortran_order = true;
            }
        }
    }

    size_t sp = find_key("shape");
    if (sp == std::string::npos) throw std::runtime_error("Missing 'shape' in NPY header");
    size_t p1 = hdr.find('(', sp);
    size_t p2 = (p1 == std::string::npos) ? std::string::npos : hdr.find(')', p1 + 1);
    if (p1 == std::string::npos || p2 == std::string::npos) {
        throw std::runtime_error("Malformed 'shape' tuple in NPY header");
    }
    std::string shape_str = hdr.substr(p1 + 1, p2 - p1 - 1);
    size_t i = 0;
    while (i < shape_str.size()) {
        while (i < shape_str.size() && (std::isspace(static_cast<unsigned char>(shape_str[i])) || shape_str[i] == ',')) ++i;
        if (i >= shape_str.size()) break;
        size_t j = i;
        while (j < shape_str.size() && std::isdigit(static_cast<unsigned char>(shape_str[j]))) ++j;
        if (j > i) {
            arr.shape.push_back(static_cast<size_t>(std::stoull(shape_str.substr(i, j - i))));
            i = j;
        } else {
            ++i;
        }
    }

    size_t payload_off = hdr_off + hdr_len;
    arr.raw.assign(data + payload_off, data + size);
    transpose_fortran_to_c(arr);
    return arr;
}

inline std::map<std::string, Array> parse_npz_bytes(const uint8_t* data, size_t sz) {
    if (sz < 22) throw std::runtime_error("Invalid ZIP/NPZ: file too small");

    // Find End of Central Directory (EOCD: 0x06054b50)
    size_t eocd = std::string::npos;
    size_t min_off = (sz > 65557) ? (sz - 65557) : 0;
    for (size_t i = sz - 22;; --i) {
        if (u32(data + i) == 0x06054b50u) {
            uint16_t comment_len = u16(data + i + 20);
            if (i + 22 + comment_len == sz || eocd == std::string::npos) {
                eocd = i;
                if (i + 22 + comment_len == sz) break;
            }
        }
        if (i == min_off) break;
    }
    if (eocd == std::string::npos) throw std::runtime_error("Invalid ZIP/NPZ: EOCD not found");

    uint64_t num_entries = u16(data + eocd + 10);
    uint64_t cd_size = u32(data + eocd + 12);
    uint64_t cd_offset = u32(data + eocd + 16);

    // Check ZIP64 EOCD Locator (0x07064b50) right before EOCD
    if ((num_entries == 0xFFFFu || cd_size == 0xFFFFFFFFu || cd_offset == 0xFFFFFFFFu) && eocd >= 20) {
        size_t loc = eocd - 20;
        if (u32(data + loc) == 0x07064b50u) {
            uint64_t z64_off = u64(data + loc + 8);
            if (z64_off + 56 > sz || u32(data + z64_off) != 0x06064b50u) {
                throw std::runtime_error("Invalid ZIP64 EOCD record");
            }
            num_entries = u64(data + z64_off + 32);
            cd_size = u64(data + z64_off + 40);
            cd_offset = u64(data + z64_off + 48);
        }
    }

    if (cd_offset > sz || cd_offset + cd_size > sz) {
        throw std::runtime_error("Invalid ZIP central directory offset/size");
    }

    std::map<std::string, Array> result;
    size_t p = static_cast<size_t>(cd_offset);
    for (uint64_t idx = 0; idx < num_entries; ++idx) {
        if (p + 46 > sz || u32(data + p) != 0x02014b50u) {
            throw std::runtime_error("Invalid ZIP central directory header");
        }
        uint16_t method = u16(data + p + 10);
        uint64_t comp_sz = u32(data + p + 20);
        uint64_t uncomp_sz = u32(data + p + 24);
        uint16_t name_len = u16(data + p + 28);
        uint16_t extra_len = u16(data + p + 30);
        uint16_t comment_len = u16(data + p + 32);
        uint64_t local_off = u32(data + p + 42);

        if (p + 46 + name_len + extra_len + comment_len > sz) {
            throw std::runtime_error("Truncated ZIP central directory entry");
        }
        std::string name(reinterpret_cast<const char*>(data + p + 46), name_len);

        // Parse ZIP64 extra field (header ID 0x0001) if needed
        const uint8_t* extra = data + p + 46 + name_len;
        size_t ep = 0;
        while (ep + 4 <= extra_len) {
            uint16_t hid = u16(extra + ep);
            uint16_t hsz = u16(extra + ep + 2);
            if (ep + 4 + hsz > extra_len) break;
            if (hid == 0x0001u) {
                size_t zp = ep + 4;
                size_t zend = zp + hsz;
                if (uncomp_sz == 0xFFFFFFFFu && zp + 8 <= zend) {
                    uncomp_sz = u64(extra + zp);
                    zp += 8;
                }
                if (comp_sz == 0xFFFFFFFFu && zp + 8 <= zend) {
                    comp_sz = u64(extra + zp);
                    zp += 8;
                }
                if (local_off == 0xFFFFFFFFu && zp + 8 <= zend) {
                    local_off = u64(extra + zp);
                    zp += 8;
                }
                break;
            }
            ep += 4 + hsz;
        }

        p += 46 + name_len + extra_len + comment_len;

        if (local_off + 30 > sz || u32(data + local_off) != 0x04034b50u) {
            throw std::runtime_error("Invalid ZIP local file header");
        }
        uint16_t l_name_len = u16(data + local_off + 26);
        uint16_t l_extra_len = u16(data + local_off + 28);
        size_t data_off = static_cast<size_t>(local_off) + 30 + l_name_len + l_extra_len;
        if (data_off > sz || comp_sz > sz - data_off) {
            throw std::runtime_error("Truncated ZIP entry data for " + name);
        }
        const uint8_t* comp_data = data + data_off;

        std::vector<uint8_t> npy_bytes;
        if (method == 0) {
            if (uncomp_sz > sz - data_off) throw std::runtime_error("Truncated uncompressed ZIP entry: " + name);
            npy_bytes.assign(comp_data, comp_data + static_cast<size_t>(uncomp_sz));
        } else if (method == 8) {
            npy_bytes = inflate(comp_data, static_cast<size_t>(comp_sz), static_cast<size_t>(uncomp_sz));
        } else {
            throw std::runtime_error("Unsupported ZIP compression method for " + name);
        }

        if (name.size() > 4 && name.substr(name.size() - 4) == ".npy") {
            name = name.substr(0, name.size() - 4);
        }
        result.emplace(std::move(name), parse_npy(npy_bytes.data(), npy_bytes.size()));
    }
    return result;
}

}  // namespace detail

inline Array load_npy(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open NPY file: " + path);
    std::streamsize ssz = f.tellg();
    if (ssz < 0) throw std::runtime_error("Cannot measure NPY file: " + path);
    size_t sz = static_cast<size_t>(ssz);
    f.seekg(0);
    std::vector<uint8_t> buf(sz);
    if (sz > 0) f.read(reinterpret_cast<char*>(buf.data()), ssz);
    return detail::parse_npy(buf.data(), buf.size());
}

inline std::map<std::string, Array> load_npz(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open NPZ file: " + path);
    std::streamsize ssz = f.tellg();
    if (ssz < 0) throw std::runtime_error("Cannot measure NPZ file: " + path);
    size_t sz = static_cast<size_t>(ssz);
    f.seekg(0);
    std::vector<uint8_t> buf(sz);
    if (sz > 0) f.read(reinterpret_cast<char*>(buf.data()), ssz);
    return detail::parse_npz_bytes(buf.data(), buf.size());
}

}  // namespace npz
