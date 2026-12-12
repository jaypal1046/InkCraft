#pragma once

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace minijson {

struct Value {
    enum Type { Null, Bool, Number, String, Array, Object };
    Type type = Null;
    bool b = false;
    bool is_integer = false;
    int64_t i64 = 0;
    double num = 0.0;
    std::string str;
    std::vector<Value> arr;
    std::map<std::string, Value> obj;

    bool is_null() const { return type == Null; }
    bool is_bool() const { return type == Bool; }
    bool is_number() const { return type == Number; }
    bool is_string() const { return type == String; }
    bool is_array() const { return type == Array; }
    bool is_object() const { return type == Object; }

    bool has(const std::string& k) const {
        return type == Object && obj.find(k) != obj.end();
    }

    const Value& get(const std::string& k) const {
        static const Value null_val;
        if (type != Object) return null_val;
        auto it = obj.find(k);
        return (it == obj.end()) ? null_val : it->second;
    }

    std::string as_string(const std::string& def = "") const {
        return (type == String) ? str : def;
    }

    double as_double(double def = 0.0) const {
        return (type == Number) ? num : def;
    }

    int as_int(int def = 0) const {
        if (type != Number) return def;
        if (is_integer && i64 >= std::numeric_limits<int>::min() && i64 <= std::numeric_limits<int>::max()) {
            return static_cast<int>(i64);
        }
        return static_cast<int>(num);
    }

    int64_t as_int64(int64_t def = 0) const {
        if (type != Number) return def;
        return is_integer ? i64 : static_cast<int64_t>(num);
    }

    bool as_bool(bool def = false) const {
        return (type == Bool) ? b : def;
    }
};

class Parser {
    static constexpr int MAX_DEPTH = 512;
    const std::string& s;
    size_t p = 0;
    int depth = 0;

    bool eof() const { return p >= s.size(); }
    size_t pos() const { return p; }
    char raw_char() const { return s[p]; }
    void advance(size_t n = 1) { p += n; }

    [[noreturn]] void fail(const std::string& msg) const {
        size_t line = 1, col = 1;
        size_t lim = std::min(p, s.size());
        for (size_t i = 0; i < lim; ++i) {
            if (s[i] == '\n') {
                ++line;
                col = 1;
            } else {
                ++col;
            }
        }
        std::ostringstream oss;
        oss << msg << " at line " << line << ", col " << col;
        throw std::runtime_error(oss.str());
    }

    void skip_ws() {
        while (p < s.size()) {
            unsigned char c = static_cast<unsigned char>(s[p]);
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++p;
            else break;
        }
    }

    char peek() {
        skip_ws();
        if (p >= s.size()) fail("Unexpected end of JSON");
        return s[p];
    }

    uint32_t parse_hex4() {
        if (p + 4 > s.size()) fail("Truncated \\uXXXX escape in JSON string");
        uint32_t cp = 0;
        for (int i = 0; i < 4; ++i) {
            unsigned char ch = static_cast<unsigned char>(s[p++]);
            cp <<= 4;
            if (ch >= '0' && ch <= '9') cp |= static_cast<uint32_t>(ch - '0');
            else if (ch >= 'a' && ch <= 'f') cp |= static_cast<uint32_t>(ch - 'a' + 10);
            else if (ch >= 'A' && ch <= 'F') cp |= static_cast<uint32_t>(ch - 'A' + 10);
            else fail("Invalid hex digit in \\uXXXX escape");
        }
        return cp;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    std::string parse_string() {
        if (p >= s.size() || s[p] != '"') fail("Expected '\"'");
        ++p;
        std::string out;
        while (p < s.size()) {
            size_t run_start = p;
            while (p < s.size()) {
                unsigned char uc = static_cast<unsigned char>(s[p]);
                if (uc == '"' || uc == '\\') break;
                if (uc < 0x20u) fail("Unescaped control character in JSON string");
                ++p;
            }
            if (p > run_start) out.append(s.data() + run_start, p - run_start);
            if (p >= s.size()) break;
            char c = s[p++];
            if (c == '"') return out;
            // c == '\\'
            if (p >= s.size()) fail("Unterminated escape in JSON string");
            char e = s[p++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = parse_hex4();
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (p + 2 <= s.size() && s[p] == '\\' && s[p + 1] == 'u') {
                            size_t saved_p = p;
                            p += 2;
                            uint32_t lo = parse_hex4();
                            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            } else {
                                p = saved_p;
                                cp = 0xFFFDu;
                            }
                        } else {
                            cp = 0xFFFDu;
                        }
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        cp = 0xFFFDu;
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    fail(std::string("Invalid escape sequence \\") + e);
            }
        }
        fail("Unterminated JSON string");
    }

    Value parse_number() {
        size_t start = p;
        if (s[p] == '-') ++p;
        if (p >= s.size() || !std::isdigit(static_cast<unsigned char>(s[p]))) {
            fail("Invalid JSON number");
        }
        if (s[p] == '0') {
            ++p;
            if (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) {
                fail("Leading zero in JSON number");
            }
        } else {
            while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) ++p;
        }

        bool has_frac_or_exp = false;
        if (p < s.size() && s[p] == '.') {
            has_frac_or_exp = true;
            ++p;
            if (p >= s.size() || !std::isdigit(static_cast<unsigned char>(s[p]))) {
                fail("Expected digit after decimal point in JSON number");
            }
            while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) ++p;
        }
        if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
            has_frac_or_exp = true;
            ++p;
            if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
            if (p >= s.size() || !std::isdigit(static_cast<unsigned char>(s[p]))) {
                fail("Expected exponent digits in JSON number");
            }
            while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) ++p;
        }

        std::string tok = s.substr(start, p - start);
        Value v;
        v.type = Value::Number;
        char* endptr = nullptr;
        errno = 0;
        v.num = std::strtod(tok.c_str(), &endptr);
        if (endptr != tok.c_str() + tok.size() || (errno == ERANGE && !std::isfinite(v.num))) {
            fail("JSON number out of range: " + tok);
        }
        if (!has_frac_or_exp) {
            errno = 0;
            long long iv = std::strtoll(tok.c_str(), &endptr, 10);
            if (errno == 0 && endptr == tok.c_str() + tok.size()) {
                v.is_integer = true;
                v.i64 = static_cast<int64_t>(iv);
            }
        }
        return v;
    }

    Value parse_value_inner() {
        if (depth >= MAX_DEPTH) fail("Exceeded maximum JSON nesting depth");
        char c = peek();
        if (c == '"') {
            Value v;
            v.type = Value::String;
            v.str = parse_string();
            return v;
        }
        if (c == '{') {
            ++p;
            ++depth;
            Value v;
            v.type = Value::Object;
            if (peek() == '}') {
                ++p;
                --depth;
                return v;
            }
            while (true) {
                skip_ws();
                std::string k = parse_string();
                if (peek() != ':') fail("Expected ':' in JSON object");
                ++p;
                v.obj[std::move(k)] = parse_value_inner();
                char sep = peek();
                if (sep == '}') {
                    ++p;
                    break;
                }
                if (sep != ',') fail("Expected ',' or '}' in JSON object");
                ++p;
            }
            --depth;
            return v;
        }
        if (c == '[') {
            ++p;
            ++depth;
            Value v;
            v.type = Value::Array;
            if (peek() == ']') {
                ++p;
                --depth;
                return v;
            }
            while (true) {
                v.arr.push_back(parse_value_inner());
                char sep = peek();
                if (sep == ']') {
                    ++p;
                    break;
                }
                if (sep != ',') fail("Expected ',' or ']' in JSON array");
                ++p;
            }
            --depth;
            return v;
        }
        if (c == 't' && s.compare(p, 4, "true") == 0) {
            p += 4;
            Value v;
            v.type = Value::Bool;
            v.b = true;
            return v;
        }
        if (c == 'f' && s.compare(p, 5, "false") == 0) {
            p += 5;
            Value v;
            v.type = Value::Bool;
            v.b = false;
            return v;
        }
        if (c == 'n' && s.compare(p, 4, "null") == 0) {
            p += 4;
            return Value{};
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number();
        }
        fail(std::string("Unexpected JSON token: ") + c);
    }

public:
    explicit Parser(const std::string& src) : s(src) {
        if (s.size() >= 3 &&
            static_cast<unsigned char>(s[0]) == 0xEF &&
            static_cast<unsigned char>(s[1]) == 0xBB &&
            static_cast<unsigned char>(s[2]) == 0xBF) {
            p = 3;
        }
    }

    char next_char() { return peek(); }
    void expect(char ch) {
        if (peek() != ch) fail(std::string("Expected '") + ch + "'");
        ++p;
    }
    std::string read_string() {
        skip_ws();
        return parse_string();
    }
    int64_t read_int64() {
        skip_ws();
        Value v = parse_number();
        return v.as_int64();
    }
    bool read_bool() {
        char c = peek();
        if (c == 't' && s.compare(p, 4, "true") == 0) {
            p += 4;
            return true;
        }
        if (c == 'f' && s.compare(p, 5, "false") == 0) {
            p += 5;
            return false;
        }
        fail("Expected boolean");
    }
    void skip_value() {
        if (depth >= MAX_DEPTH) fail("Exceeded maximum JSON nesting depth");
        char c = peek();
        if (c == '"') {
            parse_string();
            return;
        }
        if (c == '{') {
            ++p;
            ++depth;
            if (peek() == '}') {
                ++p;
                --depth;
                return;
            }
            while (true) {
                read_string();
                expect(':');
                skip_value();
                char sep = peek();
                if (sep == '}') {
                    ++p;
                    break;
                }
                if (sep != ',') fail("Expected ',' or '}' while skipping JSON object");
                ++p;
            }
            --depth;
            return;
        }
        if (c == '[') {
            ++p;
            ++depth;
            if (peek() == ']') {
                ++p;
                --depth;
                return;
            }
            while (true) {
                skip_value();
                char sep = peek();
                if (sep == ']') {
                    ++p;
                    break;
                }
                if (sep != ',') fail("Expected ',' or ']' while skipping JSON array");
                ++p;
            }
            --depth;
            return;
        }
        if (c == 't' && s.compare(p, 4, "true") == 0) { p += 4; return; }
        if (c == 'f' && s.compare(p, 5, "false") == 0) { p += 5; return; }
        if (c == 'n' && s.compare(p, 4, "null") == 0) { p += 4; return; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) { parse_number(); return; }
        fail(std::string("Unexpected JSON token: ") + c);
    }

    Value parse_value() {
        return parse_value_inner();
    }

    Value parse_root() {
        Value v = parse_value_inner();
        skip_ws();
        if (p != s.size()) fail("Unexpected trailing characters in JSON");
        return v;
    }
};

inline Value parse(const std::string& content) {
    Parser parser(content);
    return parser.parse_root();
}

inline Value load_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open JSON file: " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse(ss.str());
}

}  // namespace minijson
