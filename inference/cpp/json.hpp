#pragma once

#include <cctype>
#include <fstream>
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
        return (type == Number) ? static_cast<int>(num) : def;
    }

    bool as_bool(bool def = false) const {
        return (type == Bool) ? b : def;
    }
};

class Parser {
    const std::string& s;
    size_t p = 0;

    void skip_ws() {
        while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
    }

    char peek() {
        skip_ws();
        if (p >= s.size()) throw std::runtime_error("Unexpected end of JSON");
        return s[p];
    }

    std::string parse_string() {
        if (s[p] != '"') throw std::runtime_error("Expected '\"'");
        ++p;
        std::string out;
        while (p < s.size()) {
            char c = s[p++];
            if (c == '"') return out;
            if (c == '\\') {
                if (p >= s.size()) throw std::runtime_error("Unterminated escape in JSON string");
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
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    Value parse_number() {
        size_t start = p;
        if (s[p] == '-') ++p;
        while (p < s.size() && (std::isdigit(static_cast<unsigned char>(s[p])) ||
                                s[p] == '.' || s[p] == 'e' || s[p] == 'E' ||
                                s[p] == '+' || s[p] == '-')) {
            ++p;
        }
        Value v;
        v.type = Value::Number;
        v.num = std::stod(s.substr(start, p - start));
        return v;
    }

public:
    explicit Parser(const std::string& src) : s(src) {}

    Value parse_value() {
        char c = peek();
        if (c == '"') {
            Value v;
            v.type = Value::String;
            v.str = parse_string();
            return v;
        }
        if (c == '{') {
            ++p;
            Value v;
            v.type = Value::Object;
            if (peek() == '}') {
                ++p;
                return v;
            }
            while (true) {
                skip_ws();
                std::string k = parse_string();
                if (peek() != ':') throw std::runtime_error("Expected ':' in JSON object");
                ++p;
                v.obj[std::move(k)] = parse_value();
                char sep = peek();
                if (sep == '}') {
                    ++p;
                    break;
                }
                if (sep != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
                ++p;
            }
            return v;
        }
        if (c == '[') {
            ++p;
            Value v;
            v.type = Value::Array;
            if (peek() == ']') {
                ++p;
                return v;
            }
            while (true) {
                v.arr.push_back(parse_value());
                char sep = peek();
                if (sep == ']') {
                    ++p;
                    break;
                }
                if (sep != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
                ++p;
            }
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
        throw std::runtime_error(std::string("Unexpected JSON token: ") + c);
    }
};

inline Value load_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open JSON file: " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    std::string content = ss.str();
    Parser parser(content);
    return parser.parse_value();
}

}  // namespace minijson
