// Minimal zero-dependency strict JSON parser for Mikiri contracts and MJAI events.
#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mikiri {

struct JsonValue {
    enum class Kind { Null, Bool, Number, String, Array, Object };

    Kind kind = Kind::Null;
    bool bool_val = false;
    double num_val = 0.0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::map<std::string, JsonValue> obj_val;

    bool is_null() const { return kind == Kind::Null; }
    bool is_bool() const { return kind == Kind::Bool; }
    bool is_number() const { return kind == Kind::Number; }
    bool is_string() const { return kind == Kind::String; }
    bool is_array() const { return kind == Kind::Array; }
    bool is_object() const { return kind == Kind::Object; }

    bool as_bool(const char* ctx = "json") const {
        if (kind != Kind::Bool) throw std::runtime_error(std::string(ctx) + ": expected bool");
        return bool_val;
    }

    int64_t as_i64(const char* ctx = "json") const {
        if (kind != Kind::Number || !std::isfinite(num_val) || std::floor(num_val) != num_val) {
            throw std::runtime_error(std::string(ctx) + ": expected integer");
        }
        return static_cast<int64_t>(num_val);
    }

    int32_t as_i32(const char* ctx = "json") const {
        int64_t v = as_i64(ctx);
        if (v < INT32_MIN || v > INT32_MAX) throw std::runtime_error(std::string(ctx) + ": int32 overflow");
        return static_cast<int32_t>(v);
    }

    double as_double(const char* ctx = "json") const {
        if (kind != Kind::Number || !std::isfinite(num_val)) {
            throw std::runtime_error(std::string(ctx) + ": expected finite number");
        }
        return num_val;
    }

    const std::string& as_string(const char* ctx = "json") const {
        if (kind != Kind::String) throw std::runtime_error(std::string(ctx) + ": expected string");
        return str_val;
    }

    const std::vector<JsonValue>& as_array(const char* ctx = "json") const {
        if (kind != Kind::Array) throw std::runtime_error(std::string(ctx) + ": expected array");
        return arr_val;
    }

    const std::map<std::string, JsonValue>& as_object(const char* ctx = "json") const {
        if (kind != Kind::Object) throw std::runtime_error(std::string(ctx) + ": expected object");
        return obj_val;
    }

    bool has(const std::string& key) const {
        return kind == Kind::Object && obj_val.find(key) != obj_val.end();
    }

    const JsonValue& at(const std::string& key) const {
        if (kind != Kind::Object) throw std::runtime_error("json: expected object for key '" + key + "'");
        auto it = obj_val.find(key);
        if (it == obj_val.end()) throw std::runtime_error("json: missing required key '" + key + "'");
        return it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view input) : s_(input), pos_(0) {}

    JsonValue parse() {
        skip_ws();
        JsonValue v = parse_value();
        skip_ws();
        if (pos_ != s_.size()) throw std::runtime_error("json: trailing characters");
        return v;
    }

private:
    std::string_view s_;
    size_t pos_;

    void skip_ws() {
        while (pos_ < s_.size()) {
            char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    char peek() const {
        if (pos_ >= s_.size()) throw std::runtime_error("json: unexpected end of input");
        return s_[pos_];
    }

    JsonValue parse_value() {
        skip_ws();
        char c = peek();
        if (c == 'n') return parse_null();
        if (c == 't' || c == 'f') return parse_bool();
        if (c == '"') return parse_string_val();
        if (c == '[') return parse_array();
        if (c == '{') return parse_object();
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error("json: unexpected token");
    }

    JsonValue parse_null() {
        if (s_.substr(pos_, 4) != "null") throw std::runtime_error("json: invalid null");
        pos_ += 4;
        return JsonValue{};
    }

    JsonValue parse_bool() {
        JsonValue v;
        v.kind = JsonValue::Kind::Bool;
        if (s_.substr(pos_, 4) == "true") {
            v.bool_val = true;
            pos_ += 4;
            return v;
        }
        if (s_.substr(pos_, 5) == "false") {
            v.bool_val = false;
            pos_ += 5;
            return v;
        }
        throw std::runtime_error("json: invalid bool");
    }

    uint32_t parse_utf16_unit() {
        if (s_.size() - pos_ < 4) throw std::runtime_error("json: invalid \\u escape");
        uint32_t unit = 0;
        for (int i = 0; i < 4; ++i) {
            const char h = s_[pos_++];
            unit <<= 4;
            if (h >= '0' && h <= '9') unit |= static_cast<uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') unit |= static_cast<uint32_t>(10 + h - 'a');
            else if (h >= 'A' && h <= 'F') unit |= static_cast<uint32_t>(10 + h - 'A');
            else throw std::runtime_error("json: bad hex in \\u escape");
        }
        return unit;
    }

    uint32_t parse_unicode_escape() {
        const uint32_t first = parse_utf16_unit();
        if (first < 0xD800 || first > 0xDFFF) return first;
        if (first >= 0xDC00) throw std::runtime_error("json: unexpected low surrogate");
        if (s_.substr(pos_, 2) != "\\u") throw std::runtime_error("json: missing low surrogate");
        pos_ += 2;
        const uint32_t low = parse_utf16_unit();
        if (low < 0xDC00 || low > 0xDFFF) throw std::runtime_error("json: invalid low surrogate");
        return 0x10000 + ((first - 0xD800) << 10) + (low - 0xDC00);
    }

    std::string parse_string() {
        if (peek() != '"') throw std::runtime_error("json: expected '\"'");
        ++pos_;
        std::string out;
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20) throw std::runtime_error("json: control char in string");
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= s_.size()) throw std::runtime_error("json: unterminated escape");
            char esc = s_[pos_++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    const uint32_t cp = parse_unicode_escape();
                    if (cp < 0x80) {
                        out.push_back(static_cast<char>(cp));
                    } else if (cp < 0x800) {
                        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else if (cp < 0x10000) {
                        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default:
                    throw std::runtime_error("json: unknown escape");
            }
        }
        throw std::runtime_error("json: unterminated string");
    }

    JsonValue parse_string_val() {
        JsonValue v;
        v.kind = JsonValue::Kind::String;
        v.str_val = parse_string();
        return v;
    }

    JsonValue parse_number() {
        size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            throw std::runtime_error("json: invalid number");
        }
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                throw std::runtime_error("json: invalid fractional number");
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                throw std::runtime_error("json: invalid exponent");
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        std::string tmp(s_.substr(start, pos_ - start));
        char* end_ptr = nullptr;
        double val = std::strtod(tmp.c_str(), &end_ptr);
        if (end_ptr != tmp.c_str() + tmp.size() || !std::isfinite(val)) {
            throw std::runtime_error("json: failed to parse finite number");
        }
        JsonValue v;
        v.kind = JsonValue::Kind::Number;
        v.num_val = val;
        return v;
    }

    JsonValue parse_array() {
        ++pos_;  // '['
        JsonValue v;
        v.kind = JsonValue::Kind::Array;
        skip_ws();
        if (peek() == ']') {
            ++pos_;
            return v;
        }
        while (true) {
            v.arr_val.push_back(parse_value());
            skip_ws();
            char c = peek();
            if (c == ']') {
                ++pos_;
                return v;
            }
            if (c != ',') throw std::runtime_error("json: expected ',' or ']'");
            ++pos_;
        }
    }

    JsonValue parse_object() {
        ++pos_;  // '{'
        JsonValue v;
        v.kind = JsonValue::Kind::Object;
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            return v;
        }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (peek() != ':') throw std::runtime_error("json: expected ':'");
            ++pos_;
            JsonValue val = parse_value();
            v.obj_val.emplace(std::move(key), std::move(val));
            skip_ws();
            char c = peek();
            if (c == '}') {
                ++pos_;
                return v;
            }
            if (c != ',') throw std::runtime_error("json: expected ',' or '}'");
            ++pos_;
        }
    }
};

inline JsonValue parse_json(std::string_view input) {
    return JsonParser(input).parse();
}

}  // namespace mikiri
