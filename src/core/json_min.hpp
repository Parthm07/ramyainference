#pragma once

#include "core/types.hpp"
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace winfer {

struct JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::map<std::string, JsonValue, std::less<>>;

struct JsonValue {
    using Storage = std::variant<std::nullptr_t, bool, int64_t, double, std::string, JsonArray, JsonObject>;
    Storage data;

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_bool() const { return std::holds_alternative<bool>(data); }
    bool is_int() const { return std::holds_alternative<int64_t>(data); }
    bool is_double() const { return std::holds_alternative<double>(data); }
    bool is_string() const { return std::holds_alternative<std::string>(data); }
    bool is_array() const { return std::holds_alternative<JsonArray>(data); }
    bool is_object() const { return std::holds_alternative<JsonObject>(data); }

    const JsonObject* as_object() const { return std::get_if<JsonObject>(&data); }
    const JsonArray* as_array() const { return std::get_if<JsonArray>(&data); }
    const std::string* as_string() const { return std::get_if<std::string>(&data); }
    std::optional<int64_t> as_int() const {
        if (auto p = std::get_if<int64_t>(&data)) return *p;
        if (auto p = std::get_if<double>(&data)) return static_cast<int64_t>(*p);
        return std::nullopt;
    }
    std::optional<double> as_double() const {
        if (auto p = std::get_if<double>(&data)) return *p;
        if (auto p = std::get_if<int64_t>(&data)) return static_cast<double>(*p);
        return std::nullopt;
    }
    std::optional<bool> as_bool() const {
        if (auto p = std::get_if<bool>(&data)) return *p;
        return std::nullopt;
    }

    const JsonValue* get(std::string_view key) const {
        auto obj = as_object();
        if (!obj) return nullptr;
        auto it = obj->find(key);
        return it == obj->end() ? nullptr : &it->second;
    }
};

Result<JsonValue> parse_json(std::string_view input);
std::string dump_json(const JsonValue& v);
std::string json_escape(std::string_view s);

} // namespace winfer
