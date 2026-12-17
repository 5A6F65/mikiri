#include "mikiri/riichi/mjai_session.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#elif !defined(__EMSCRIPTEN__)
#include <dlfcn.h>
#endif

namespace mikiri::riichi {
namespace {
std::filesystem::path config_file() {
#ifdef __EMSCRIPTEN__
    return "/mikiri.json";
#else
    // Anchor to this library (or the statically linked CLI), never the caller's cwd.
    static const char anchor = 0;
#ifdef _WIN32
    HMODULE module;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&anchor), &module))
        throw std::runtime_error("mikiri: cannot locate module");
    std::wstring path(256, L'\0');
    for (;;) {
        DWORD size = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
        if (!size) throw std::runtime_error("mikiri: cannot locate module path");
        if (size < path.size()) {
            path.resize(size);
            break;
        }
        path.resize(path.size() * 2);
    }
#else
    Dl_info info{};
    if (!dladdr(&anchor, &info)) throw std::runtime_error("mikiri: cannot locate module");
    const auto path = info.dli_fname;
#endif
    return std::filesystem::canonical(path).parent_path() / "mikiri.json";
#endif
}

using Bots = std::map<std::string, std::map<std::string, std::array<int32_t, 4>>>;
Bots read_bots() {
    std::ifstream input(config_file());
    if (!input) throw std::runtime_error("mikiri: cannot open mikiri.json");
    const auto json = parse_json(std::string(std::istreambuf_iterator<char>(input), {}));
    Bots bots;
    for (int players : {3, 4}) {
        auto key = std::to_string(players);
        for (const auto& [id, values] : json.at(key).as_object()) {
            const auto& row = values.as_array();
            if (row.size() != static_cast<size_t>(players))
                throw std::runtime_error("mikiri: wrong bot dimensions in mikiri.json");
            auto& weights = bots[key][id];
            for (int i = 0; i < players; ++i) weights[i] = row[i].as_i32();
        }
    }
    return bots;
}
const Bots& bots() {
    static const auto config = read_bots();
    return config;
}
}  // namespace

const char* bot_id(int32_t players, size_t index) {
    const auto& table = bots().at(std::to_string(players));
    return index < table.size() ? std::next(table.begin(), index)->first.c_str() : nullptr;
}

void load_bots() { (void)bots(); }

std::array<int32_t, 4> bot_weights(int32_t players, const std::string& id) {
    const auto& table = bots().at(std::to_string(players));
    const auto bot = table.find(id);
    if (bot == table.end()) throw std::runtime_error("mikiri: unknown bot for table in mikiri.json");
    return bot->second;
}
}  // namespace mikiri::riichi
