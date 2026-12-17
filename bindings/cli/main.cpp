// Standalone Mikiri MJAI CLI.
// Speaks standard MJAI JSON lines on stdin/stdout (or full analysis JSON with --analyze).
#include "mikiri/core/model.hpp"
#include "mikiri/riichi/mjai_session.hpp"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void print_usage() {
    std::cerr << "Usage: mikiri-cli --model <path.mikiri> --seat <seat> "
                 "--bot <id> "
                 "[--east-only] [--outcome] [--analyze] [--top-k <count>]\n";
}

int32_t parse_strict_i32(const char* s, const char* flag) {
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (!s || *s == '\0' || !end || *end != '\0') {
        throw std::runtime_error(std::string("Invalid integer for ") + flag + ": " + (s ? s : ""));
    }
    return static_cast<int32_t>(v);
}

}  // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
    // Windows supplies native wide paths. Keep the parser and loader on UTF-8.
    const auto argument = [argv](int i) { return std::filesystem::path(argv[i]).u8string(); };
    std::string model_path;
    int32_t seat = 0;
    bool east_only = false;
    int32_t top_k = 8;
    std::string bot;

    bool with_outcome = false;
    bool analyze_mode = false;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argument(i);
            if (arg == "--model" && i + 1 < argc) {
                model_path = argument(++i);
            } else if (arg == "--seat" && i + 1 < argc) {
                seat = parse_strict_i32(argument(++i).c_str(), "--seat");
            } else if (arg == "--east-only") {
                east_only = true;
            } else if (arg == "--bot" && i + 1 < argc) {
                bot = argument(++i);
            } else if (arg == "--top-k" && i + 1 < argc) {
                top_k = parse_strict_i32(argument(++i).c_str(), "--top-k");
                if (top_k <= 0) throw std::runtime_error("--top-k must be positive");
            } else if (arg == "--outcome") {
                with_outcome = true;
            } else if (arg == "--analyze") {
                analyze_mode = true;
            } else if (arg == "--help" || arg == "-h") {
                print_usage();
                return 0;
            } else {
                std::cerr << "Unknown or incomplete argument: " << arg << "\n";
                print_usage();
                return 2;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "mikiri-cli argument error: " << e.what() << "\n";
        return 2;
    }
    if (model_path.empty() || bot.empty()) {
        print_usage();
        return 2;
    }

    try {
        mikiri::riichi::SessionConfig cfg(bot);
        cfg.seat = seat;
        cfg.east_only = east_only;
        cfg.top_k = top_k;
        auto model = mikiri::MikiriModel::load_file(model_path);
        mikiri::riichi::MjaiSession session(model, cfg);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            auto res = session.feed_json(line, with_outcome);
            if (analyze_mode) {
                std::cout << res.to_json() << "\n" << std::flush;
            } else if (res.acted && !res.reply_mjai_json.empty()) {
                std::cout << res.reply_mjai_json << "\n" << std::flush;
            } else {
                std::cout << "{\"type\":\"none\"}\n" << std::flush;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "mikiri-cli error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
