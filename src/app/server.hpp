#pragma once

#include "jit_x86/cpu_probe.hpp"
#include "models/qwen35.hpp"

#include <cstdint>
#include <string>

namespace winfer {

struct ServeOptions {
    std::wstring  model_path;
    std::string   model_id = "ramyainfer";
    std::string   host = "127.0.0.1";
    uint16_t      port = 8080;
    uint32_t      max_context = 4096;
    uint32_t      threads = 0;
    bool          speculate = false;
    IsaTier       max_isa = IsaTier::AVX10_2;
    Qwen35MemMode mem_mode = Qwen35MemMode::Auto;
};

// Runs the OpenAI-compatible HTTP server until the process is killed. Returns non-zero on startup failure.
int run_server(const ServeOptions& opt);

} // namespace winfer
