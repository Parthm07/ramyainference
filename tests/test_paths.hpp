#pragma once

// Model locations for the real-model tests. RI_MODELS_DIR overrides the folder (e.g. on Linux / Colab);
// the defaults keep the original Windows dev-box layout and use ./models elsewhere.
#include <cstdlib>
#include <deque>
#include <string>

inline const wchar_t* model_file(const wchar_t* name) {
    static std::deque<std::wstring> keep; // stable c_str() storage for the life of the test
    std::wstring dir;
    if (const char* env = std::getenv("RI_MODELS_DIR"); env && *env) {
        for (const char* p = env; *p; ++p) dir.push_back(static_cast<wchar_t>(static_cast<unsigned char>(*p)));
        if (dir.back() != L'/' && dir.back() != L'\\') dir.push_back(L'/');
    } else {
#ifdef _WIN32
        dir = L"C:\\Users\\suyash\\Downloads\\ramyainference\\models\\";
#else
        dir = L"models/";
#endif
    }
    keep.push_back(dir + name);
    return keep.back().c_str();
}
