// Minimal OpenAI-compatible HTTP server (ARCHITECTURE.md §15, Slice 6).
//
//   ramyainfer serve -m <model.packed|gguf> [--host 127.0.0.1] [--port 8080] [--ctx 4096]
//                    [-t threads] [--speculate] [--mem-mode auto|ram|hybrid|stream] [--isa ...]
//
// Endpoints: GET /health, GET /v1/models, POST /v1/completions, POST /v1/chat/completions.
// Requests are served one at a time on a single model instance. "stream": true sends Server-Sent
// Events ("data: {...}\n\n" ... "data: [DONE]"). Speculative decoding (if enabled) never changes output.

#include "app/server.hpp"

#include "core/json_min.hpp"
#include "core/sampling.hpp"
#include "models/qwen35.hpp"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using SOCKET = int;
#define INVALID_SOCKET (-1)
#define SD_BOTH SHUT_RDWR
inline int closesocket(SOCKET s) { return ::close(s); }
inline int WSAGetLastError() { return errno; }
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace winfer {

namespace {

bool send_all(SOCKET s, std::string_view data) {
    while (!data.empty()) {
        const int n = send(s, data.data(), static_cast<int>((std::min)(data.size(), size_t(1) << 20)), 0);
        if (n <= 0) return false;
        data.remove_prefix(static_cast<size_t>(n));
    }
    return true;
}

void send_response(SOCKET s, int code, const char* status, const std::string& body,
                   const char* ctype = "application/json") {
    std::string h = "HTTP/1.1 " + std::to_string(code) + " " + status + "\r\n";
    h += std::string("Content-Type: ") + ctype + "\r\n";
    h += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    h += "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
    send_all(s, h);
    send_all(s, body);
}

void send_error(SOCKET s, int code, const char* status, const std::string& msg) {
    send_response(s, code, status, "{\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"invalid_request_error\"}}");
}

struct HttpRequest {
    std::string method, path, body;
};

bool read_request(SOCKET s, HttpRequest& req) {
    std::string buf;
    char tmp[8192];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        const int n = recv(s, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > (1u << 20) && hdr_end == std::string::npos) return false;
    }
    const std::string head = buf.substr(0, hdr_end);
    const size_t sp1 = head.find(' ');
    const size_t sp2 = head.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    req.method = head.substr(0, sp1);
    req.path = head.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t content_length = 0;
    size_t pos = head.find("\r\n");
    while (pos != std::string::npos && pos < head.size()) {
        const size_t next = head.find("\r\n", pos + 2);
        std::string line = head.substr(pos + 2, (next == std::string::npos ? head.size() : next) - pos - 2);
        const size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string key = line.substr(0, colon);
            for (auto& c : key) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (key == "content-length") content_length = static_cast<size_t>(std::strtoull(line.c_str() + colon + 1, nullptr, 10));
        }
        pos = next;
    }
    if (content_length > (64u << 20)) return false;
    req.body = buf.substr(hdr_end + 4);
    while (req.body.size() < content_length) {
        const int n = recv(s, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        req.body.append(tmp, static_cast<size_t>(n));
    }
    req.body.resize(content_length);
    return true;
}

std::string get_str(const JsonValue& v, const char* key, const std::string& def = "") {
    const JsonValue* x = v.get(key);
    return (x && x->as_string()) ? *x->as_string() : def;
}
double get_num(const JsonValue& v, const char* key, double def) {
    const JsonValue* x = v.get(key);
    if (!x) return def;
    if (auto d = x->as_double()) return *d;
    return def;
}
bool get_bool(const JsonValue& v, const char* key, bool def) {
    const JsonValue* x = v.get(key);
    if (!x) return def;
    if (auto b = x->as_bool()) return *b;
    return def;
}

// ChatML (Qwen family). enable_thinking=false appends an empty think block, as the Qwen template does.
std::string apply_chatml(const JsonArray& messages, bool enable_thinking) {
    std::string p;
    for (const JsonValue& m : messages) {
        std::string content;
        if (const JsonValue* c = m.get("content")) {
            if (c->as_string()) {
                content = *c->as_string();
            } else if (const JsonArray* parts = c->as_array()) { // [{type:"text", text:"..."}]
                for (const JsonValue& part : *parts) content += get_str(part, "text");
            }
        }
        p += "<|im_start|>" + get_str(m, "role", "user") + "\n" + content + "<|im_end|>\n";
    }
    p += "<|im_start|>assistant\n";
    if (!enable_thinking) p += "<think>\n\n</think>\n\n";
    return p;
}

std::vector<std::string> get_stops(const JsonValue& req) {
    std::vector<std::string> stops;
    if (const JsonValue* st = req.get("stop")) {
        if (st->as_string()) stops.push_back(*st->as_string());
        else if (const JsonArray* a = st->as_array())
            for (const JsonValue& v : *a) if (v.as_string() && !v.as_string()->empty()) stops.push_back(*v.as_string());
    }
    return stops;
}

long long unix_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

struct ServerState {
    Qwen35Model* model = nullptr;
    std::string model_id;
    bool speculate = false;
    uint64_t req_counter = 0;
};

void handle_generate(SOCKET s, ServerState& st, const HttpRequest& req, bool chat) {
    auto jr = parse_json(req.body);
    if (!jr) { send_error(s, 400, "Bad Request", "invalid JSON body"); return; }
    const JsonValue& body = *jr;
    Qwen35Model& model = *st.model;

    std::string prompt;
    if (chat) {
        const JsonValue* msgs = body.get("messages");
        if (!msgs || !msgs->as_array()) { send_error(s, 400, "Bad Request", "'messages' must be an array"); return; }
        bool thinking = true;
        if (const JsonValue* kw = body.get("chat_template_kwargs")) thinking = get_bool(*kw, "enable_thinking", thinking);
        thinking = get_bool(body, "enable_thinking", thinking);
        prompt = apply_chatml(*msgs->as_array(), thinking);
    } else {
        prompt = get_str(body, "prompt");
        if (prompt.empty()) { send_error(s, 400, "Bad Request", "'prompt' must be a non-empty string"); return; }
    }

    SamplerParams sp;
    sp.temperature = static_cast<float>(get_num(body, "temperature", 0.0));
    sp.top_p = static_cast<float>(get_num(body, "top_p", 0.95));
    sp.top_k = static_cast<uint32_t>(get_num(body, "top_k", 40));
    sp.min_p = static_cast<float>(get_num(body, "min_p", 0.05));
    sp.seed = static_cast<uint64_t>(get_num(body, "seed", 0));
    const bool stream = get_bool(body, "stream", false);
    const std::vector<std::string> stops = get_stops(body);

    std::vector<int32_t> ids = model.tokenizer().encode(prompt, true);
    if (ids.empty()) { send_error(s, 400, "Bad Request", "prompt tokenized to nothing"); return; }
    const size_t ctx = model.run_config().max_context;
    if (ids.size() + 1 >= ctx) { send_error(s, 400, "Bad Request", "prompt exceeds the context window"); return; }
    size_t max_tokens = static_cast<size_t>(get_num(body, chat ? "max_completion_tokens" : "max_tokens",
                                                    get_num(body, "max_tokens", 512)));
    max_tokens = (std::max)(size_t(1), (std::min)(max_tokens, ctx - ids.size() - 1));

    const std::string id = std::string(chat ? "chatcmpl-" : "cmpl-") + std::to_string(++st.req_counter);
    const long long created = unix_now();
    const std::string obj = chat ? "chat.completion" : "text_completion";
    std::string text;
    size_t emitted = 0;      // bytes of `text` already streamed
    bool stopped_by_string = false;
    bool client_gone = false;

    if (stream) {
        send_all(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
    }
    auto chunk_json = [&](const std::string& delta, const char* finish) {
        std::string j = "{\"id\":\"" + id + "\",\"object\":\"" + (chat ? "chat.completion.chunk" : "text_completion") +
                        "\",\"created\":" + std::to_string(created) + ",\"model\":\"" + json_escape(st.model_id) +
                        "\",\"choices\":[{\"index\":0,";
        if (chat) j += "\"delta\":{\"content\":\"" + json_escape(delta) + "\"}";
        else      j += "\"text\":\"" + json_escape(delta) + "\"";
        j += std::string(",\"finish_reason\":") + (finish ? std::string("\"") + finish + "\"" : "null") + "}]}";
        return j;
    };

    const int32_t eos = model.tokenizer().eos_id();
    const int32_t im_end = model.tokenizer().im_end_id();
    auto gr = model.generate(ids, max_tokens, st.speculate, sp, [&](int32_t tok) {
        if (stopped_by_string || client_gone) return;
        if (tok == eos || tok == im_end) return;
        text += model.tokenizer().decode_token(tok);
        for (const std::string& stop : stops) {
            const size_t at = text.find(stop, emitted > stop.size() ? emitted - stop.size() : 0);
            if (at != std::string::npos) {
                text.resize(at);
                stopped_by_string = true;
                model.request_stop();
                break;
            }
        }
        if (stream) {
            // Hold back a possible partial stop-string match at the end of the text.
            size_t hold = 0;
            for (const std::string& stop : stops) hold = (std::max)(hold, stop.size() - 1);
            const size_t safe = stopped_by_string ? text.size() : (text.size() > hold ? text.size() - hold : 0);
            if (safe > emitted) {
                if (!send_all(s, "data: " + chunk_json(text.substr(emitted, safe - emitted), nullptr) + "\n\n")) {
                    client_gone = true;
                    model.request_stop();
                }
                emitted = safe;
            }
        }
    });
    if (!gr) {
        if (stream) send_all(s, "data: {\"error\":{\"message\":\"" + json_escape(gr.error().message) + "\"}}\n\n");
        else send_error(s, 500, "Internal Server Error", gr.error().message);
        return;
    }
    const char* finish = (stopped_by_string || gr->stop_reason == 1) ? "stop" : "length";
    if (stream) {
        if (!client_gone) {
            if (text.size() > emitted) send_all(s, "data: " + chunk_json(text.substr(emitted), nullptr) + "\n\n");
            send_all(s, "data: " + chunk_json("", finish) + "\n\ndata: [DONE]\n\n");
        }
        return;
    }
    std::string out = "{\"id\":\"" + id + "\",\"object\":\"" + obj + "\",\"created\":" + std::to_string(created) +
                      ",\"model\":\"" + json_escape(st.model_id) + "\",\"choices\":[{\"index\":0,";
    if (chat) out += "\"message\":{\"role\":\"assistant\",\"content\":\"" + json_escape(text) + "\"}";
    else      out += "\"text\":\"" + json_escape(text) + "\"";
    out += std::string(",\"finish_reason\":\"") + finish + "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(ids.size()) +
           ",\"completion_tokens\":" + std::to_string(gr->generated_tokens) +
           ",\"total_tokens\":" + std::to_string(ids.size() + gr->generated_tokens) + "},\"timings\":{\"prompt_per_second\":" +
           std::to_string(gr->prefill_tps) + ",\"predicted_per_second\":" + std::to_string(gr->decode_tps) + "}}";
    send_response(s, 200, "OK", out);
}

void handle_client(SOCKET s, ServerState& st) {
    HttpRequest req;
    if (!read_request(s, req)) return;
    const size_t q = req.path.find('?');
    const std::string path = (q == std::string::npos) ? req.path : req.path.substr(0, q);
    std::fprintf(stderr, "[serve] %s %s (%zu B)\n", req.method.c_str(), path.c_str(), req.body.size());
    if (req.method == "OPTIONS") {
        send_all(s, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\n"
                    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n");
    } else if (req.method == "GET" && path == "/health") {
        send_response(s, 200, "OK", "{\"status\":\"ok\"}");
    } else if (req.method == "GET" && path == "/v1/models") {
        send_response(s, 200, "OK", "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(st.model_id) +
                                    "\",\"object\":\"model\",\"owned_by\":\"ramyainfer\"}]}");
    } else if (req.method == "POST" && path == "/v1/completions") {
        handle_generate(s, st, req, false);
    } else if (req.method == "POST" && path == "/v1/chat/completions") {
        handle_generate(s, st, req, true);
    } else {
        send_error(s, 404, "Not Found", "unknown endpoint " + path);
    }
}

} // namespace

int run_server(const ServeOptions& opt) {
    Qwen35RunConfig rcfg;
    rcfg.max_context = opt.max_context;
    rcfg.threads = opt.threads;
    rcfg.max_isa = opt.max_isa;
    rcfg.mem_mode = opt.mem_mode;
    Qwen35Model model;
    auto lr = model.load(opt.model_path, rcfg);
    if (!lr) {
        std::fprintf(stderr, "Load failed: %s\n", lr.error().message.c_str());
        return 1;
    }
    ServerState st;
    st.model = &model;
    st.speculate = opt.speculate;
    st.model_id = opt.model_id;

#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) { std::fprintf(stderr, "WSAStartup failed\n"); return 1; }
#else
    auto WSACleanup = [] {};
#endif
    SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (ls == INVALID_SOCKET) { std::fprintf(stderr, "socket() failed\n"); WSACleanup(); return 1; }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(opt.port);
    if (inet_pton(AF_INET, opt.host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "Invalid --host %s\n", opt.host.c_str());
        closesocket(ls); WSACleanup(); return 1;
    }
    if (bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(ls, 16) != 0) {
        std::fprintf(stderr, "Cannot listen on %s:%u (error %d)\n", opt.host.c_str(), opt.port, WSAGetLastError());
        closesocket(ls); WSACleanup(); return 1;
    }
    std::fprintf(stderr, "[serve] %s loaded (%s, %.1f ms). Listening on http://%s:%u (OpenAI-compatible /v1)\n",
                 st.model_id.c_str(), model.load_stats().active_mem_mode.c_str(), model.load_stats().load_ms,
                 opt.host.c_str(), opt.port);
    for (;;) {
        SOCKET cs = accept(ls, nullptr, nullptr);
        if (cs == INVALID_SOCKET) continue;
        handle_client(cs, st);
        shutdown(cs, SD_BOTH);
        closesocket(cs);
    }
}

} // namespace winfer
