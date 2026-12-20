// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — app
// Role: Entry point: a native window (WebKitGTK, WebView2, WKWebView through WebFront) or --headless, the HTTP server alone, which a window that cannot open falls back to; routes /v1 to the API.
// Thread: main thread, plus one worker per API exchange | Alloc: heap
// LLM: Sees only Api.hpp: WebFront is header-only and must not be scanned as a module with GCC 16 (webfront_disable_module_scan)

#include "Api.hpp"

#include <AppUI.hpp>
#include <webfront/WebFront.hpp>

#include <atomic>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX   // whatever the headers above pulled in, std::min and std::max stay functions
#endif
#include <windows.h>
#endif

namespace {

/// The server alone: nothing is opened on this machine.
struct HeadlessFrontend {
    static constexpr webfront::frontend::Action action = webfront::frontend::Action::keepServerRunning;
    static void                                 initialize() {}
    static void                                 open(std::string_view, std::string_view) {}
    static void                                 launch(std::string_view, std::string_view, std::string_view) {}
};

#if defined(WEBFRONT_NATIVE_WINDOW)
using WindowFrontend = webfront::frontend::NativeWebViewFrontend;
#else
using WindowFrontend = webfront::frontend::DefaultBrowserFrontend;
#endif

template <typename Frontend>
using App = webfront::BasicWF<webfront::NetProvider, webfront::fs::DocumentRootFirstFSWith<lmui::AppUI>, webfront::http::DefaultBuffersPolicy, Frontend>;

/// Joins the page to the services: one generic asynchronous call, and the telemetry stream.
template <typename A>
void bind(A& app) {
    // The result of a call comes back as an event carrying the id the page chose: the services never run on the
    // server thread, which stays free for every connected browser.
    auto onResult = std::make_shared<decltype(app.broadcast("lmui.onResult"))>(app.broadcast("lmui.onResult"));
    app.cppFunction("lm.call", [onResult](const std::string& id, const std::string& method, const std::string& arguments) {
        lm::api::call(method, arguments, [onResult, id](const std::string& json) { (*onResult)(id, json); });
        return true;
    });
    auto onTelemetry = std::make_shared<decltype(app.broadcast("lmui.onTelemetry"))>(app.broadcast("lmui.onTelemetry", {.maxPendingWrites = 2}));
    lm::api::onTelemetry([onTelemetry](const std::string& json) { (*onTelemetry)(json); });
    auto onGeneration = std::make_shared<decltype(app.broadcast("lmui.onGeneration"))>(app.broadcast("lmui.onGeneration"));
    lm::api::onGeneration([onGeneration](const std::string& json) { (*onGeneration)(json); });
}

/// A request of the OpenAI-compatible API in flight: the services answer on a thread of their own and the server pulls the
/// pieces from the queue, one chunk of the body at a time, so that a stream leaves as the model speaks. Destroying it (the
/// answer is complete, or the client left) cancels the generation and waits for it.
/// Set when the server is going down: a generation blocked on a client that does not read leaves.
inline std::atomic<bool> exchangesClosing{false};

struct ApiExchange {
    std::mutex              mutex;
    std::condition_variable wake;
    std::deque<std::string> chunks;
    std::string             current, contentType;
    int                     status    = 200;
    bool                    began     = false;
    bool                    finished  = false;
    std::atomic<bool>       cancelled{false};
    std::thread             worker;

    ~ApiExchange() {
        {
            const std::scoped_lock lock(mutex);
            cancelled = true;
        }
        wake.notify_all();
        if (worker.joinable()) worker.join();
    }
};

/// The routes of the API: /v1/models and /v1/chat/completions.
template <typename A>
auto bindApi(A& app) {
    constexpr std::size_t maxBody = std::size_t{64} << 20;   // a long prompt is a long body
    return app.addRoute(
        "/v1/",
        [](const webfront::http::RouteRequest& route) {
            lm::api::HttpRequest request;
            request.method = std::string(route.request.getMethodName());
            request.path   = std::string(route.path);
            request.body   = std::string(route.body);
            request.host   = route.request.getHeaderValue("Host").value_or("");
            request.origin = route.request.getHeaderValue("Origin").value_or("");
            request.authorization = route.request.getHeaderValue("Authorization").value_or("");
            std::transform(request.method.begin(), request.method.end(), request.method.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });

            auto exchange        = std::make_shared<ApiExchange>();
            request.clientGone   = [x = exchange.get()] { return x->cancelled.load(); };
            // The ticket is taken here, on the thread of the server: shutdown waits for the server's threads, then for the tickets.
            exchange->worker = std::thread([x = exchange.get(), request = std::move(request), ticket = lm::api::admitHttp()] {
                if (!ticket) {
                    {
                        const std::scoped_lock lock(x->mutex);
                        x->status      = 503;
                        x->contentType = "application/json";
                        x->chunks.push_back(R"({"error":{"message":"the server is stopping","type":"server_error","param":null,"code":null}})");
                        x->began       = true;
                        x->finished    = true;
                    }
                    x->wake.notify_all();
                    return;
                }
                lm::api::handleHttp(
                    request,
                    [x](int status, const std::string& contentType) {
                        {
                            const std::scoped_lock lock(x->mutex);
                            x->status      = status;
                            x->contentType = contentType;
                            x->began       = true;
                        }
                        x->wake.notify_all();
                    },
                    [x](const std::string& bytes) {
                        std::unique_lock lock(x->mutex);
                        while (!x->wake.wait_for(lock, std::chrono::milliseconds(100), [&] { return x->cancelled || x->chunks.size() < 64; }))   // the client reads slower than the model speaks
                            if (exchangesClosing) return false;
                        if (x->cancelled || exchangesClosing) return false;
                        x->chunks.push_back(bytes);
                        lock.unlock();
                        x->wake.notify_all();
                        return true;
                    });
                {
                    const std::scoped_lock lock(x->mutex);
                    x->began    = true;
                    x->finished = true;
                }
                x->wake.notify_all();
            });

            std::unique_lock lock(exchange->mutex);
            exchange->wake.wait(lock, [&] { return exchange->began; });
            const bool streaming = exchange->contentType == "text/event-stream";
            // A short answer (the list of models, an error) goes out with its length. A generation does not wait for its end:
            // its answer starts now, and while the model works the server sends what keeps the connection warm and shows
            // that the client is still there (an SSE comment, or the blanks a JSON document may start with), so that a client
            // that goes, or times out, stops the generation.
            if (!streaming) exchange->wake.wait_for(lock, std::chrono::milliseconds(20), [&] { return exchange->finished; });
            const bool complete = !streaming && exchange->finished;
            webfront::http::RouteReply reply;
            reply.status = static_cast<webfront::http::Response::StatusCode>(exchange->status);
            reply.headers.emplace_back("Content-Type", exchange->contentType.empty() ? "application/json" : exchange->contentType);
            reply.headers.emplace_back("Cache-Control", "no-cache");
            if (streaming) reply.headers.emplace_back("X-Accel-Buffering", "no");
            if (complete) {
                std::uint64_t length = 0;
                for (const auto& chunk : exchange->chunks) length += chunk.size();
                reply.contentLength = length;
            }
            lock.unlock();
            reply.body = [exchange, streaming](std::span<char> out) -> std::size_t {
                std::unique_lock guard(exchange->mutex);
                const bool       ready = exchange->wake.wait_for(guard, std::chrono::seconds(5), [&] { return !exchange->current.empty() || !exchange->chunks.empty() || exchange->finished; });
                if (!ready) exchange->current = streaming ? ": keep-alive\n\n" : " ";
                if (exchange->current.empty() && !exchange->chunks.empty()) {
                    exchange->current = std::move(exchange->chunks.front());
                    exchange->chunks.pop_front();
                    exchange->wake.notify_all();
                }
                const auto count = std::min(out.size(), exchange->current.size());
                std::copy_n(exchange->current.data(), count, out.data());
                exchange->current.erase(0, count);
                return count;
            };
            return reply;
        },
        webfront::http::RouteOptions{.postBodyLimit = maxBody});
}

std::atomic<bool> interrupted{false};

bool isLocalAddress(const std::string& address) {
    return address == "127.0.0.1" || address == "localhost" || address == "::1";
}

void usage() {
    std::puts("LocalMind " LOCALMIND_VERSION_TEXT " - local inference on everyday hardware\n"
              "\n"
              "  localmind                      open the interface in a native window\n"
              "  localmind --headless           serve the interface for a web browser (http://127.0.0.1:9002/)\n"
              "\n"
              "  --port <n>                     port of the interface (default 9002, then a free one)\n"
              "  --address <a>                  listening address in headless mode (default 127.0.0.1)\n"
              "  --allow-origin <url>           origin allowed to reach the interface remotely, e.g. http://host:9002\n"
              "  --models <dir>                 where downloaded models are stored\n"
              "  --api-token <token>            bearer token the OpenAI-compatible API (/v1) requires (or LOCALMIND_API_TOKEN);\n"
              "                                 beyond the local machine one is required, and made up when none is given\n"
              "  --tools-dir <dir>              the folder the built-in tools may list and read, each call once you approve it\n"
              "  --mock-model <tekken.json>     serve a scripted model instead of loading one (development, tests)\n"
              "  --ui <dir>                     serve the interface files from a directory (development)\n"
              "\n"
              "  --run <owner/name> --prompt <text>   answer one prompt in the terminal with a local model\n"
              "      [--system <text>] [--effort low|high|max] [--max-tokens n] [--temperature t] [--seed n]\n"
              "      [--image <file>]                  a PNG or JPEG image shown with the prompt (repeatable)\n"
              "      [--threads n] [--full-precision] [--cpu | --gpu <vulkan index>]\n"
              "      [--mtp auto|on|off]        multi-token prediction (default: as the placement plan says)\n"
              "      [--no-prefetch]            start the routed experts after the mixer of their block, not beside it\n"
              "      [--int8-experts]           integer W4A8 products for the routed experts (the outputs differ; default:\n"
              "                                 the float reference)\n"
              "      [--vram <GiB>]             device memory given to the weights (default: what is free)\n"
              "      [--expert-ram <GiB>]       read the routed experts with direct I/O into this much memory (0: map the\n"
              "                                 files; default: as the placement plan says)\n"
              "\n"
              "  --probe                        print the hardware inventory as JSON and exit\n"
              "  --bench                        run the throughput probes (memory, PCIe, SSD), print them and exit\n"
              "  --local                        print the local models and their placement and exit\n"
              "  --inspect <owner/name>         print the content and the placement of a hub repository and exit");
}

}   // namespace

int main(int argc, char** argv) {
#if defined(_WIN32)
    // The manifest makes the process speak UTF-8; a console has its own code page, given back on the way out.
    static const struct Utf8Console {
        UINT previous = GetConsoleOutputCP();
        Utf8Console() { SetConsoleOutputCP(CP_UTF8); }
        ~Utf8Console() { SetConsoleOutputCP(previous); }
    } utf8Console;
#endif
    const std::vector<std::string_view> arguments(argv + 1, argv + argc);
    bool                                headless = false;
    std::string                         port, address, origin, ui, oneShot, oneShotArguments = "{}";
    lm::api::Options                    options;
    lm::api::RunOptions                 run;
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        const auto& a    = arguments[i];
        const auto  next = [&]() -> std::string {
            if (i + 1 >= arguments.size()) {
                std::fprintf(stderr, "localmind: %.*s needs a value\n", static_cast<int>(a.size()), a.data());
                std::exit(2);
            }
            return std::string(arguments[++i]);
        };
        if (a == "--headless") headless = true;
        else if (a == "--port") port = next();
        else if (a == "--address") address = next();
        else if (a == "--allow-origin") origin = next();
        else if (a == "--models") options.modelsDirectory = next();
        else if (a == "--api-token") options.apiToken = next();
        else if (a == "--mock-model") options.mockTokenizer = next();
        else if (a == "--tools-dir") options.toolsDirectory = next();
        else if (a == "--ui") ui = next();
        else if (a == "--probe") oneShot = "hardware";
        else if (a == "--bench") oneShot = "bench";
        else if (a == "--local") oneShot = "local";
        else if (a == "--run") run.repository = next();
        else if (a == "--prompt") run.prompt = next();
        else if (a == "--system") run.system = next();
        else if (a == "--image") run.images.push_back(next());
        else if (a == "--effort") run.reasoningEffort = next();
        else if (a == "--max-tokens") run.maxTokens = static_cast<unsigned>(std::stoul(next()));
        else if (a == "--temperature") run.temperature = std::stof(next());
        else if (a == "--seed") run.seed = std::stoull(next());
        else if (a == "--threads") run.threads = static_cast<unsigned>(std::stoul(next()));
        else if (a == "--full-precision") run.trainedQuantization = false;
        else if (a == "--cpu") run.gpu = -1;
        else if (a == "--gpu") run.gpu = std::stoi(next());
        else if (a == "--no-prefetch") run.prefetch = false;
        else if (a == "--int8-experts") run.integerExperts = true;
        else if (a == "--vram") run.vramGiB = std::max(0.0, std::stod(next()));
        else if (a == "--expert-ram") run.expertArenaGiB = std::max(0.0, std::stod(next()));
        else if (a == "--mtp") {
            const auto value = next();
            if (value != "auto" && value != "on" && value != "off") {
                std::fprintf(stderr, "localmind: --mtp takes auto, on or off\n");
                return 2;
            }
            run.drafter = value == "on" ? 1 : value == "off" ? 0 : -1;
        }
        else if (a == "--inspect") {
            oneShot          = "inspect";
            oneShotArguments = "{\"repository\":\"" + next() + "\"}";
        }
        else {
            usage();
            return a == "--help" || a == "-h" ? 0 : 2;
        }
    }

    const bool serving = run.repository.empty() && oneShot.empty();
#if defined(__linux__)
    // No display server (SSH session, container): the window cannot exist, the browser interface can.
    if (serving && !headless && std::getenv("DISPLAY") == nullptr && std::getenv("WAYLAND_DISPLAY") == nullptr) {
        std::puts("LocalMind: no display found, starting in headless mode.");
        headless = true;
    }
#endif

    // Anything that is not the local machine reaches the API with the access token: the one given, else one made up and shown.
    if (options.apiToken.empty()) options.apiToken = (std::getenv("LOCALMIND_API_TOKEN") ? std::getenv("LOCALMIND_API_TOKEN") : "");
    options.remote = serving && headless && !address.empty() && !isLocalAddress(address);
    if (options.remote && options.apiToken.empty()) {
        std::random_device random;
        char               token[33];
        for (int i = 0; i < 4; ++i) std::snprintf(token + 8 * i, 9, "%08x", random());
        options.apiToken = token;
        std::printf("LocalMind: the server listens on %s: the API token is %s\n", address.c_str(), token);
        std::fflush(stdout);   // a supervisor or a log file reads the token from a pipe: it must not wait in a buffer
    }
    if (options.remote && !options.toolsDirectory.empty()) std::puts("LocalMind: the server listens beyond this machine: the built-in tools are not run.");
    try {
        lm::api::start(options);
    }
    catch (const std::exception& e) {
        std::fprintf(stderr, "localmind: %s\n", e.what());
        return 2;
    }
    if (!run.repository.empty()) {
        if (run.prompt.empty()) {
            std::fputs("localmind: --run needs --prompt\n", stderr);
            return 2;
        }
        bool       reasoning = false;
        const auto stats     = lm::api::run(
            run,
            [&](const std::string& text, bool isReasoning) {
                if (isReasoning != reasoning) std::fputs(isReasoning ? "\n[raisonnement]\n" : "\n[réponse]\n", stdout);
                reasoning = isReasoning;
                std::fputs(text.c_str(), stdout);
                std::fflush(stdout);
            },
            [](double fraction, const std::string& stage) { std::fprintf(stderr, "\r%3.0f %%  %-40s", 100 * fraction, stage.c_str()); });
        std::fprintf(stderr, "\n%s\n", stats.c_str());
        lm::api::stop();
        return stats.find("\"error\"") == std::string::npos ? 0 : 1;
    }
    if (!oneShot.empty()) {
        std::puts(lm::api::callNow(oneShot, oneShotArguments).c_str());
        lm::api::stop();
        return 0;
    }


    webfront::WebFrontConfig config{.window = {.title = "LocalMind", .width = 1480, .height = 960}};
    if (!port.empty()) config.port = port;
    if (!ui.empty()) config.documentRoot = ui;

    const bool windowWanted = !headless;
    if (windowWanted) {
        const auto cannotOpen = [&](const std::exception& e) {   // no web engine on this machine, or one that fails
            std::fprintf(stderr, "localmind: the window cannot open: %s\n", e.what());
            headless = true;
        };
        try {
            App<WindowFrontend> app{config};
            bind(app);
            const auto api = bindApi(app);
            try {
                app.show();   // returns when the window is closed
            }
            catch (const std::exception& e) {
                cannotOpen(e);
            }
            exchangesClosing = true;
            lm::api::quiesce();
            app.shutdown();
        }
        catch (const std::exception& e) {
            cannotOpen(e);
            lm::api::quiesce();
        }
        lm::api::stop();
        if (!headless) return 0;
        // The services were started for a window: local use only. The fallback stays on this machine whatever --address says,
        // since no access token was asked for and the built-in tools are on.
        std::puts("LocalMind: starting in headless mode, on this machine only.");
        exchangesClosing = false;
        try {
            lm::api::start(options);
        }
        catch (const std::exception& e) {
            std::fprintf(stderr, "localmind: %s\n", e.what());
            return 2;
        }
    }
    else {
        if (!address.empty()) config.address = address;
        if (!origin.empty()) config.contentPolicy.bridgeAllowedOrigins = {origin};
    }
    App<HeadlessFrontend> app{config};
    bind(app);
    const auto api = bindApi(app);
    app.start();
    const auto bound = app.port();
    std::printf("LocalMind: interface on http://%s:%.*s/  (Ctrl+C to stop)\n", config.address.c_str(), static_cast<int>(bound.size()), bound.data());
    std::fflush(stdout);
    std::signal(SIGINT, [](int) { interrupted = true; });
    std::signal(SIGTERM, [](int) { interrupted = true; });
    while (!interrupted) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    exchangesClosing = true;
    lm::api::quiesce();   // the services stop calling the application, the requests in flight leave
    app.shutdown();       // no request arrives any more
    lm::api::stop();      // the services wait for the tickets of the requests, then go
    return 0;
}
