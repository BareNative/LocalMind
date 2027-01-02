// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — app
// Role: Entry point: a native window (WebKitGTK, WebView2, WKWebView through WebFront) or --headless, the HTTP server alone, which a window that cannot open falls back to; routes /v1 to the API.
// Thread: main thread, plus one worker per API exchange | Alloc: heap
// LLM: Sees only Api.hpp and Bindings.hpp: WebFront is header-only and must not be scanned as a module with GCC 16 (webfront_disable_module_scan)

#include "Bindings.hpp"

#include <atomic>
#include <charconv>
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
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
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

using lm::app::App;
using lm::app::bind;
using lm::app::bindWindows;
using lm::app::bindApi;
using lm::app::exchangesClosing;
using lm::app::WindowFrontend;

std::atomic<bool> interrupted{false};

bool isLocalAddress(const std::string& address) {
    return address == "127.0.0.1" || address == "localhost" || address == "::1";
}

/// Whether an address stands for all those of the machine: it says nothing of the one a browser shows.
bool isEveryAddress(const std::string& address) {
    return address == "0.0.0.0" || address == "::" || address == "*";
}

/// Says to WebFront how other machines reach this server. A template: a WebFront older than this declaration has no such member, and asks for nothing.
template <typename Config>
void declareExposure(Config& config, const std::string& origin) {
    if constexpr (requires { config.exposure; }) {
        auto& exposure         = config.exposure.emplace();
        exposure.publicOrigins = {origin};
        exposure.clients       = decltype(exposure.clients)::anyone;   // the interface checks nobody; the API has its token
        exposure.transport     = origin.starts_with("https://") ? decltype(exposure.transport)::httpsByDeployment : decltype(exposure.transport)::plaintextAccepted;
    }
    else config.contentPolicy.bridgeAllowedOrigins = {origin};
}

/// The settings of speed and memory, from the list that declares them.
void usageOfSettings() {
    std::puts("\nSettings of speed and memory, for --run and --model (what is not given is left to LocalMind):");
    for (const auto& flag : lm::api::settingFlags()) {
        const std::string name = flag.value.empty() ? flag.name + " <value>" : flag.name;
        std::string       help = flag.help;
        for (std::size_t at = 0; (at = help.find('\n', at)) != std::string::npos; at += 33) help.replace(at, 1, "\n" + std::string(32, ' '));
        std::printf("  %-29s %s\n", name.c_str(), help.c_str());
    }
}

void usage() {
    std::puts("LocalMind " LOCALMIND_VERSION_TEXT " - local inference on everyday hardware\n"
              "\n"
              "  localmind                      open the interface in a native window\n"
              "  localmind --headless           serve the interface for a web browser (http://127.0.0.1:9002/)\n"
              "\n"
              "      [--model <owner/name>] [the settings below]   with this local model loaded first\n"
              "\n"
              "  --port <n>                     port of the interface (default 9002, then a free one)\n"
              "  --address <a>                  listening address in headless mode (default 127.0.0.1)\n"
              "  --allow-origin <url>           what other machines write to reach it, e.g. http://host:9002; needed with 0.0.0.0\n"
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
              "      [--record-routes <file>]          write which experts each token used and what the caches did\n"
              "      [--follow-routes <file>]          use the experts of a recording in place of the router's choice\n"
              "      [--cpu | --gpu <vulkan index>] [the settings below]\n"
              "\n"
              "  --replay-routes <file>         play a recording of routes against the cache policy (no model needed)\n"
              "  --host-import [MiB]            what each GPU does of host memory it allocates or imports, against the staged upload\n"
              "  --schedule-routes <file>       what coalescing, ordering and prefetch would have done on a recording\n"
              "\n"
              "  --read-capability <file|directory|owner/name>  what the files and their volume offer to expert reads\n"
              "  --arena-paging <file|directory|owner/name>     what an expert arena costs after memory pressure, pageable or locked\n"
              "      [--arena-mib n] [--pressure-mib n]\n"
              "  --read-benchmark <file|directory|owner/name>   replay expert reads through each read route and print the figures\n"
              "      [--from-routes <file>]     the requests of a recording of routes (default: a synthetic pattern)\n"
              "      [--route <name>]           direct, buffered, mapped; uring[-fixed|-sqpoll], iocp, ioring, dispatch, rdadvise by system\n"
              "      [--bursts n] [--gap-ms n] [--passes n] [--load threads] [--by-position] [--no-keep-awake] [--no-verify]\n"
              "\n"
              "  --benchmark <owner/name>       measure a local model and print the figures as JSON (Ctrl+C: stop)\n"
              "      [--level quick|thorough] [the settings below]\n"
              "      [--no-reference]           do not measure the CPU reference the outputs are compared with\n"
              "      [--optimise]               search the fastest settings, keeping those given; later loads apply them\n"
              "      [--altering <id>]          with --optimise: also measure a setting that changes the answers or is\n"
              "                                 experimental, never kept (repeatable)\n"
              "      [--against <id>=<value>]   compare those settings with the same so changed, in paired runs (repeatable)\n"
              "      [--trace-overhead]         compare them with themselves traced: what the instrumentation costs\n"
              "      [--pairs n] [--with-image] [--fixed-routes]   of a comparison (docs/inference/mesures.md)\n"
              "      [--quality <workload.json>]   compare what the two compute, not their speeds (docs/inference/qualite.md)\n"
              "      [--only <prompt>] [--no-tasks]   of the workload, a part only: the verdict is then \"incomplete\"\n"
              "      [--judge <answers.json>]   read the answers other engines gave to that workload, and tell how far each is from this one\n"
              "  --benchmark-results <owner/name>   print the results kept for a model, and why any is out of date\n"
              "\n"
              "  --probe                        print the hardware inventory as JSON and exit\n"
              "  --hip                          print what the HIP runtime of this machine shows as JSON and exit\n"
              "  --cuda                         print what the NVIDIA driver of this machine shows as JSON and exit\n"
              "  --cuda-copies [MiB]            copy between the NVIDIA cards, straight and through the host, and print the times\n"
              "  --d3d12                        print the adapters Windows shows through Direct3D 12 as JSON and exit\n"
              "  --metal                        print the Metal devices of this machine as JSON and exit\n"
              "  --bench                        run the throughput probes (memory, PCIe, SSD), print them and exit\n"
              "  --local                        print the local models and their placement and exit\n"
              "  --inspect <owner/name>         print the content and the placement of a hub repository and exit\n"
              "  --suggest                      print the models proposed for this machine, the best suited first, and exit\n"
              "  --settings [owner/name]        print the settings of speed and memory as JSON and exit; with a model, what each is for it\n"
              "  --choose <owner/name> <id>=<value>   keep a setting chosen by hand for a model (<id>=auto: back to automatic; reset: all of them)");
    usageOfSettings();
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
    lm::api::BenchmarkOptions           measuring;
    lm::api::ReadBenchmarkOptions       reading;
    std::string                         serve;   // the model a headless server starts with
    std::string                         capability, paging;
    unsigned long long                  arenaMib = 1024, pressureMib = 1024;
    const auto                          flags = lm::api::settingFlags();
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
        else if (a == "--model") serve = next();
        else if (a == "--mock-model") options.mockTokenizer = next();
        else if (a == "--tools-dir") options.toolsDirectory = next();
        else if (a == "--ui") ui = next();
        else if (a == "--probe") oneShot = "hardware";
        else if (a == "--hip") oneShot = "hip";
        else if (a == "--cuda") oneShot = "cuda";
        else if (a == "--d3d12") oneShot = "d3d12";
        else if (a == "--metal") oneShot = "metal";
        else if (a == "--bench") oneShot = "bench";
        else if (a == "--local") oneShot = "local";
        else if (a == "--run") run.repository = next();
        else if (a == "--prompt") run.prompt = next();
        else if (a == "--system") run.system = next();
        else if (a == "--image") run.images.push_back(next());
        else if (a == "--record-routes") run.recordRoutes = next();
        else if (a == "--follow-routes") run.followRoutes = next();
        else if (a == "--replay-routes") {   // needs no model: nothing is started
            const auto result = lm::api::replayRoutes(next());
            std::puts(result.c_str());
            return result.find("\"error\":") == std::string::npos && result.find("\"differences\":0,") != std::string::npos ? 0 : 1;
        }
        else if (a == "--read-benchmark") reading.target = next();
        else if (a == "--read-capability") capability = next();
        else if (a == "--arena-paging") paging = next();
        else if (a == "--arena-mib" || a == "--pressure-mib") {
            const auto text           = next();
            auto&      value          = a == "--arena-mib" ? arenaMib : pressureMib;
            const auto [end, problem] = std::from_chars(text.data(), text.data() + text.size(), value);
            if (problem != std::errc{} || end != text.data() + text.size() || value == 0 || value > 1'000'000) {
                std::fprintf(stderr, "localmind: %.*s: MiB\n", static_cast<int>(a.size()), a.data());
                return 2;
            }
        }
        else if (a == "--from-routes") reading.recording = next();
        else if (a == "--route") reading.routes.push_back(next());
        else if (a == "--bursts" || a == "--passes" || a == "--load") {
            const auto text           = next();
            unsigned   value          = 0;
            const auto [end, problem] = std::from_chars(text.data(), text.data() + text.size(), value);
            if (problem != std::errc{} || end != text.data() + text.size() || value > 1'000'000 || (value == 0 && a != "--load")) {
                std::fprintf(stderr, "localmind: %.*s: a number\n", static_cast<int>(a.size()), a.data());
                return 2;
            }
            (a == "--bursts" ? reading.bursts : a == "--passes" ? reading.passes : reading.loadThreads) = value;
        }
        else if (a == "--gap-ms") {
            const auto text           = next();
            unsigned   value          = 0;
            const auto [end, problem] = std::from_chars(text.data(), text.data() + text.size(), value);
            if (problem != std::errc{} || end != text.data() + text.size() || value > 60'000) {
                std::fputs("localmind: --gap-ms: milliseconds, up to 60000\n", stderr);
                return 2;
            }
            reading.gapSeconds = value / 1000.0;
        }
        else if (a == "--no-keep-awake") reading.keepAwake = false;
        else if (a == "--no-verify") reading.verify = false;
        else if (a == "--cuda-copies") {
            const auto mib = i + 1 < arguments.size() && !arguments[i + 1].starts_with('-') ? std::stoull(std::string{next()}) : 256ULL;
            std::puts(lm::api::cudaCopies(mib).c_str());
            return 0;
        }
        else if (a == "--host-import") {
            const auto mib    = i + 1 < arguments.size() && !arguments[i + 1].starts_with('-') ? std::stoull(std::string{next()}) : 256ULL;
            const auto result = lm::api::hostImport(mib);
            std::puts(result.c_str());
            return result.find("\"error\":") == std::string::npos ? 0 : 1;
        }
        else if (a == "--schedule-routes") {   // needs no model: nothing is started
            const auto result = lm::api::scheduleRoutes(next());
            std::puts(result.c_str());
            return result.find("\"error\":") == std::string::npos ? 0 : 1;
        }
        else if (a == "--by-position") reading.byPosition = true;
        else if (a == "--effort") run.reasoningEffort = next();
        else if (a == "--max-tokens") run.maxTokens = static_cast<unsigned>(std::stoul(next()));
        else if (a == "--temperature") run.temperature = std::stof(next());
        else if (a == "--seed") run.seed = std::stoull(next());
        else if (a == "--settings") {
            oneShot = "settings";
            if (i + 1 < arguments.size() && !arguments[i + 1].starts_with("--")) oneShotArguments = "{\"repository\":\"" + std::string(arguments[++i]) + "\"}";
        }
        else if (a == "--choose") {   // --choose <owner/name> <id>=<value>|<id>=auto|reset
            const auto repository = next();
            const auto assignment = next();
            oneShot               = "setSetting";
            oneShotArguments      = "{\"repository\":\"" + repository + "\"," + (assignment == "reset" ? "\"reset\":true" : "\"assignment\":\"" + assignment + "\"") + "}";
        }
        else if (a == "--benchmark") measuring.repository = next();
        else if (a == "--level") measuring.level = next();
        else if (a == "--benchmark-results") {
            oneShot          = "benchmarkResults";
            oneShotArguments = "{\"repository\":\"" + next() + "\"}";
        }
        else if (a == "--against") {
            measuring.against.push_back(next());
            if (const auto problem = lm::api::checkSetting(measuring.against.back()); !problem.empty()) {
                std::fprintf(stderr, "localmind: --against: %s\n", problem.c_str());
                return 2;
            }
        }
        else if (a == "--trace-overhead") measuring.traceOverhead = true;
        else if (a == "--pairs") {
            const auto text           = next();
            const auto [end, problem] = std::from_chars(text.data(), text.data() + text.size(), measuring.pairs);
            if (problem != std::errc{} || end != text.data() + text.size() || measuring.pairs < 1 || measuring.pairs > 1000) {
                std::fputs("localmind: --pairs: a number of pairs from 1 to 1000\n", stderr);
                return 2;
            }
        }
        else if (a == "--quality") measuring.quality = next();
        else if (a == "--judge") measuring.answers = next();
        else if (a == "--only") measuring.prompts.push_back(next());
        else if (a == "--no-tasks") measuring.noTasks = true;
        else if (a == "--with-image") measuring.withImage = true;
        else if (a == "--fixed-routes") measuring.fixedRoutes = true;
        else if (a == "--no-reference") measuring.reference = false;
        else if (a == "--optimise") measuring.optimise = true;
        else if (a == "--altering") measuring.altering.push_back(next());
        else if (a == "--cpu") run.settings.push_back("device=cpu");
        else if (a == "--gpu") {
            run.settings.push_back("device=" + next());
            if (const auto problem = lm::api::checkSetting(run.settings.back()); !problem.empty()) {
                std::fprintf(stderr, "localmind: --gpu: %s\n", problem.c_str());
                return 2;
            }
        }
        else if (a == "--suggest") {
            oneShot          = "suggest";
            oneShotArguments = "{}";
        }
        else if (a == "--inspect") {
            oneShot          = "inspect";
            oneShotArguments = "{\"repository\":\"" + next() + "\"}";
        }
        else if (const auto flag = std::ranges::find(flags, a, &lm::api::SettingFlag::name); flag != flags.end()) {
            run.settings.push_back(flag->id + "=" + (flag->value.empty() ? next() : flag->value));
            if (const auto problem = lm::api::checkSetting(run.settings.back()); !problem.empty()) {
                std::fprintf(stderr, "localmind: %.*s: %s\n", static_cast<int>(a.size()), a.data(), problem.c_str());
                return 2;
            }
        }
        else {
            usage();
            return a == "--help" || a == "-h" ? 0 : 2;
        }
    }

    const bool serving = run.repository.empty() && oneShot.empty() && measuring.repository.empty() && reading.target.empty() && capability.empty() && paging.empty();
#if defined(__linux__)
    // No display server (SSH session, container): the window cannot exist, the browser interface can.
    if (serving && !headless && std::getenv("DISPLAY") == nullptr && std::getenv("WAYLAND_DISPLAY") == nullptr) {
        std::puts("LocalMind: no display found, starting in headless mode.");
        headless = true;
    }
#endif

    if (!serve.empty() && (!serving || !headless)) {
        std::fputs("localmind: --model goes with --headless: the window has a list of models\n", stderr);
        return 2;
    }

    // Anything that is not the local machine reaches the API with the access token: the one given, else one made up and shown.
    if (options.apiToken.empty()) options.apiToken = (std::getenv("LOCALMIND_API_TOKEN") ? std::getenv("LOCALMIND_API_TOKEN") : "");
    options.opensOnBenchmark = argc == 1;   // whoever asks for something gets it; whoever just opens LocalMind sees what the machine is worth
    options.remote = serving && headless && !address.empty() && !isLocalAddress(address);
    if (options.remote && origin.empty() && isEveryAddress(address)) {
        std::fprintf(stderr, "localmind: --address %s needs --allow-origin: the address other machines write to reach this one, such as http://host:9002\n", address.c_str());
        return 2;
    }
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
    if (!capability.empty()) {
        const auto result = lm::api::readCapability(capability);
        std::puts(result.c_str());
        lm::api::stop();
        return result.find("\"error\":") == std::string::npos ? 0 : 1;
    }
    if (!paging.empty()) {
        const auto result = lm::api::arenaPaging(paging, arenaMib, pressureMib);
        std::puts(result.c_str());
        lm::api::stop();
        return result.find("\"error\":") == std::string::npos && result.find("\"unchanged\":false") == std::string::npos ? 0 : 1;
    }
    if (!reading.target.empty()) {
        const auto result = lm::api::readBenchmark(reading);
        std::puts(result.c_str());
        lm::api::stop();
        return result.find("\"error\":") == std::string::npos && result.find("\"bytesEqual\":false") == std::string::npos ? 0 : 1;
    }
    if (!measuring.repository.empty()) {
        measuring.settings = run.settings;
        std::signal(SIGINT, [](int) { interrupted = true; });   // the measurements done so far are printed
        std::signal(SIGTERM, [](int) { interrupted = true; });
        const auto result = lm::api::benchmark(
            measuring, [](double fraction, const std::string& stage) { std::fprintf(stderr, "\r%3.0f %%  %-64s", 100 * fraction, stage.c_str()); },
            [] { return interrupted.load(); });
        std::fputs("\n", stderr);
        std::puts(result.c_str());
        lm::api::stop();
        if (!measuring.answers.empty()) return result.find("\"error\":") == std::string::npos && result.find("\"cancelled\":false") != std::string::npos ? 0 : 1;
        if (!measuring.quality.empty()) return result.find("\"verdict\":\"pass\"") != std::string::npos ? 0 : 1;
        return result.find("\"error\":") == std::string::npos ? 0 : 1;   // a configuration that failed counts too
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
            const auto windows = bindWindows(app);
            const auto api     = bindApi(app);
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
        if (options.remote && port.empty()) config.port = "9002";   // one that is known: the address the others write names it
        if (options.remote) declareExposure(config, !origin.empty() ? origin : "http://" + (address.contains(':') ? "[" + address + "]" : address) + ":" + config.port);
        else if (!origin.empty()) config.contentPolicy.bridgeAllowedOrigins = {origin};
    }
    if (!serve.empty()) {   // before the port opens: whoever gets an answer gets it from the model
        if (const auto problem = lm::api::load(serve, run.settings); !problem.empty()) {
            std::fprintf(stderr, "localmind: --model: %s\n", problem.c_str());
            lm::api::stop();
            return 1;
        }
    }
    std::optional<App<HeadlessFrontend>> server;
    try {
        server.emplace(config);
    }
    catch (const std::invalid_argument& e) {   // an origin that is none
        std::fprintf(stderr, "localmind: %s\n", e.what());
        lm::api::stop();
        return 2;
    }
    App<HeadlessFrontend>& app = *server;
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
