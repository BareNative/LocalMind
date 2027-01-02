// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — tests
// Role: Opens the native window on the real application, holds one streamed conversation in it, resizes it, captures it and closes it.
// Thread: main thread runs the window, one driver thread talks to it | Alloc: heap
// LLM: Not a CTest scenario: it needs a display and a web engine. A display asleep stops the page's rendering, and with it its resize events: macOS keeps it awake for the run, and a locked session must not count the windows as covered. Exit codes: 0 passed, 1 a check failed, 2 bad use, 3 no window

#include "Bindings.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

#if !defined(WEBFRONT_NATIVE_WINDOW)

int main() {
    std::puts("window check: this build has no native window");
    return 3;
}

#else

#include <webfront/frontend/Capture.hpp>
#if defined(__APPLE__)
#include <objc/runtime.h>
#include <unistd.h>
#endif

namespace {

namespace fs = std::filesystem;
using namespace std::chrono_literals;

/// LOCALMIND_TEST_DISCREET_WINDOW=1: the window is drawn but transparent, and leaves the keyboard and the front to the person using
/// the machine. Only WKWebView has such a mode (ViewOptions::discreet of WebFront); elsewhere the window shows as usual.
bool discreetWindow() {
    const char* value = std::getenv("LOCALMIND_TEST_DISCREET_WINDOW");
    return value && std::string_view(value) == "1";
}

/// How long the web engine may take to start. The 30 s of WebFront are for a person who waits; the first start of WebView2 on a
/// runner takes about 6 s, once took nearly 30 and still succeeded, and a slow engine is not what this check looks for.
constexpr auto engineStart = 120s;

/// The window of the application, opened as the application opens it but for the time its engine has to start, and unless it was
/// asked to be discreet.
struct Frontend : lm::app::WindowFrontend {
    using Base = lm::app::WindowFrontend;
    using Base::open;
    static void open(std::string_view address, std::string_view port, std::string_view page, const webfront::ContentPolicy& policy,
                     const webfront::WindowOptions& window, const webfront::ViewLaunch& launch) {
        openWith<Base>(address, port, page, policy, window, launch);
    }

private:
    // A template, so that a WebFront without these options still compiles.
    template <typename Native>
    static void openWith(std::string_view address, std::string_view port, std::string_view page, const webfront::ContentPolicy& policy,
                         const webfront::WindowOptions& window, const webfront::ViewLaunch& launch) {
        if constexpr (requires { Native::startingOptions(); }) {
            auto options          = Native::startingOptions();
            options.contentPolicy = policy;
            options.window        = window;
            options.launch        = launch;
            if constexpr (requires { options.startupTimeout; }) options.startupTimeout = engineStart;
            if (discreetWindow()) {
                if constexpr (requires { options.discreet; }) options.discreet = true;
                else std::puts("window check: this WebFront has no discreet window, it will show");
            }
            Native::open(address, port, page, options);
        }
        else {
            if (discreetWindow()) std::puts("window check: this WebFront has no discreet window, it will show");
            Native::open(address, port, page, policy, window, launch);
        }
    }
};

/// Keeps the display on until this process ends. An answer of a real model takes many minutes without any input, and WebKit
/// sends no resize event to a page that is not drawn.
void keepDisplayAwake() {
#if defined(__APPLE__)
    // -u turns a display already asleep back on; -w ends caffeinate with this process, however it ends.
    const std::string command = "/usr/bin/caffeinate -d -i -u -w " + std::to_string(getpid()) + " >/dev/null 2>&1 &";
    if (std::system(command.c_str()) != 0) std::puts("window check: the display may sleep during the run");
#endif
}

/// Has the windows of this process say that they can be seen, whatever covers them. In a locked session macOS says that no window
/// can, and WebKit then slows the timers of their pages more and more and stops drawing them: the page no longer told anything,
/// though nothing was wrong with it. WebKit asks each window for its `occlusionState`, and so gets this answer.
void countWindowsAsVisible() {
#if defined(__APPLE__)
    static unsigned long (*original)(id, SEL) = nullptr;
    const auto question = sel_registerName("occlusionState");
    const auto method   = class_getInstanceMethod(objc_getClass("NSWindow"), question);
    if (method == nullptr) {
        std::puts("window check: this system does not say whether a window is covered, a locked session may slow the page");
        return;
    }
    original = reinterpret_cast<unsigned long (*)(id, SEL)>(method_getImplementation(method));
    const auto answer = +[](id window, SEL asked) -> unsigned long { return original(window, asked) | 2UL; };   // NSWindowOcclusionStateVisible
    method_setImplementation(method, reinterpret_cast<IMP>(answer));
#endif
}

/// What the page reported, in order.
struct Reports {
    std::mutex                                       mutex;
    std::condition_variable                          wake;
    std::deque<std::pair<std::string, std::string>>  queue;

    void add(const std::string& name, const std::string& data) {
        {
            const std::scoped_lock lock(mutex);
            queue.emplace_back(name, data);
        }
        wake.notify_all();
    }
    /// The next report of that name; empty after `timeout`, or when the page reported an error.
    std::string next(std::string_view name, std::chrono::seconds timeout) {
        std::unique_lock lock(mutex);
        const auto       deadline = std::chrono::steady_clock::now() + timeout;
        while (true) {
            while (!queue.empty()) {
                const auto [got, data] = queue.front();
                queue.pop_front();
                if (got == name) return data;
                if (got == "error") {
                    std::printf("  the page failed: %s\n", data.c_str());
                    return {};
                }
            }
            if (wake.wait_until(lock, deadline) == std::cv_status::timeout && queue.empty()) return {};
        }
    }
};

/// The number a flat JSON object gives for `key`; -1 without one.
long number(const std::string& json, const std::string& key) {
    const auto at = json.find("\"" + key + "\":");
    return at == std::string::npos ? -1 : std::strtol(json.c_str() + at + key.size() + 3, nullptr, 10);
}
bool isTrue(const std::string& json, const std::string& key) { return json.find("\"" + key + "\":true") != std::string::npos; }
bool laidOut(const std::string& json) { return number(json, "overflow") == 0 && isTrue(json, "composerInside"); }

struct Check {
    Reports&              reports;
    fs::path              out;
    std::function<void()> detachPanel = {};   // asks the page to send a panel to its own window and back
    bool                  passed      = true;

    void expect(bool condition, const std::string& what) {
        std::printf("  [%s] %s\n", condition ? "ok" : "FAILED", what.c_str());
        std::fflush(stdout);
        passed = passed && condition;
    }

    void capture(const std::string& name) {
        const auto png = webfront::frontend::capturePng();
        expect(png.has_value() && !png->empty(), "capture " + name + (png ? "" : ": " + png.error()));
        if (png) std::ofstream(out / (name + ".png"), std::ios::binary).write(reinterpret_cast<const char*>(png->data()), static_cast<std::streamsize>(png->size()));
    }

    bool resize(int width, int height) {
        bool done = false;
        webfront::frontend::invokeOnUIThread(Frontend::uiExecutor(), [&] {
            const auto control = Frontend::windowControl().get();
            done               = control && (*control)->resize(width, height).has_value();
        });
        return done;
    }

    void drive(std::chrono::seconds answerTimeout) {
        const auto ready = reports.next("ready", engineStart + 60s);   // the engine, then the page
        expect(!ready.empty(), "the page loaded and connected");
        if (ready.empty()) return;
        expect(isTrue(reports.next("opened", 30s), "benchmark"), "on the benchmark mode, as a launch without options");
        const auto chat = reports.next("chat", answerTimeout);
        expect(!chat.empty(), "a message sent from the page was answered");
        if (chat.empty()) return;
        std::printf("  conversation: %s\n", chat.c_str());
        expect(!isTrue(chat, "failed"), "without an error");
        // The question, the empty answer and the figures make three changes without a single streamed token.
        expect(number(chat, "updates") > 3, "the answer was drawn as it came (" + std::to_string(number(chat, "updates")) + " changes of the page)");
        expect(laidOut(chat), "nothing overflows the window at its first size");
        capture("conversation");

        const auto model = reports.next("model", 30s);
        std::printf("  model: %s\n", model.c_str());
        expect(number(model, "tokens") > 20 && number(model, "marked") > 100 && number(model, "streams") >= 1, "what the model computed is drawn: the experts of a token, and the norm of its streams");
        expect(number(model, "rows") > 10 && isTrue(model, "labelled") && isTrue(model, "moved"), "with the same values as text, and another token can be chosen");
        expect(number(model, "overflow") == 0, "nothing overflows");
        capture("model");
        const auto latent = reports.next("latent", 30s);
        std::printf("  latent: %s\n", latent.c_str());
        expect(number(latent, "points") > 20 && isTrue(latent, "named"), "the tokens are a cloud, each with its text");
        expect(number(latent, "layers") >= 12 && number(latent, "guesses") == 5 * number(latent, "layers") && number(latent, "sure") > 0 && isTrue(latent, "chosen"), "the head reads the chosen token after each layer");
        expect(isTrue(latent, "forgotten"), "no text stays in the page once the view is closed");
        expect(isTrue(latent, "again"), "a view opened again goes on asking for the states");
        expect(number(latent, "overflow") == 0, "nothing overflows");
        capture("latent");

        const auto panel = reports.next("settings", 30s);
        std::printf("  settings: %s\n", panel.c_str());
        expect(number(panel, "fieldsets") >= 14 && number(panel, "fieldsets") == number(panel, "modes") + number(panel, "off"), "every setting is in the panel, with its automatic mode or the reason it is unavailable");
        expect(number(panel, "groups") >= 2 && laidOut(panel), "grouped by part of the machine, nothing overflowing");
        capture("settings");

        const auto drawings = reports.next("drawings", 30s);
        std::printf("  drawings: %s\n", drawings.c_str());
        expect(number(drawings, "declared") >= 14 && drawings.find("\"missing\":null") != std::string::npos && drawings.find("\"gone\":null") != std::string::npos && isTrue(drawings, "distinct"),
               "every setting has an emblem of its own, and no emblem is left without a setting");
        expect(number(drawings, "drawn") == 12 && number(drawings, "broken") == 0 && number(drawings, "technologies") == 9, "every component, case and technology is drawn, whatever its name");

        const auto section = reports.next("benchmark", 30s);
        std::printf("  benchmark: %s\n", section.c_str());
        expect(number(section, "charts") >= 5 && number(section, "tables") == number(section, "charts") && number(section, "labelled") == number(section, "charts"),
               "every chart has its table and says what it shows");
        expect(isTrue(section, "start") && number(section, "stale") >= 1 && number(section, "losses") >= 1 && number(section, "reference") >= 1,
               "a run can be started, the reference and a stale result are told, a loss is shown as one");
        expect(laidOut(section), "nothing overflows");
        capture("benchmark");

        const auto effectsSection = reports.next("effects", 30s);
        std::printf("  effects: %s\n", effectsSection.c_str());
        expect(number(effectsSection, "rows") >= 2 && number(effectsSection, "gains") >= 1 && number(effectsSection, "losses") == 1,
               "the effect of each setting alone shows its gains and its losses");
        expect(number(effectsSection, "verdicts") == 2 && number(effectsSection, "unmeasured") == 1, "and says why each value was kept or not, or could not be measured");
        capture("effects");

        const auto lab = reports.next("lab", 30s);
        std::printf("  benchmark mode: %s\n", lab.c_str());
        expect(number(lab, "points") > 100 && number(lab, "places") == 3 && number(lab, "used") == 1 && number(lab, "kept") == 1, "the benchmark mode shows the score, the best configurations and what was kept");
        expect(number(lab, "parts") >= 3 && isTrue(lab, "enclosure") && number(lab, "technologies") >= 1 && isTrue(lab, "plan"), "the machine is drawn, as a technical drawing at first");
        expect(isTrue(lab, "stale") && !isTrue(lab, "stray") && number(lab, "overflow") == 0, "a stale result says so, and nothing overflows");
        capture("lab");
        const auto experiment = reports.next("lab-experiment", 30s);
        std::printf("  benchmark mode, experiment: %s\n", experiment.c_str());
        expect(isTrue(experiment, "gain") && isTrue(experiment, "risk") && isTrue(experiment, "off") && number(experiment, "overflow") == 0, "what an experimental function of the driver brings is told, with its risk, and it stays off");
        capture("lab-experiment");
        const auto chosen = reports.next("lab-choice", 30s);
        std::printf("  benchmark mode, choice: %s\n", chosen.c_str());
        expect(chosen.find("\"second\":\"{promptChunk:32}\"") != std::string::npos && isTrue(chosen, "first"),
               "another place of the podium undoes what the search kept, and the first gives it back");
        const auto live = reports.next("lab-live", 60s);
        std::printf("  benchmark mode, live: %s\n", live.c_str());
        expect(number(live, "queue") >= 1 && number(live, "gauges") == 2 && !isTrue(live, "stray") && number(live, "overflow") == 0, "a search that runs is followed there, whoever started it");
        capture("lab-live");
        const auto ended = reports.next("lab-end", 60s);
        std::printf("  benchmark mode, end: %s\n", ended.c_str());
        expect(isTrue(ended, "cancelled"), "and it can be stopped from there");

        if (reports.next("listening", 10s).empty()) {
            expect(false, "the page listens for resizes");
            return;
        }
        long previous = number(chat, "width");
        // Sizes that fit the small screens of CI runners, where the first size is cut to the screen.
        for (const auto& [name, width, height] : {std::tuple{"narrow", 720, 560}, std::tuple{"wide", 980, 700}}) {
            expect(resize(width, height), std::string("the window took a new size: ") + name);
            const auto layout = reports.next("resized", 20s);
            std::printf("  %s: %s\n", name, layout.c_str());
            const long now = number(layout, "width");
            expect(!layout.empty() && (width < previous ? now < previous : now > previous), std::string("the page followed: ") + name);
            expect(laidOut(layout), std::string("nothing overflows: ") + name);
            capture(name);
            previous = now;
        }

        // A panel in a window of its own: that window shows it alone, and the page it left says so until it comes back.
        detachPanel();
        const auto detached = reports.next("detached", 30s);
        std::printf("  detached: %s\n", detached.c_str());
        expect(isTrue(detached, "alone") && isTrue(detached, "embedded") && number(detached, "overflow") == 0, "a panel detached opens in a native window, alone in it");
        expect(isTrue(detached, "knowsPast"), "and shows what it knew of the request that ended before");
        const auto figures = reports.next("detached", 30s);
        std::printf("  detached: %s\n", figures.c_str());
        expect(figures.find("\"panel\":\"model\"") != std::string::npos && isTrue(figures, "alone") && number(figures, "drawn") >= 1, "the model panel draws its figures in a window of its own");
        const auto docked = reports.next("docked", 30s);
        std::printf("  docked: %s\n", docked.c_str());
        expect(isTrue(docked, "saidAway") && isTrue(docked, "back"), "its place says where it went, and it comes back when its window is closed from the page");
    }
};

/// The interface of the source tree with the page side of the check beside it, served before the embedded files.
fs::path overlay(const fs::path& ui, const fs::path& script, const fs::path& out) {
    const fs::path root = out / "page";
    fs::create_directories(root);
    std::ifstream in(ui / "index.html", std::ios::binary);
    std::string   page{std::istreambuf_iterator<char>(in), {}};
    const auto    head = page.find("</head>");
    if (head == std::string::npos) throw std::runtime_error("no page in " + ui.string());
    page.insert(head, "<script type=\"module\" src=\"/check.js\"></script>\n");
    std::ofstream(root / "index.html", std::ios::binary) << page;
    fs::copy_file(script, root / "check.js", fs::copy_options::overwrite_existing);
    return root;
}

/// Two benchmark runs of the scripted model, so that the comparison charts have something to draw: a search that kept one value and
/// a plain measurement, both measured on a machine that is not this one (so the page also shows what a stale result looks like).
void writeBenchmarkFixture(const fs::path& home) {
    const auto figure = [](double median, double spread) {
        return "{\"median\":" + std::to_string(median) + ",\"min\":" + std::to_string(median - spread) + ",\"max\":" + std::to_string(median + spread) + "}";
    };
    const auto config = [&](const std::string& settings, double prompt, double generation, long long ram, long long vram) {
        return "{\"settings\":" + settings + ",\"promptTokensPerSecond\":" + figure(prompt, 0.4) + ",\"tokensPerSecond\":" + figure(generation, 0.2) +
               ",\"peakRamBytes\":" + std::to_string(ram) + ",\"vramBytes\":" + std::to_string(vram) + ",\"stable\":true}";
    };
    const std::string context = R"({"machine":{"cpu":"Another processor","cores":4,"memoryGiB":16,"gpus":[]},"model":{"repository":"localmind/mock","revision":"","bytes":0},"version":"0.0.0","promptSet":1})";
    const std::string effects = R"({"promptChunk":[{"value":8,"over":32,"prompt":1.2,"generation":1.0,"ramBytes":0,"vramBytes":0,"diverged":false,"kept":true,"reason":"Lecture du prompt 20 % plus rapide qu'avec 32."},)"
                                R"({"value":128,"over":32,"prompt":0.8,"generation":0.99,"ramBytes":1073741824,"vramBytes":0,"diverged":false,"kept":false,"reason":"Lecture du prompt 20 % plus lente qu'avec 32."}]})";
    const std::string search = R"({"level":"quick","promptSet":1,"reference":true,"cancelled":false,"configurations":[)" + config(R"({"device":"cpu","mtp":"off"})", 4, 2, 6LL << 30, 0) + "," +
                               config("{}", 14, 11, 7LL << 30, 14LL << 30) + "," + config(R"({"promptChunk":8})", 16.8, 11, 7LL << 30, 14LL << 30) + "," + config(R"({"promptChunk":128})", 11.2, 10.9, 8LL << 30, 14LL << 30) +
                               R"(],"choice":{"values":{"promptChunk":8},"why":{"promptChunk":{"value":8,"over":32,"use":"prompt","gain":0.2,"reason":"Lecture du prompt 20 % plus rapide qu'avec 32."}},"effects":)" + effects +
                               R"(,"unmeasured":{"deviceApi":[{"value":"hip","reason":"Vulkan a calculé à sa place."}]},"offers":[)"
                               R"({"id":"copyEngines","value":true,"over":false,"prompt":1.06,"generation":1.0,"gain":0.021,"experimental":true,"clear":true,"reading":{"tokens":8000,"over":4.4,"seconds":4.1,"gain":0.073},"changed":null,"source":null}],"under":{"device":0,"fixed":{}}}})";
    const std::string plain  = R"({"level":"quick","promptSet":1,"reference":false,"cancelled":false,"configurations":[)" + config("{}", 13.5, 10.8, 7LL << 30, 14LL << 30) + "]}";
    const auto        record = [&](const std::string& date, const std::string& result) { return "{\"date\":\"" + date + "\",\"context\":" + context + ",\"result\":" + result + "}"; };
    fs::create_directories(home / "results");
    std::ofstream(home / "results" / "localmind--mock.json", std::ios::binary | std::ios::trunc)
        << "{\"version\":1,\"records\":[" << record("2026-12-18T10:00:00Z", plain) << "," << record("2026-12-19T10:00:00Z", search) << "]}";
}

}   // namespace

int main(int argc, char** argv) {
    lm::api::Options     options;
    std::string          model;
    fs::path             out     = "window-check";
    std::chrono::seconds timeout = 120s;
    for (int i = 1; i < argc; ++i) {
        const std::string a    = argv[i];
        const auto        next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--mock-model") options.mockTokenizer = next();
        else if (a == "--model") model = next();
        else if (a == "--out") out = next();
        else if (a == "--timeout") timeout = std::chrono::seconds(std::atol(next().c_str()));
        else {
            std::puts("localmind_window_check (--mock-model <tekken.json> | --model <owner/name>) [--out <dir>] [--timeout <seconds>]");
            return 2;
        }
    }
    if (options.mockTokenizer.empty() == model.empty()) {
        std::puts("window check: give one of --mock-model and --model");
        return 2;
    }

    std::setvbuf(stdout, nullptr, _IONBF, 0);   // what was done stays readable if the window brings the process down
    keepDisplayAwake();
    countWindowsAsVisible();
    Reports reports;
    Check   check{reports, out};
    bool    started = false;
    try {
        fs::create_directories(out);
        if (!options.mockTokenizer.empty()) {   // the scripted model has its own data directory: no result of a real run is read or written
            const auto home = fs::absolute(out / "home");
            writeBenchmarkFixture(home);
#if defined(_WIN32)
            _putenv_s("LOCALMIND_HOME", home.string().c_str());
#else
            setenv("LOCALMIND_HOME", home.c_str(), 1);
#endif
        }
        const auto root = overlay(LOCALMIND_UI_DIR, LOCALMIND_WINDOW_CHECK_SCRIPT, out);
        options.opensOnBenchmark = true;   // as a launch without options
        lm::api::start(options);
        started = true;
        if (!model.empty()) {
            const auto loaded = lm::api::callNow("load", "{\"repository\":\"" + model + "\",\"contextTokens\":4096}");
            std::printf("  load: %s\n", loaded.c_str());
            if (loaded.find("\"error\"") != std::string::npos) throw std::runtime_error("the model did not load");
        }

        webfront::WebFrontConfig config{.window = {.title = "LocalMind", .width = 1480, .height = 960}};
        config.documentRoot = root;
        lm::app::App<Frontend> app{config};
        lm::app::bind(app);
        const auto windows = lm::app::bindWindows(app);
        const auto api     = lm::app::bindApi(app);
        app.cppFunction("check.report", [&reports](const std::string& name, const std::string& data) {
            reports.add(name, data);
            return true;
        });

        check.detachPanel = [ask = app.broadcast("check.detach")]() mutable { ask(); };

        std::thread driver([&] {
            try {
                check.drive(timeout);
            }
            catch (const std::exception& e) {
                check.expect(false, std::string("driving the window: ") + e.what());
            }
            // The window may still be opening when the page never came: ask until it takes the request, or is gone.
            for (int attempt = 0; attempt < 200 && !Frontend::requestClose(); ++attempt) std::this_thread::sleep_for(50ms);
        });
        bool opened = true;
        try {
            app.show();   // returns when the window is closed
        }
        catch (const std::exception& e) {
            std::printf("  the window cannot open: %s\n", e.what());
            opened = false;
            reports.add("error", "no window");
        }
        driver.join();
        if (opened) check.expect(true, "the window closed");
        lm::app::exchangesClosing = true;
        lm::api::quiesce();
        app.shutdown();
        lm::api::stop();
        if (!opened) return 3;
    }
    catch (const std::exception& e) {
        std::printf("window check: %s\n", e.what());
        if (started) lm::api::stop();
        return 1;
    }
    std::printf("window check: %s\n", check.passed ? "passed" : "failed");
    return check.passed ? 0 : 1;
}

#endif
