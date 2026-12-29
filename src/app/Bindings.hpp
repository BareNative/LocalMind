// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — app
// Role: What joins the services to a WebFront application: the page's asynchronous call and its event streams, and the routes of /v1.
// Thread: main thread, plus one worker per API exchange | Alloc: heap
// LLM: Shared by Main.cpp and tests/window/WindowCheck.cpp, so that the check drives the application the user runs; header-based, never imports lm.*

#pragma once

#include "Api.hpp"

#include <AppUI.hpp>
#include <webfront/WebFront.hpp>
#include <webfront/services/window/WindowService.hpp>

#include <atomic>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

/// What the page takes as an array of these fields, in this order (ui/model.js).
template <>
struct webfront::bridge::Struct<lm::api::ModelNews> {
    using N = lm::api::ModelNews;
    static constexpr std::string_view name   = "ModelNews";
    static constexpr auto             fields = std::tuple{
        field("state", &N::state), field("opened", &N::opened), field("serial", &N::serial), field("more", &N::more), field("first", &N::first), field("end", &N::end), field("layers", &N::layers),
        field("streams", &N::streams), field("routedLayers", &N::routedLayers), field("expertsPerToken", &N::expertsPerToken), field("experts", &N::experts), field("positions", &N::positions),
        field("norms", &N::norms), field("chosen", &N::chosen), field("weights", &N::weights)};
};

template <>
struct webfront::bridge::Struct<lm::api::ModelCloud> {
    using C = lm::api::ModelCloud;
    static constexpr std::string_view name   = "ModelCloud";
    static constexpr auto             fields = std::tuple{field("state", &C::state), field("opened", &C::opened), field("serial", &C::serial), field("same", &C::same), field("capacity", &C::capacity), field("share", &C::share),
                                                          field("positions", &C::positions), field("x", &C::x), field("y", &C::y), field("words", &C::words)};
};

namespace lm::app {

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
    // Numbered, so that a window opened in the middle of a request can join what it is told of the past to what it hears (ui/panels.js).
    struct Numbering {
        std::mutex mutex;
        double     last = 0;
    };
    lm::api::onGeneration([onGeneration, numbering = std::make_shared<Numbering>()](const std::string& json) {
        const std::scoped_lock lock(numbering->mutex);
        (*onGeneration)(json, ++numbering->last);
    });
    app.cppFunction("lm.modelNews", [](double opened, double serial) { return lm::api::modelNews(opened, serial); });
    app.cppFunction("lm.modelCloud", [](double layer, double opened, double serial) { return lm::api::modelCloud(layer, opened, serial); });
    // A detached panel asks the page it left for its state: the windows cannot see each other, and one of a native window need not
    // share the BroadcastChannel of another.
    auto onRelay = std::make_shared<decltype(app.broadcast("lmui.onRelay"))>(app.broadcast("lmui.onRelay"));
    app.cppFunction("lm.relay", [onRelay](const std::string& json) {
        (*onRelay)(json);
        return true;
    });
}

/// Lets the page of a native window open its panels in windows of their own (ui/windows.js), where window.open is blocked. To call
/// before show() and to keep until the application ends. Any other connection is refused by the service and keeps window.open.
template <typename A>
[[nodiscard]] auto bindWindows(A& app) {
    return webfront::services::Window<A>(app);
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

}   // namespace lm::app
