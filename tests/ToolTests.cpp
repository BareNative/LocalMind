// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — tests
// Role: Scenarios of the built-in tools: what they read, what they refuse, the calls that wait for the user, and what the services say of themselves.
// Thread: main thread | Alloc: heap
// LLM: Each scenario makes its own temporary folder and removes it; a system without the right to make symbolic links skips that check alone

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <random>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Api.hpp"
#include "Support.hpp"

import lm.json;
import lm.tokenizer;
import lm.tools;

using namespace webfront::bdd;
using lm::Json;

namespace {

/// A temporary folder: `shared` is given to the tools, its neighbour `secret.txt` must stay out of reach. Its name is drawn, as CTest
/// runs scenarios side by side.
struct Sandbox {
    std::filesystem::path base, shared;
    Sandbox() {
        base   = std::filesystem::temp_directory_path() / ("localmind-tools-" + std::to_string(std::random_device{}()));
        shared = base / "shared";
        std::filesystem::create_directories(shared / "notes");
        write(shared / "hello.txt", "Bonjour, \xC3\xA9t\xC3\xA9\n");
        write(shared / "notes" / "a.md", "a");
        write(base / "secret.txt", "secret");
    }
    ~Sandbox() {
        std::error_code ignored;
        std::filesystem::remove_all(base, ignored);
    }
    /// What the system says of a path of the shared folder, for the message of a check: the tools do not tell why they refuse one.
    std::string state(const std::string& name) const {
        std::error_code ec;
        const auto      type = std::filesystem::symlink_status(shared / name, ec).type();
        return name + " has type " + std::to_string(static_cast<int>(type)) + ", error " + std::to_string(ec.value()) + " " + ec.message();
    }
    static void write(const std::filesystem::path& path, const std::string& content) { std::ofstream(path, std::ios::binary) << content; }
};

std::string arguments(const std::string& path) { return Json::object().set("path", path).dump(); }

/// The services with the scripted model, which calls the first function offered when the question is about the weather.
struct Services {
    Sandbox           box;
    std::vector<Json> events;
    explicit Services(const char* tekken, bool remote = false) {
        lm::api::Options options;
        options.modelsDirectory = (box.base / "models").string();
        options.mockTokenizer   = tekken;
        options.toolsDirectory  = box.shared.string();
        options.remote          = remote;
        if (remote) options.apiToken = "token";
        lm::api::start(options);
        lm::api::onGeneration([this](const std::string& json) { events.push_back(Json::parse(json)); });
    }
    ~Services() { lm::api::stop(); }

    static Json call(const std::string& method, const Json& arguments = Json::object()) { return Json::parse(lm::api::callNow(method, arguments.dump())); }
    static Json ask(Json messages) { return call("chat", Json::object().set("messages", std::move(messages)).set("builtinTools", true)); }
    static Json user(const std::string& text) { return Json::object().set("role", "user").set("content", text); }

    /// The last event of a type, or a null value.
    Json last(const std::string& type) const {
        Json found;
        for (const auto& e : events)
            if (e["type"].asString() == type) found = e;
        return found;
    }
};

const Scenario reading{"The file tools list and read the shared folder", [] {
    given("a shared folder with a text file and a subfolder", [] {
        then("they are listed in order, folders with a slash, and the text is given whole", [] {
            const Sandbox                   box;
            const lm::tools::Builtins       tools(box.shared);
            expect(tools.definitions().items().size() == 3 && tools.has("read_file"), "the date, the listing and the reading are offered");
            const auto root = tools.run("list_directory", "{}");
            expect(root.ok && root.content == "hello.txt\nnotes/\n", "the listing of the folder itself needs no path");
            const auto notes = tools.run("list_directory", arguments("notes"));
            expect(notes.content == "a.md\n", ("a subfolder is listed by its path; the answer was: " + notes.content + "; now " + box.state("notes")).c_str());
            const auto file = tools.run("read_file", arguments("hello.txt"));
            expect(file.ok && !file.truncated && file.content == "Bonjour, \xC3\xA9t\xC3\xA9\n", ("the file is given as it is; the answer was: " + file.content + "; now " + box.state("hello.txt")).c_str());
        });
    });
}};

const Scenario confinement{"The file tools never leave the shared folder", [] {
    given("a file next to the shared folder", [] {
        then("no path reaches it, and the refusal does not tell whether it exists", [] {
            const Sandbox             box;
            const lm::tools::Builtins tools(box.shared);
            const auto                missing = tools.run("read_file", arguments("absent.txt"));
            const auto                outside = (box.base / "secret.txt").generic_string();
            for (const std::string path : {std::string("../secret.txt"), std::string("notes/../../secret.txt"), outside, std::string("//server/share/x"), std::string("hello.txt\0x", 11)}) {
                const auto result = tools.run("read_file", arguments(path));
                expect(!result.ok && result.content == missing.content, "a path that leads out is answered like a missing one");
            }
            expect(!tools.run("list_directory", arguments("..")).ok, "the parent folder cannot be listed");
            std::error_code ec;
            std::filesystem::create_symlink(box.base / "secret.txt", box.shared / "link.txt", ec);
            if (!ec) expect(!tools.run("read_file", arguments("link.txt")).ok, "a link that points outside is not followed");
            std::error_code folderError;
            std::filesystem::create_directory_symlink(box.base, box.shared / "up", folderError);
            if (!folderError) {
                expect(!tools.run("read_file", arguments("up/secret.txt")).ok && !tools.run("list_directory", arguments("up")).ok, "a linked folder is not gone through");
                const auto listing = tools.run("list_directory", "{}").content;
                expect(listing.find("up\n") != std::string::npos && listing.find("up/") == std::string::npos, "the listing does not look where a link leads");
            }
        });
    });
}};

const Scenario limits{"The tools bound what they give and say why they fail", [] {
    given("large, binary and empty files, and a crowded folder", [] {
        then("a long file is cut between two characters and said to be", [] {
            const Sandbox box;
            // An odd byte first, so that the cut falls inside a two byte character.
            std::string long_ = "x";
            while (long_.size() < lm::tools::maxFileBytes + 10) long_ += "\xC3\xA9";
            Sandbox::write(box.shared / "long.txt", long_);
            const auto result = lm::tools::Builtins(box.shared).run("read_file", arguments("long.txt"));
            expect(result.ok && result.truncated, "the file is given in part");
            expect(result.content.starts_with(long_.substr(0, lm::tools::maxFileBytes - 1)) && result.content[lm::tools::maxFileBytes - 1] == '\n', "no half character is left before the notice");
            for (const std::string tail : {"\xFF", "\xC3 ", "\x80", "\xED\xA0\x80"}) {
                Sandbox::write(box.shared / "bad.txt", std::string(lm::tools::maxFileBytes - 2, 'a') + tail + std::string(8, 'b'));
                expect(!lm::tools::Builtins(box.shared).run("read_file", arguments("bad.txt")).ok, "bytes that are no UTF-8 at the cut are still refused");
            }
        });
        then("a binary file is refused and an empty one is named as such", [] {
            const Sandbox box;
            Sandbox::write(box.shared / "bytes.bin", std::string("ab\0cd", 5));
            Sandbox::write(box.shared / "latin1.txt", "\xE9t\xE9");
            Sandbox::write(box.shared / "empty.txt", "");
            const lm::tools::Builtins tools(box.shared);
            expect(!tools.run("read_file", arguments("bytes.bin")).ok && !tools.run("read_file", arguments("latin1.txt")).ok, "only UTF-8 text is read");
            expect(tools.run("read_file", arguments("empty.txt")).content == "(empty file)", "a result is never empty");
        });
        then("a crowded folder lists its first names and says there are more", [] {
            const Sandbox box;
            for (int i = 0; i < 250; ++i) Sandbox::write(box.shared / "notes" / ("f" + std::to_string(1000 + i)), "");
            const auto result = lm::tools::Builtins(box.shared).run("list_directory", arguments("notes"));
            expect(result.ok && result.truncated && result.content.starts_with("a.md\nf1000\n") && result.content.find("f1198\n") != std::string::npos && result.content.find("f1199") == std::string::npos,
                   "the first two hundred names in order");
        });
        then("bad arguments and unknown functions fail without throwing", [] {
            const Sandbox             box;
            const lm::tools::Builtins tools(box.shared);
            expect(!tools.run("read_file", "not json").ok && !tools.run("read_file", "[1]").ok && !tools.run("read_file", "{}").ok, "the arguments are checked");
            expect(!tools.run("read_file", R"({"path": 3})").ok && !tools.run("delete_file", "{}").ok, "a wrong type and an unknown name are refused");
        });
    });
}};

const Scenario withoutFolder{"Without a shared folder only the date is offered", [] {
    given("tools made without a folder", [] {
        then("no file can be asked for, and the date is given", [] {
            const lm::tools::Builtins tools;
            expect(tools.definitions().items().size() == 1 && !tools.has("read_file") && tools.folder().empty(), "one function, no folder");
            expect(!tools.run("read_file", arguments("hello.txt")).ok, "a file tool does not run");
            const auto date = tools.run("current_date_time", "{}");
            expect(date.ok && date.content.size() > 27 && date.content[4] == '-' && date.content[10] == 'T', "an ISO 8601 date and time");
            expect((date.content[19] == '+' || date.content[19] == '-') && date.content[22] == ':' && date.content[25] == ' ', "with its offset from UTC");
        });
        then("a folder that does not exist is refused at once", [] {
            bool refused = false;
            try {
                const lm::tools::Builtins tools(std::filesystem::temp_directory_path() / "localmind-no-such-folder");
            }
            catch (const std::exception&) {
                refused = true;
            }
            expect(refused, "the mistake is told at start, not at the first call");
        });
    });
}};

const Scenario approvals{"A call waits for the user and is decided once", [] {
    given("two calls of a request", [] {
        then("each is taken once, with the arguments the model wrote", [] {
            lm::tools::Approvals approvals;
            approvals.add("r1", {"c1", "read_file", "{\"path\": \"a\"}"});
            approvals.add("r1", {"c2", "read_file", "{}"});
            expect(approvals.list().size() == 2, "both wait");
            const auto first = approvals.take("c1");
            expect(first && first->requestId == "r1" && first->call.arguments == "{\"path\": \"a\"}", "the call as it was made");
            expect(!approvals.take("c1") && !approvals.take("unknown") && approvals.list().size() == 1, "a decision cannot be taken twice, nor on a call never made");
        });
        then("the oldest leave when too many wait", [] {
            lm::tools::Approvals approvals(2);
            expect(approvals.add("r", {"c1", "read_file", "{}"}).empty() && approvals.add("r", {"c2", "read_file", "{}"}).empty(), "there is room for two");
            const auto evicted = approvals.add("r", {"c3", "read_file", "{}"});
            expect(evicted.size() == 1 && evicted.front().call.id == "c1", "the one that leaves is given back, to be answered");
            expect(!approvals.take("c1") && approvals.take("c2") && approvals.take("c3"), "the two newest remain");
        });
    });
}};

const Scenario approved{"An approved call runs and its result reaches the model", [] {
    const char* tekken = std::getenv("LOCALMIND_TEST_TEKKEN");
    if (!tekken) skip("LOCALMIND_TEST_TEKKEN is not set");
    given("the services with the scripted model and the built-in tools", [&] {
        then("the call waits, runs once as the model wrote it, and the next turn reads its result", [&] {
            Services services(tekken);
            expect(services.call("builtinTools")["definitions"].items().size() == 3, "the three tools are offered");
            expect(!services.ask(Json::array().push(Services::user("the weather?"))).contains("error"), "the generation succeeds");
            const Json approval = services.last("tool_approval");
            expect(approval["calls"].items().size() == 1 && services.last("tool_result").isNull(), "the call waits: nothing has run");
            const Json asked = approval["calls"].items().front();
            expect(services.call("pendingTools")["calls"].items().size() == 1, "a window opened later finds it");
            const Json result = services.call("runTool", Json::object().set("callId", asked["callId"]));
            expect(result["state"].asString() == "done" && !result["content"].asString().empty(), "it ran");
            expect(services.last("tool_state")["state"].asString() == "running" && services.last("tool_result")["content"].asString() == result["content"].asString(), "the windows are told");
            expect(services.call("runTool", Json::object().set("callId", asked["callId"])).contains("error"), "it cannot run twice");
            Json messages = Json::array().push(Services::user("the weather?"));
            messages.push(Json::object().set("role", "assistant").set("content", "").set("toolCalls", Json::array().push(Json::object().set("id", asked["callId"]).set("name", asked["name"]).set("arguments", asked["arguments"]))));
            messages.push(Json::object().set("role", "tool").set("content", result["content"]).set("toolCallId", asked["callId"]));
            services.events.clear();
            expect(!services.ask(messages).contains("error"), "the model goes on");
            std::string answer;
            for (const auto& e : services.events)
                if (e["type"].asString() == "token" && !e["reasoning"].asBool()) answer += e["text"].asString();
            expect(answer == "The function said: " + result["content"].asString(), "the model has the result");
        });
    });
}};

const Scenario refused{"A refused call never runs", [] {
    const char* tekken = std::getenv("LOCALMIND_TEST_TEKKEN");
    if (!tekken) skip("LOCALMIND_TEST_TEKKEN is not set");
    given("a call that waits", [&] {
        then("refusing it tells the model so, and it cannot run afterwards", [&] {
            Services services(tekken);
            services.ask(Json::array().push(Services::user("the weather?")));
            const Json id     = services.last("tool_approval")["calls"].items().front()["callId"];
            const Json result = services.call("refuseTool", Json::object().set("callId", id));
            expect(result["state"].asString() == "refused" && result["content"].asString() == "The user refused this call.", "the refusal is the result");
            expect(services.call("runTool", Json::object().set("callId", id)).contains("error") && services.last("tool_state").isNull(), "nothing ran");
        });
        then("a request id used again names its calls anew", [&] {
            Services   services(tekken);
            const Json named = Json::object().set("messages", Json::array().push(Services::user("the weather?"))).set("builtinTools", true).set("requestId", "same");
            services.call("chat", named);
            services.call("chat", named);
            const Json waiting = services.call("pendingTools")["calls"];
            expect(waiting.items().size() == 2 && waiting.items()[0]["callId"].asString() != waiting.items()[1]["callId"].asString(), "both calls wait, each under its own id");
        });
        then("a built-in name cannot be declared by the page, and unoffered tools do not wait", [&] {
            Services   services(tekken);
            const Json own = Json::array().push(Json::object().set("type", "function").set("function", Json::object().set("name", "read_file")));
            expect(services.call("chat", Json::object().set("messages", Json::array().push(Services::user("hi"))).set("tools", own).set("builtinTools", true)).contains("error"), "the name is taken");
            services.call("chat", Json::object().set("messages", Json::array().push(Services::user("the weather?"))).set("tools", own));
            expect(services.last("tool_approval").isNull() && services.call("pendingTools")["calls"].items().empty(), "a function of the page is only shown");
        });
    });
}};

const Scenario beyond{"Beyond the local machine no tool is run", [] {
    const char* tekken = std::getenv("LOCALMIND_TEST_TEKKEN");
    if (!tekken) skip("LOCALMIND_TEST_TEKKEN is not set");
    given("a server that listens beyond this machine", [&] {
        then("it offers no tool and nothing waits", [&] {
            Services services(tekken, true);
            expect(!services.call("builtinTools")["enabled"].asBool() && services.call("builtinTools")["definitions"].items().empty(), "none is offered");
            services.ask(Json::array().push(Services::user("the weather?")));
            expect(services.last("tool_approval").isNull(), "none waits");
        });
    });
}};

}   // namespace

namespace {

const Scenario idleCalls{"A call made while the services are idle is answered", [] {
    given("services with no model, whose workers wait beside the telemetry and the warm-up", [&] {
        then("each of many calls, made one at a time, is answered without waiting for another", [&] {
            Sandbox          box;
            lm::api::Options options;
            options.modelsDirectory = (box.base / "models").string();
            lm::api::start(options);
            int answered = 0;
            for (int i = 0; i < 40; ++i) {
                const auto done   = std::make_shared<std::promise<void>>();
                const auto result = done->get_future();
                std::this_thread::sleep_for(std::chrono::milliseconds(5));   // every thread is back to waiting
                lm::api::call("stop", "{}", [done](const std::string&) { done->set_value(); });
                if (result.wait_for(std::chrono::seconds(2)) != std::future_status::ready) break;
                ++answered;
            }
            lm::api::stop();
            expect(answered == 40, "no call is left in the queue");
        });
    });
}};

const Scenario oneVersion{"The services give the version of the project", [] {
    given("the version the build was configured with", [] {
        then("the interface shows it, and measurements of another version are out of date", [] {
            expect(std::string(lm::api::version()) == LOCALMIND_VERSION_TEXT, "the version is the one of CMakeLists.txt");
        });
    });
}};

}   // namespace
