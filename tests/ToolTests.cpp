// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — tests
// Role: Scenarios of the built-in tools: what they read, what they refuse, and the calls that wait for the user.
// Thread: main thread | Alloc: heap
// LLM: Each scenario makes its own temporary folder and removes it; a system without the right to make symbolic links skips that check alone

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.json;
import lm.tokenizer;
import lm.tools;

using namespace webfront::bdd;
using lm::Json;

namespace {

/// A temporary folder: `shared` is given to the tools, its neighbour `secret.txt` must stay out of reach.
struct Sandbox {
    std::filesystem::path base, shared;
    Sandbox() {
        base   = std::filesystem::temp_directory_path() / ("localmind-tools-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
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
    static void write(const std::filesystem::path& path, const std::string& content) { std::ofstream(path, std::ios::binary) << content; }
};

std::string arguments(const std::string& path) { return Json::object().set("path", path).dump(); }

const Scenario reading{"The file tools list and read the shared folder", [] {
    given("a shared folder with a text file and a subfolder", [] {
        then("they are listed in order, folders with a slash, and the text is given whole", [] {
            const Sandbox                   box;
            const lm::tools::Builtins       tools(box.shared);
            expect(tools.definitions().items().size() == 3 && tools.has("read_file"), "the date, the listing and the reading are offered");
            const auto root = tools.run("list_directory", "{}");
            expect(root.ok && root.content == "hello.txt\nnotes/\n", "the listing of the folder itself needs no path");
            expect(tools.run("list_directory", arguments("notes")).content == "a.md\n", "a subfolder is listed by its path");
            const auto file = tools.run("read_file", arguments("hello.txt"));
            expect(file.ok && !file.truncated && file.content == "Bonjour, \xC3\xA9t\xC3\xA9\n", "the file is given as it is");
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
            for (const char* id : {"c1", "c2", "c3"}) approvals.add("r", {id, "read_file", "{}"});
            expect(!approvals.take("c1") && approvals.take("c2") && approvals.take("c3"), "the two newest remain");
        });
    });
}};

}   // namespace
