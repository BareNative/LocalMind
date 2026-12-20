// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — core
// Role: The functions LocalMind runs itself once the user has approved a call: the date, and the listing and reading of one folder; and the calls waiting for that approval.
// Thread: any (Builtins is immutable, Approvals locks) | Alloc: heap
// LLM: The model chooses the arguments: they are hostile input. No tool writes, starts a program or opens a connection, and no path leaves the folder (docs/adr/0012)

module;
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>
export module lm.tools;
import lm.json;
import lm.tokenizer;

export namespace lm::tools {

/// What a call gave: `content` is the text the model receives as its result, an explanation when `ok` is false.
struct Outcome {
    bool        ok = false;
    std::string content;
    bool        truncated = false;
};

/// The bounds of what one call can put in the conversation.
inline constexpr std::size_t maxFileBytes   = 64 * 1024;
inline constexpr std::size_t maxListEntries = 200;

/// The length of the UTF-8 character that starts at `at`, or 0 when the bytes there are not one.
inline std::size_t utf8Length(std::string_view text, std::size_t at) {
    const auto byte = [&](std::size_t i) { return static_cast<unsigned char>(text[i]); };
    const auto lead = byte(at);
    if (lead < 0x80) return 1;
    const std::size_t length = lead >= 0xC2 && lead <= 0xDF ? 2 : lead >= 0xE0 && lead <= 0xEF ? 3 : lead >= 0xF0 && lead <= 0xF4 ? 4 : 0;
    if (length == 0 || at + length > text.size()) return 0;
    for (std::size_t i = 1; i < length; ++i)
        if ((byte(at + i) & 0xC0) != 0x80) return 0;
    // Overlong forms, surrogates and values beyond U+10FFFF.
    const auto second = byte(at + 1);
    if ((lead == 0xE0 && second < 0xA0) || (lead == 0xED && second > 0x9F) || (lead == 0xF0 && second < 0x90) || (lead == 0xF4 && second > 0x8F)) return 0;
    return length;
}

/// The built-in functions. Without a folder only the date is offered.
class Builtins {
public:
    Builtins() = default;
    /// `folder`: the one folder the file tools see; empty for none. Throws when it is not a folder.
    explicit Builtins(const std::filesystem::path& folder) {
        if (folder.empty()) return;
        std::error_code ec;
        root = std::filesystem::canonical(folder, ec);
        if (ec || !std::filesystem::is_directory(root, ec)) throw std::runtime_error("the folder of the tools does not exist or is not a folder: " + text(folder));
    }

    std::string folder() const { return root.empty() ? std::string{} : text(root); }

    bool has(std::string_view name) const { return name == "current_date_time" || (!root.empty() && (name == "list_directory" || name == "read_file")); }

    /// The functions in the format of the OpenAI API, which is the one the tokenizer writes into the prompt.
    Json definitions() const {
        const auto pathParameter = [](const char* description, bool required) {
            Json parameters = Json::object().set("type", "object").set("properties", Json::object().set("path", Json::object().set("type", "string").set("description", description)));
            if (required) parameters.set("required", Json::array().push("path"));
            return parameters;
        };
        const auto function = [](const char* name, const char* description, Json parameters) {
            return Json::object().set("type", "function").set("function", Json::object().set("name", name).set("description", description).set("parameters", std::move(parameters)));
        };
        Json all = Json::array();
        all.push(function("current_date_time", "The date and time on the user's machine, with its offset from UTC", Json::object().set("type", "object").set("properties", Json::object())));
        if (root.empty()) return all;
        all.push(function("list_directory", "The files and folders of a folder of the user's shared folder", pathParameter("Path relative to the shared folder; empty for the shared folder itself", false)));
        all.push(function("read_file", "The content of a text file of the user's shared folder", pathParameter("Path of the file, relative to the shared folder", true)));
        return all;
    }

    /// Runs one call; `arguments` is the JSON text the model wrote. Never throws.
    Outcome run(std::string_view name, const std::string& arguments) const {
        if (!has(name)) return {false, "LocalMind has no function of this name"};
        try {
            const Json values = arguments.empty() ? Json::object() : Json::parse(arguments);
            if (!values.isObject()) return {false, "the arguments are not a JSON object"};
            if (name == "current_date_time") return now();
            const auto& path = values["path"];
            if (!path.isNull() && !path.isString()) return {false, "\"path\" must be a string"};
            if (name == "list_directory") return list(path.asString());
            if (path.asString().empty()) return {false, "\"path\" is required"};
            return read(path.asString());
        }
        catch (const std::exception& e) {
            return {false, std::string("the call failed: ") + e.what()};
        }
    }

private:
    static std::string text(const std::filesystem::path& path) {
        const auto utf8 = path.generic_u8string();
        return std::string(utf8.begin(), utf8.end());
    }

    /// A name as it can go into JSON and into the prompt: a byte that is no UTF-8 becomes '?'.
    static std::string printable(const std::string& name) {
        std::string out;
        for (std::size_t i = 0; i < name.size();) {
            const auto length = utf8Length(name, i);
            if (length == 0) out += '?', ++i;
            else out.append(name, i, length), i += length;
        }
        return out;
    }

    static Outcome now() {
        const std::time_t time = std::time(nullptr);
        std::tm           local{};
#if defined(_WIN32)
        if (localtime_s(&local, &time) != 0) return {false, "the clock cannot be read"};
#else
        if (localtime_r(&time, &local) == nullptr) return {false, "the clock cannot be read"};
#endif
        // The offset is worked out here: the Microsoft runtime writes %z as the name of the time zone. The local time read as if
        // it were universal is that far from the instant.
        std::tm copy = local;
#if defined(_WIN32)
        const std::time_t shifted = _mkgmtime(&copy);
#else
        const std::time_t shifted = timegm(&copy);
#endif
        const long minutes = static_cast<long>(std::difftime(shifted, time)) / 60;
        char       date[32], day[32], offset[48];
        if (std::strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%S", &local) == 0 || std::strftime(day, sizeof day, "%A", &local) == 0) return {false, "the clock cannot be read"};
        std::snprintf(offset, sizeof offset, "%c%02ld:%02ld", minutes < 0 ? '-' : '+', std::labs(minutes) / 60, std::labs(minutes) % 60);
        return {true, std::string(date) + offset + " (" + day + ")"};
    }

    /// The file or folder `relative` names inside the folder, or nothing. The text is checked before the file system is
    /// touched (on Windows, merely looking at a path of the network connects to it), then each step without following it: a
    /// link or a junction, which could lead anywhere, is never gone through.
    std::optional<std::filesystem::path> resolve(const std::string& relative) const {
        if (relative.find('\0') != std::string::npos) return std::nullopt;
        const std::filesystem::path asked(std::u8string(relative.begin(), relative.end()));
        if (asked.has_root_name() || asked.has_root_directory()) return std::nullopt;
        for (const auto& part : asked)
            if (part == "..") return std::nullopt;
        std::filesystem::path current = root;
        for (const auto& part : asked) {
            if (part.empty() || part == ".") continue;
            current /= part;
            std::error_code ec;
            const auto      type = std::filesystem::symlink_status(current, ec).type();
            if (ec || (type != std::filesystem::file_type::directory && type != std::filesystem::file_type::regular)) return std::nullopt;
        }
        return current;
    }

    /// One answer for a path that does not exist and one that leads outside: the model learns nothing of what is elsewhere.
    static Outcome notThere() { return {false, "there is no such file or folder in the shared folder"}; }

    Outcome list(const std::string& relative) const {
        const auto folder = resolve(relative);
        std::error_code ec;
        if (!folder || !std::filesystem::is_directory(*folder, ec)) return notThere();
        // The first names in order are kept, whatever the order of the file system and the size of the folder.
        std::vector<std::string> names;
        bool                     more = false;
        for (std::filesystem::directory_iterator it(*folder, ec), end; !ec && it != end; it.increment(ec)) {
            std::error_code ignored;
            auto            name = printable(text(it->path().filename()));
            if (it->symlink_status(ignored).type() == std::filesystem::file_type::directory) name += '/';   // a link is not followed, even to look at it
            names.insert(std::upper_bound(names.begin(), names.end(), name), std::move(name));
            if (names.size() > maxListEntries) names.pop_back(), more = true;
        }
        if (ec) return {false, "the folder cannot be read"};
        std::string content;
        for (const auto& name : names) content += name + "\n";
        if (names.empty()) content = "(empty folder)";
        if (more) content += "[more entries are not shown]\n";
        return {true, content, more};
    }

    Outcome read(const std::string& relative) const {
        const auto file = resolve(relative);
        std::error_code ec;
        // A pipe or a device would block the reader or never end: regular files only.
        if (!file || !std::filesystem::is_regular_file(*file, ec)) return notThere();
        std::ifstream in(*file, std::ios::binary);
        if (!in) return {false, "the file cannot be read"};
        // The size the file system announces is not trusted: the reading itself is bounded. The bytes past the bound are those
        // that complete a character cut by it, so that it is checked like the others.
        std::string content(maxFileBytes + 4, '\0');
        in.read(content.data(), static_cast<std::streamsize>(content.size()));
        if (in.bad()) return {false, "the file cannot be read"};   // a part must not pass for the whole
        content.resize(static_cast<std::size_t>(in.gcount()));
        const bool  truncated = content.size() > maxFileBytes;
        std::size_t kept      = 0;
        while (kept < content.size() && kept < maxFileBytes) {
            const auto length = utf8Length(content, kept);
            if (length == 0 || content[kept] == '\0') return {false, "the file is not a UTF-8 text file"};
            if (kept + length > maxFileBytes) break;
            kept += length;
        }
        content.resize(kept);
        if (truncated) content += "\n[the file is longer: only its beginning is shown]";
        if (content.empty()) content = "(empty file)";
        return {true, content, truncated};
    }

    std::filesystem::path root;
};

/// A call that waits for the user's decision.
struct Pending {
    std::string requestId;
    ToolCall    call;
};

/// The calls the model made that the user has not decided on. What is run is what the model wrote, kept here: the page only
/// names a call, and it can name it once.
class Approvals {
public:
    explicit Approvals(std::size_t capacity = 64) : limit(capacity) {}

    /// Gives the calls that had to leave for this one: they will never be decided, so their conversations must be told.
    std::vector<Pending> add(const std::string& requestId, const ToolCall& call) {
        const std::scoped_lock lock(mutex);
        std::erase_if(waiting, [&](const Pending& p) { return p.call.id == call.id; });
        waiting.push_back({requestId, call});
        std::vector<Pending> evicted;
        while (waiting.size() > limit) {
            evicted.push_back(std::move(waiting.front()));
            waiting.pop_front();
        }
        return evicted;
    }

    /// Removes the call and gives it, or nothing when it is not waiting (never made, or already decided).
    std::optional<Pending> take(std::string_view callId) {
        const std::scoped_lock lock(mutex);
        const auto             found = std::find_if(waiting.begin(), waiting.end(), [&](const Pending& p) { return p.call.id == callId; });
        if (found == waiting.end()) return std::nullopt;
        Pending taken = std::move(*found);
        waiting.erase(found);
        return taken;
    }

    std::vector<Pending> list() const {
        const std::scoped_lock lock(mutex);
        return {waiting.begin(), waiting.end()};
    }

private:
    mutable std::mutex   mutex;
    std::deque<Pending>  waiting;
    std::size_t          limit;
};

}   // namespace lm::tools
