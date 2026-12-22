// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: Small portable helpers: files, child processes, clocks, paths.
// Thread: any | Alloc: heap
// LLM: Keep it small: anything with a domain belongs in its own module

module;
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#if defined(_WIN32)
#define LM_POPEN _popen
#define LM_POPEN_MODE "rb"
#define LM_PCLOSE _pclose
#else
#define LM_POPEN popen
#define LM_POPEN_MODE "r"
#define LM_PCLOSE pclose
#endif
#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/resource.h>
#else
#include <sys/resource.h>
#include <unistd.h>
#endif
export module lm.util;

export namespace lm::util {

/// Whole content of a (small) file, or nothing when it cannot be read. Works on /proc and /sys entries.
inline std::optional<std::string> readFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::nullopt;
    std::ostringstream content;
    content << in.rdbuf();
    return content.str();
}

inline std::string trim(std::string_view s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    const auto last = s.find_last_not_of(" \t\r\n");
    return std::string(s.substr(first, last - first + 1));
}

/// First line of a sysfs/procfs attribute, trimmed.
inline std::optional<std::string> readLine(const std::filesystem::path& path) {
    auto content = readFile(path);
    if (!content) return std::nullopt;
    return trim(std::string_view(*content).substr(0, content->find('\n')));
}

inline std::optional<std::uint64_t> readNumber(const std::filesystem::path& path) {
    const auto line = readLine(path);
    if (!line || line->empty()) return std::nullopt;
    char*      end   = nullptr;
    const auto value = std::strtoull(line->c_str(), &end, 0);
    if (end == line->c_str()) return std::nullopt;
    return value;
}

inline std::vector<std::string> split(std::string_view s, char separator) {
    std::vector<std::string> parts;
    std::size_t              start = 0;
    while (true) {
        const auto end = s.find(separator, start);
        parts.emplace_back(s.substr(start, end == std::string_view::npos ? end : end - start));
        if (end == std::string_view::npos) return parts;
        start = end + 1;
    }
}

/// Quotes one argument for the command interpreter used by run().
inline std::string shellQuote(std::string_view argument) {
#if defined(_WIN32)
    std::string out = "\"";
    for (const char c : argument) {
        if (c == '"') out += '\\';
        out += c;
    }
    return out + "\"";
#else
    std::string out = "'";
    for (const char c : argument) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    return out + "'";
#endif
}

struct ProcessResult {
    int         exitCode = -1;
    std::string output;
};

/// Runs a command line and captures its standard output. `onChunk`, when given, sees the output as it arrives and
/// may return false to stop reading (the child then ends on its next write).
inline ProcessResult run(const std::string& commandLine, const std::function<bool(std::string_view)>& onChunk = {}) {
    ProcessResult result;
    std::FILE*    pipe = LM_POPEN(commandLine.c_str(), LM_POPEN_MODE);
    if (pipe == nullptr) return result;
    char buffer[4096];
    while (true) {
        const std::size_t n = std::fread(buffer, 1, sizeof buffer, pipe);
        if (n == 0) break;
        if (onChunk) {
            if (!onChunk(std::string_view(buffer, n))) break;
        }
        else
            result.output.append(buffer, n);
    }
    const int status = LM_PCLOSE(pipe);
#if defined(_WIN32)
    result.exitCode = status;
#else
    result.exitCode = (status & 0x7f) == 0 ? (status >> 8) & 0xff : -1;
#endif
    return result;
}

inline double seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline std::string env(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr ? std::string(value) : std::string{};
}

inline std::filesystem::path homeDirectory() {
#if defined(_WIN32)
    return env("USERPROFILE");
#else
    return env("HOME");
#endif
}

/// Directory of the Hugging Face hub cache, with the same rules as huggingface_hub (HF_HUB_CACHE, HF_HOME, ~/.cache).
inline std::filesystem::path hubCacheDirectory() {
    if (const auto direct = env("HF_HUB_CACHE"); !direct.empty()) return direct;
    if (const auto home = env("HF_HOME"); !home.empty()) return std::filesystem::path(home) / "hub";
    if (const auto xdg = env("XDG_CACHE_HOME"); !xdg.empty()) return std::filesystem::path(xdg) / "huggingface" / "hub";
    return homeDirectory() / ".cache" / "huggingface" / "hub";
}

/// Sleeps for `seconds`, as close to it as the system can. Windows wakes a sleeper on its timer tick, about 15.6 ms apart,
/// so a waitable timer of high resolution is asked there (Windows 10 1803).
inline void sleepFor(double seconds) {
    if (seconds <= 0) return;
#if defined(_WIN32)
    struct Timer {
        HANDLE handle = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        ~Timer() {
            if (handle != nullptr) CloseHandle(handle);
        }
    };
    const Timer timer;   // one per call: MSVC does not link a thread_local with a destructor in a module
    LARGE_INTEGER                   due{};
    due.QuadPart = -static_cast<LONGLONG>(seconds * 1.0e7);   // in 100 ns, from now
    if (timer.handle != nullptr && SetWaitableTimer(timer.handle, &due, 0, nullptr, nullptr, FALSE) != 0) {
        WaitForSingleObject(timer.handle, INFINITE);
        return;
    }
#endif
    std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
}

/// Processor time the whole process has used, in seconds; 0 where it cannot be told.
inline double processCpuSeconds() {
#if defined(_WIN32)
    FILETIME created, exited, kernel, user;
    if (!GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user)) return 0;
    const auto of = [](const FILETIME& t) { return static_cast<double>((static_cast<std::uint64_t>(t.dwHighDateTime) << 32) | t.dwLowDateTime) * 1.0e-7; };
    return of(kernel) + of(user);
#else
    rusage used{};
    if (getrusage(RUSAGE_SELF, &used) != 0) return 0;
    const auto of = [](const timeval& t) { return static_cast<double>(t.tv_sec) + static_cast<double>(t.tv_usec) * 1.0e-6; };
    return of(used.ru_utime) + of(used.ru_stime);
#endif
}

/// Memory of this process that is in physical memory now, mapped files included; 0 when the system does not say.
inline std::uint64_t residentBytes() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS counters{};
    return K32GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof counters) != 0 ? static_cast<std::uint64_t>(counters.WorkingSetSize) : 0;
#elif defined(__APPLE__)
    mach_task_basic_info   info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) return 0;
    return static_cast<std::uint64_t>(info.resident_size);
#else
    std::ifstream statm("/proc/self/statm");
    std::uint64_t total = 0, resident = 0;
    if (!(statm >> total >> resident)) return 0;
    return resident * static_cast<std::uint64_t>(sysconf(_SC_PAGESIZE));
#endif
}

/// LocalMind's own data directory (benchmark results, expert profiles, settings).
inline std::filesystem::path dataDirectory() {
    std::filesystem::path base;
    if (const auto direct = env("LOCALMIND_HOME"); !direct.empty()) base = direct;
#if defined(_WIN32)
    else if (const auto local = env("LOCALAPPDATA"); !local.empty()) base = std::filesystem::path(local) / "LocalMind";
#elif defined(__APPLE__)
    else base = homeDirectory() / "Library" / "Application Support" / "LocalMind";
#else
    else if (const auto xdg = env("XDG_DATA_HOME"); !xdg.empty()) base = std::filesystem::path(xdg) / "localmind";
    else base = homeDirectory() / ".local" / "share" / "localmind";
#endif
    std::error_code ignored;
    std::filesystem::create_directories(base, ignored);
    return base;
}

/// The bytes a base64 text stands for; characters of another alphabet (padding, line ends) are passed over.
inline std::string base64Decode(std::string_view in) {
    std::string   out;
    std::uint32_t buffer = 0;
    int           bits   = 0;
    for (const char ch : in) {
        int v;
        if (ch >= 'A' && ch <= 'Z') v = ch - 'A';
        else if (ch >= 'a' && ch <= 'z') v = ch - 'a' + 26;
        else if (ch >= '0' && ch <= '9') v = ch - '0' + 52;
        else if (ch == '+') v = 62;
        else if (ch == '/') v = 63;
        else continue;
        buffer = buffer << 6 | static_cast<std::uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out += static_cast<char>(buffer >> bits & 0xFF);
        }
    }
    return out;
}

}   // namespace lm::util
