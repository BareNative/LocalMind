// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2027-01-01
//
// LocalMind — core
// Role: What each kind of launch of the programs of a device took, with the time the device did nothing before it and the weights it read (docs/adr/0188).
// Thread: the one that reads the clocks | Alloc: names, figures and a report; on request only
// LLM: Launches overlap: `busy` is the time at least one of a kind ran, and only `alone`, `shared` and `empty` add up to the time of the programs

module;
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
export module lm.steptimes;

export namespace lm::steptimes {

/// A launch of a program: a dispatch or a copy.
struct Launch {
    std::uint32_t kernel = 0;   // Times::kernel()
    std::uint64_t bytes  = 0;   // of the weights it reads; 0: none, or not known
    bool          waits  = false;   // behind a barrier, for all that precede it
};

struct Figures {
    std::uint64_t launches = 0, bytes = 0;
    double        busy  = 0;   // seconds at least one of them ran
    double        alone = 0;   // of these, those when nothing of another kind did
    double        empty = 0;   // seconds the device did nothing until one of them started
};

/// Of the programs of one sort.
struct Totals {
    std::uint64_t        programs = 0;
    std::uint64_t        early = 0;   // launches that started, by the clock, a microsecond or more before the end of what they wait for
    double               seconds = 0, empty = 0, shared = 0;   // shared: launches of several kinds ran
    std::vector<Figures> kernels;                              // by Launch::kernel
};

class Times {
public:
    enum Sort : std::uint32_t { passes, others };   // those with a milestone, which hold the trunk: passes of an answer, blocks of a prompt; the rest

    /// The number of the kind of launch of that name.
    std::uint32_t kernel(std::string_view name) {
        const auto found = std::ranges::find(names, name);
        if (found != names.end()) return static_cast<std::uint32_t>(found - names.begin());
        names.emplace_back(name);
        return static_cast<std::uint32_t>(names.size() - 1);
    }

    /// A program is over: `ticks` has the clock before and after each launch, in turn, of which the bits of `mask` count.
    void add(Sort sort, std::span<const Launch> launches, std::span<const std::uint64_t> ticks, std::uint64_t mask, double secondsPerTick) {
        if (launches.empty() || ticks.size() != 2 * launches.size()) return;
        Totals& total = sorts[sort];
        total.kernels.resize(names.size());
        ++total.programs;
        struct Event {
            std::uint64_t at;
            bool          begins;
            std::uint32_t kernel;
        };
        std::vector<Event> events;
        std::uint64_t      over = 0;   // the last end so far
        for (std::size_t i = 0; i < launches.size(); ++i) {
            const std::uint64_t begin = (ticks[2 * i] - ticks[0]) & mask, end = (ticks[2 * i + 1] - ticks[0]) & mask;
            Figures&            f = total.kernels[launches[i].kernel];
            ++f.launches;
            f.bytes += launches[i].bytes;
            if (launches[i].waits && begin < over && static_cast<double>(over - begin) * secondsPerTick >= 1e-6) ++total.early;
            over = std::max(over, end);
            if (end < begin) continue;   // a clock that went back
            events.push_back({begin, true, launches[i].kernel});
            events.push_back({end, false, launches[i].kernel});
        }
        std::ranges::stable_sort(events, [](const Event& a, const Event& b) { return a.at != b.at ? a.at < b.at : a.begins && !b.begins; });
        std::vector<std::uint32_t> running(names.size());   // launches, by kind
        std::vector<std::uint32_t> kinds;                   // those that run
        std::uint64_t              last = 0;
        for (const Event& e : events) {
            const double spent = static_cast<double>(e.at - last) * secondsPerTick;
            last               = e.at;
            total.seconds += spent;
            if (kinds.empty()) total.empty += spent, total.kernels[e.kernel].empty += spent;
            else if (kinds.size() == 1) total.kernels[kinds.front()].alone += spent;
            else total.shared += spent;
            for (const auto k : kinds) total.kernels[k].busy += spent;
            if (e.begins && running[e.kernel]++ == 0) kinds.push_back(e.kernel);
            if (!e.begins && --running[e.kernel] == 0) std::erase(kinds, e.kernel);
        }
    }

    const Totals&      of(Sort sort) const { return sorts[sort]; }
    const std::string& name(std::uint32_t kernel) const { return names.at(kernel); }

    /// A table for each sort of programs, per program, the kinds that took the most first.
    std::string report() const {
        std::string out;
        const auto  line = [&]<typename... Values>(const char* format, Values... values) {
            char      text[256];
            const int size = std::snprintf(text, sizeof text, format, values...);
            out.append(text, static_cast<std::size_t>(std::clamp(size, 0, static_cast<int>(sizeof text) - 1)));
        };
        for (const Sort sort : {passes, others}) {
            const Totals& total = sorts[sort];
            if (total.programs == 0) continue;
            const double each = 1e6 / static_cast<double>(total.programs);
            line("%s: %llu, %.0f us each, %.0f with nothing running, %.0f with several kinds at once\n", sort == passes ? "programs with a milestone" : "other programs",
                 static_cast<unsigned long long>(total.programs), total.seconds * each, total.empty * each, total.shared * each);
            if (total.early != 0)
                line("  %llu launches seem to start before what they wait for is over: on this driver, busy holds some of the waits\n", static_cast<unsigned long long>(total.early));
            line("  %-44s %9s %9s %9s %9s %8s\n", "per program", "launches", "busy us", "alone us", "empty us", "GB/s");
            std::vector<std::uint32_t> order;
            for (std::uint32_t k = 0; k < total.kernels.size(); ++k)
                if (total.kernels[k].launches != 0) order.push_back(k);
            std::ranges::stable_sort(order, std::greater{}, [&](std::uint32_t k) { return total.kernels[k].busy + total.kernels[k].empty; });
            for (const auto k : order) {
                const Figures& f = total.kernels[k];
                line("  %-44.60s %9.1f %9.1f %9.1f %9.1f", names[k].c_str(), static_cast<double>(f.launches) / static_cast<double>(total.programs), f.busy * each, f.alone * each, f.empty * each);
                if (f.bytes != 0 && f.busy > 0) line(" %8.0f", static_cast<double>(f.bytes) / f.busy * 1e-9);
                out += '\n';
            }
        }
        return out;
    }

private:
    std::vector<std::string> names;
    std::array<Totals, 2>    sorts;
};

}   // namespace lm::steptimes
