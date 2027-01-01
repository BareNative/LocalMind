// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-30
//
// LocalMind — core
// Role: Times two ways of doing the same thing against each other when a model or an adapter is opened, for the choices that depend on the hardware (docs/adr/0170).
// Thread: the caller's | Alloc: none
// LLM: The one form of the load-time measurements: a choice that needs another one says why. It measures and never chooses: the caller knows what a tie is worth

module;
#include <algorithm>
#include <utility>
export module lm.trials;

export namespace lm::trials {

/// The least seconds each way took, and the rounds it took to know.
struct Times {
    double first = 0, second = 0;
    int    rounds  = 0;
    bool   settled = false;   // the last rounds agreed; otherwise the machine was busy, or its clocks still moved
};

/// Calls `first` and `second` in turn, each giving the seconds it took. An idle card takes several runs to reach its clocks, and two ways do not
/// speed up together: the best of each counts, once three rounds in a row come within a twentieth of it. The first round only wakes the
/// device and the threads; the order is reversed from one round to the next, so that neither always follows the other.
template <typename First, typename Second>
Times against(First&& first, Second&& second) {
    constexpr int    most = 16, enough = 3;
    constexpr double near = 0.05;
    Times            best{1e30, 1e30};
    (void)first();
    (void)second();
    for (int agreed = 0; best.rounds < most && !best.settled; ++best.rounds) {
        double a = 0, b = 0;
        if (best.rounds % 2 == 0) a = first(), b = second();
        else b = second(), a = first();
        const auto close = [](double now, double least) { return now <= least * (1 + near) && now >= least * (1 - near); };
        agreed           = close(a, best.first) && close(b, best.second) ? agreed + 1 : 0;
        best.first       = std::min(best.first, a);
        best.second      = std::min(best.second, b);
        best.settled     = agreed >= enough;
    }
    return best;
}

}   // namespace lm::trials
