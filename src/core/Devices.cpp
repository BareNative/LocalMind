// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — core
// Role: Catalogue of the accelerators: the views the APIs give of the adapters, sorted into pieces of hardware and memory domains.
// Thread: any (pure functions) | Alloc: heap
// LLM: Never merge two views that no identifier shows to be one, and never add the memory of two views (docs/adr/0044)

module;
#include <algorithm>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
module lm.hw;
import lm.json;

namespace lm::hw {

namespace {

    enum class Relation { same, distinct, unknown };

    /// Whether two views show the same hardware. A PCI address is a place in the machine, so it settles the question. An
    /// identifier a driver chose (UUID) is only believed between two listers: one driver that shows two adapters means two
    /// adapters, even where it gives both the same identifier.
    Relation relate(const View& a, const View& b) {
        const Identity& x      = a.identity;
        const Identity& y      = b.identity;
        const auto      differ = []<typename T>(const T& left, const T& right) { return left != T{} && right != T{} && left != right; };
        if (differ(x.partition, y.partition) || differ(x.vendorId, y.vendorId) || differ(x.deviceId, y.deviceId)) return Relation::distinct;
        const bool sameLister = a.api == b.api && a.driver == b.driver;
        // Two entries of one list are two adapters, unless they give one place in the machine.
        const bool twoEntries = sameLister && a.index != b.index;
        const bool sameUuid   = !x.uuid.empty() && x.uuid == y.uuid;
        const bool sameLuid   = !x.luid.empty() && x.luid == y.luid && (x.nodeMask & y.nodeMask) != 0;
        if (!x.pciAddress.empty() && !y.pciAddress.empty()) {
            // A whole function and a slice of it are neither one adapter nor two that could be used side by side.
            if (x.pciAddress == y.pciAddress) return x.partition == y.partition ? Relation::same : Relation::unknown;
            // Two places, one identifier: one of the two is wrong, and nothing says which.
            return !sameLister && (sameUuid || sameLuid) ? Relation::unknown : Relation::distinct;
        }
        // Windows gives one LUID to an adapter, whatever the driver: two of them, or two node masks, are two adapters.
        if (!x.luid.empty() && !y.luid.empty() && !sameLuid) return Relation::distinct;
        if (twoEntries) return Relation::distinct;
        return (sameUuid || sameLuid) && !sameLister && x.partition == y.partition ? Relation::same : Relation::unknown;
    }

    /// The relation of a view to the views of one piece of hardware.
    Relation relate(const View& view, const std::vector<View>& group) {
        bool same = false;
        for (const View& member : group) {
            const auto relation = relate(view, member);
            if (relation == Relation::distinct) return Relation::distinct;
            same = same || relation == Relation::same;
        }
        return same ? Relation::same : Relation::unknown;
    }

    /// An integrated adapter computes out of the system memory, except when the firmware has set a pool aside for it: a heap
    /// larger than all the memory the system counts cannot be part of it (lm.plan reads it the same way).
    bool sharesHostMemory(const Accelerator& accelerator, const Memory& memory) {
        if (accelerator.kind != GpuKind::integrated) return false;
        std::uint64_t local = 0, shared = 0;
        for (const View& v : accelerator.views) local = std::max(local, v.localBytes), shared = std::max(shared, v.sharedBytes);
        return !(local > memory.totalBytes && shared <= local * 2);
    }

    /// The smallest of the values the views give, so that the order the APIs answer in does not rename the hardware.
    std::string smallest(const std::vector<View>& views, std::string Identity::* member) {
        std::string found;
        for (const View& v : views)
            if (const std::string& value = v.identity.*member; !value.empty() && (found.empty() || value < found)) found = value;
        return found;
    }

    std::string identifierOf(const std::vector<View>& views, bool& persistent) {
        persistent           = true;
        const auto partition = smallest(views, &Identity::partition);
        const auto suffix    = partition.empty() ? std::string() : "/" + partition;
        if (const auto pci = smallest(views, &Identity::pciAddress); !pci.empty()) return "pci:" + pci + suffix;
        if (const auto uuid = smallest(views, &Identity::uuid); !uuid.empty()) return "uuid:" + uuid + suffix;
        persistent = false;   // a LUID changes at each boot, an index with the drivers
        for (const View& v : views)
            if (!v.identity.luid.empty()) return "luid:" + v.identity.luid + ":" + std::to_string(v.identity.nodeMask) + suffix;
        return views.front().api + ":" + std::to_string(views.front().index) + suffix;
    }

    /// The system lists the display of a management controller among the adapters (ASPEED, Matrox): it has no memory and no
    /// API computes on it. Any other adapter is kept, and says why it cannot compute.
    bool isDisplayOnly(const std::vector<View>& views) {
        return std::all_of(views.begin(), views.end(), [](const View& v) {
            return v.api == "system" && v.localBytes == 0 && (v.identity.vendorId == 0x1a03 || v.identity.vendorId == 0x102b);
        });
    }

}   // namespace

int Accelerator::vulkanIndex() const {
    int found = -1;
    for (const View& v : views)
        if (v.api == "vulkan" && v.index >= 0 && (found < 0 || v.index < found)) found = v.index;
    return found;
}

Catalogue catalogue(std::span<const View> views, const Memory& memory, std::string_view vulkanUnavailable) {
    // The views with a PCI address first: they are the ones the others are compared with.
    std::vector<View> ordered(views.begin(), views.end());
    std::stable_partition(ordered.begin(), ordered.end(), [](const View& v) { return !v.identity.pciAddress.empty(); });

    std::vector<std::vector<View>> groups;
    for (const View& view : ordered) {
        std::vector<std::size_t> matching;
        for (std::size_t i = 0; i < groups.size(); ++i)
            if (relate(view, groups[i]) == Relation::same) matching.push_back(i);
        // A view that matches two pieces of hardware cannot be given to either.
        if (matching.size() == 1) groups[matching.front()].push_back(view);
        else groups.push_back({view});
    }
    std::erase_if(groups, isDisplayOnly);

    Catalogue out;
    for (const auto& group : groups) {
        Accelerator a;
        a.views = group;
        a.id    = identifierOf(group, a.persistent);
        // Vulkan names the card; the system probe may only know the vendor and the address.
        const auto  vulkan = std::find_if(group.begin(), group.end(), [](const View& v) { return v.api == "vulkan"; });
        const View& told   = vulkan != group.end() ? *vulkan : group.front();
        a.name             = told.name;
        a.kind             = told.kind;
        a.partition        = smallest(group, &Identity::partition);
        if (a.kind == GpuKind::software) a.unavailable = "rastériseur logiciel : le processeur calcule plus vite seul";
        else if (a.vulkanIndex() < 0) a.unavailable = vulkanUnavailable.empty() ? "aucun pilote Vulkan ne montre cet adaptateur" : std::string(vulkanUnavailable);
        out.accelerators.push_back(std::move(a));
    }

    // An identifier two pieces of hardware give names neither from one session to the next: which of them comes first is up
    // to the drivers. They are numbered to be told apart in this one.
    for (std::size_t i = 0; i < out.accelerators.size(); ++i) {
        const std::string id    = out.accelerators[i].id;
        std::size_t       twins = 1;
        for (std::size_t j = i + 1; j < out.accelerators.size(); ++j)
            if (auto& other = out.accelerators[j]; other.id == id) other.id += "#" + std::to_string(++twins), other.persistent = false;
        if (twins > 1) out.accelerators[i].persistent = false;
    }

    for (std::size_t i = 0; i < groups.size(); ++i)
        for (std::size_t j = 0; j < groups.size(); ++j) {
            const bool apart = i == j || std::any_of(groups[i].begin(), groups[i].end(), [&](const View& v) { return relate(v, groups[j]) == Relation::distinct; });
            if (!apart) out.accelerators[i].mayBe.push_back(out.accelerators[j].id);
        }

    // The processor always has the system memory, with or without an adapter in it.
    out.domains.push_back({"host", memory.totalBytes, true});
    for (auto& a : out.accelerators) {
        if (a.kind == GpuKind::software || sharesHostMemory(a, memory)) {
            a.domain = "host";
            continue;
        }
        a.domain            = a.id;
        std::uint64_t local = 0;
        for (const View& v : a.views) local = std::max(local, v.localBytes);
        out.domains.push_back({a.id, local, false});
    }
    return out;
}

Catalogue catalogue(const Inventory& inventory) {
    if (!inventory.views.empty()) return catalogue(inventory.views, inventory.memory, inventory.vulkanUnavailable);
    std::vector<View> views;
    for (const Gpu& g : inventory.gpus) {
        View v;
        v.api         = g.vulkanIndex >= 0 ? "vulkan" : "system";
        v.index       = g.vulkanIndex;
        v.name        = g.name;
        v.driver      = g.driver;
        v.kind        = g.kind;
        v.identity    = {g.uuid, g.luid, g.nodeMask, g.pciAddress, {}, g.vendorId, g.deviceId};
        v.localBytes  = g.vramTotalBytes;
        v.sharedBytes = g.sharedTotalBytes;
        views.push_back(std::move(v));
    }
    return catalogue(views, inventory.memory, inventory.vulkanUnavailable);
}

const Accelerator* byVulkanIndex(const Catalogue& catalogue, int vulkanIndex) {
    for (const auto& a : catalogue.accelerators)
        for (const View& v : a.views)
            if (v.api == "vulkan" && v.index == vulkanIndex && vulkanIndex >= 0) return &a;
    return nullptr;
}

const Accelerator* byId(const Catalogue& catalogue, std::string_view id) {
    for (const auto& a : catalogue.accelerators)
        if (a.id == id) return &a;
    return nullptr;
}

Reservation reserveUpTo(std::uint64_t wanted, std::uint64_t chunk, std::uint64_t smallest, const std::function<bool(std::uint64_t)>& grow) {
    Reservation   out;
    std::uint64_t piece = std::max<std::uint64_t>(chunk, 1);
    smallest            = std::max<std::uint64_t>(smallest, 1);
    while (out.bytes < wanted) {
        // The last piece may be smaller than `smallest`: it is what is left to take, not a halved one.
        const std::uint64_t step = std::min(piece, wanted - out.bytes);
        ++out.attempts;
        if (grow(step)) out.bytes += step;
        else if (step / 2 >= smallest) piece = step / 2;
        else break;
    }
    return out;
}

Json toJson(const Catalogue& catalogue) {
    Json accelerators = Json::array();
    for (const auto& a : catalogue.accelerators) {
        Json views = Json::array();
        for (const View& v : a.views)
            views.push(Json::object().set("api", v.api).set("index", v.index).set("driver", v.driver).set("pciAddress", v.identity.pciAddress).set("uuid", v.identity.uuid));
        Json mayBe = Json::array();
        for (const auto& id : a.mayBe) mayBe.push(id);
        accelerators.push(Json::object()
                              .set("id", a.id)
                              .set("persistent", a.persistent)
                              .set("name", a.name)
                              .set("domain", a.domain)
                              .set("vulkanIndex", a.vulkanIndex())
                              .set("unavailable", a.unavailable)
                              .set("mayBe", std::move(mayBe))
                              .set("views", std::move(views)));
    }
    Json domains = Json::array();
    for (const auto& d : catalogue.domains) domains.push(Json::object().set("id", d.id).set("totalBytes", d.totalBytes).set("host", d.host));
    return Json::object().set("accelerators", std::move(accelerators)).set("memoryDomains", std::move(domains));
}

}   // namespace lm::hw
