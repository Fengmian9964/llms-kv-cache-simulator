#include "kv_cache.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>

namespace kv {
namespace {

using detail::Location;
namespace fs = std::filesystem;

// Process-local, fixed-size records in native byte order.
using Header = std::array<std::uint64_t, 4>;
constexpr auto record_size = static_cast<std::streamoff>(sizeof(Header) + block_bytes);

Header header_for(std::size_t index, const detail::Slot& slot) {
    return {slot.owner.tenant, slot.owner.session, index, slot.generation};
}

fs::path create_scratch_directory(const fs::path& parent) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    for (unsigned attempt = 0; attempt < 32; ++attempt) {
        auto path = parent / ("kv-swap-" + std::to_string(stamp) + "-" + std::to_string(attempt));
        if (fs::create_directory(path)) {
            return path;
        }
    }
    throw std::runtime_error("Cannot create a fresh swap directory");
}

}  // namespace

const detail::Slot* detail::find_live(const Directory& slots, Handle handle) noexcept {
    if (handle.slot >= slots.size()) {
        return nullptr;
    }
    const auto& slot = slots[handle.slot];
    if (slot.location == Location::vacant || slot.generation != handle.generation) {
        return nullptr;
    }
    return &slot;
}

const detail::Slot* detail::find_owned(const Directory& slots, Session requester, Handle handle) noexcept {
    const auto* slot = find_live(slots, handle);
    return slot != nullptr && slot->owner == requester ? slot : nullptr;
}

Cache::Cache(const fs::path& scratch_parent)
    : scratch_dir_(create_scratch_directory(scratch_parent)),
      swap_path_(scratch_dir_ / "blocks.bin"),
      swap_(swap_path_, std::ios::in | std::ios::out | std::ios::binary | std::ios::trunc) {
    if (!swap_) {
        cleanup_scratch();
        throw std::runtime_error("Cannot open the swap file");
    }
}

Cache::~Cache() {
    cleanup_scratch();
}

void Cache::cleanup_scratch() noexcept {
    swap_.close();
    std::error_code ignored;
    fs::remove(swap_path_, ignored);
    fs::remove(scratch_dir_, ignored);
}

std::optional<Handle> Cache::insert(Session owner, const Block& payload) {
    std::lock_guard lock(mutex_);
    const auto slot = std::find_if(slots_.begin(), slots_.end(), [](const detail::Slot& entry) {
        return entry.location == Location::vacant
            && entry.generation < std::numeric_limits<std::uint64_t>::max();
    });
    if (slot == slots_.end()) {
        return std::nullopt;
    }
    const auto index = static_cast<std::size_t>(slot - slots_.begin());
    evict_resident();
    *slot = {owner, slot->generation + 1, Location::resident};
    resident_.emplace(Resident{index, payload});
    return Handle{index, slot->generation};
}

std::optional<Block> Cache::read(Session requester, Handle handle) {
    std::lock_guard lock(mutex_);
    const auto* entry = detail::find_owned(slots_, requester, handle);
    if (entry == nullptr) {
        return std::nullopt;
    }
    if (entry->location == Location::swapped) {
        // Stage and validate the incoming record before changing the resident set.
        const auto incoming = load_swapped(handle.slot);
        evict_resident();
        resident_.emplace(Resident{handle.slot, incoming});
        slots_[handle.slot].location = Location::resident;
    }
    return resident_->payload;
}

bool Cache::retire(Session requester, Handle handle) {
    std::lock_guard lock(mutex_);
    const auto* entry = detail::find_owned(slots_, requester, handle);
    if (entry == nullptr) {
        return false;
    }
    if (entry->location == Location::resident) {
        resident_.reset();
    }
    // Retain the generation for retirement and future slot reuse.
    slots_[handle.slot].location = Location::vacant;
    return true;
}

Activity Cache::activity() const {
    std::lock_guard lock(mutex_);
    return {
        swap_reads_,
        swap_writes_,
        resident_ ? std::optional{resident_->slot} : std::nullopt,
    };
}

void Cache::evict_resident() {
    if (!resident_) {
        return;
    }
    const auto index = resident_->slot;
    auto& slot = slots_[index];
    const auto header = header_for(index, slot);
    ++swap_writes_;
    swap_.clear();
    swap_.seekp(static_cast<std::streamoff>(index) * record_size);
    swap_.write(reinterpret_cast<const char*>(header.data()), sizeof(header));
    swap_.write(reinterpret_cast<const char*>(resident_->payload.data()), block_bytes);
    swap_.flush();
    if (!swap_) {
        throw std::runtime_error("Swap write failed");
    }
    slot.location = Location::swapped;
    resident_.reset();
}

Block Cache::load_swapped(std::size_t index) {
    Header header{};
    ++swap_reads_;
    swap_.clear();
    swap_.seekg(static_cast<std::streamoff>(index) * record_size);
    swap_.read(reinterpret_cast<char*>(header.data()), sizeof(header));
    if (!swap_ || header != header_for(index, slots_[index])) {
        throw std::runtime_error("Swap metadata does not match the authorized block");
    }
    Block incoming{};
    swap_.read(reinterpret_cast<char*>(incoming.data()), block_bytes);
    if (!swap_) {
        throw std::runtime_error("Swap read failed");
    }
    return incoming;
}

}  // namespace kv
