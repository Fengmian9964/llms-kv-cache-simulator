#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>

namespace kv {

inline constexpr std::size_t block_bytes = 4096;
inline constexpr std::size_t logical_slots = 2;
using Block = std::array<std::uint8_t, block_bytes>;

// Constructed by trusted service code after request authentication.
struct Session {
    std::uint64_t tenant;
    std::uint64_t session;
    bool operator==(const Session&) const = default;
};

struct Handle {
    std::size_t slot;
    std::uint64_t generation;
};

namespace detail {

enum class Location { vacant, resident, swapped };

struct Slot {
    Session owner{};
    std::uint64_t generation = 0;
    Location location = Location::vacant;
};

using Directory = std::array<Slot, logical_slots>;

// Metadata-only operations. Cache always calls find_owned for tenant requests.
const Slot* find_live(const Directory& slots, Handle handle) noexcept;
const Slot* find_owned(const Directory& slots, Session requester, Handle handle) noexcept;

}  // namespace detail

struct Activity {
    std::size_t swap_reads;
    std::size_t swap_writes;
    std::optional<std::size_t> resident_slot;
    bool operator==(const Activity&) const = default;
};

class Cache {
public:
    // Allocation of the swap directory is scoped to a trusted scratch parent.
    explicit Cache(const std::filesystem::path& scratch_parent);
    ~Cache();

    std::optional<Handle> insert(Session owner, const Block& payload);
    std::optional<Block> read(Session requester, Handle handle);
    bool retire(Session requester, Handle handle);

    // Internal counters for the experiment, including the current resident slot.
    Activity activity() const;

private:
    struct Resident {
        std::size_t slot;
        Block payload;
    };

    void evict_resident();
    Block load_swapped(std::size_t slot);
    void cleanup_scratch() noexcept;

    mutable std::mutex mutex_;
    detail::Directory slots_{};
    std::optional<Resident> resident_;
    std::size_t swap_reads_ = 0;
    std::size_t swap_writes_ = 0;
    std::filesystem::path scratch_dir_;
    std::filesystem::path swap_path_;
    std::fstream swap_;
};

}  // namespace kv
