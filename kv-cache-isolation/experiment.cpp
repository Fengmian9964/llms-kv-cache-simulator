#include "kv_cache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using Ns = std::chrono::duration<double, std::nano>;
using Us = std::chrono::duration<double, std::micro>;

constexpr kv::Session chat{1, 7};
constexpr kv::Session translation{2, 7};
constexpr kv::Session other_chat{1, 8};

void check(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

kv::Block sample_block(unsigned seed) {
    kv::Block result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = static_cast<std::uint8_t>(seed + 17 * i + i / 32);
    }
    return result;
}

// Nearest rank on an ordered sample, with the percentile in [1, 100].
double percentile(std::vector<double> values, std::size_t percent) {
    std::sort(values.begin(), values.end());
    return values.at((percent * values.size() + 99) / 100 - 1);
}

void lifecycle_checks(const std::filesystem::path& scratch, std::ostream& csv) {
    kv::Cache cache(scratch);
    const auto chat_bytes = sample_block(11);
    const auto translation_bytes = sample_block(23);
    const auto replacement = sample_block(37);

    const auto a = cache.insert(chat, chat_bytes).value();
    check(cache.read(chat, a) == chat_bytes, "Owner could not read a resident block");
    const auto resident = cache.activity();
    check(!cache.read(translation, a), "Same session number in a different tenant was accepted");
    check(!cache.read(other_chat, a), "Another session in the same tenant was accepted");
    check(!cache.read(chat, {kv::logical_slots, a.generation}), "Invalid slot was accepted");
    check(cache.activity() == resident, "Denied resident requests changed cache activity");
    std::cout << "PASS resident: owner succeeds; other tenant/session and invalid slot are denied.\n";

    const auto b = cache.insert(translation, translation_bytes).value();
    auto after_swap = cache.activity();
    check(after_swap == kv::Activity{0, 1, b.slot}, "Insertion did not evict chat to the swap file");
    check(!cache.insert(chat, replacement), "Insert exceeded the logical slot limit");
    check(!cache.read(translation, a), "Cross-tenant restore was accepted");
    check(!cache.retire(translation, a), "Cross-tenant retirement was accepted");
    check(cache.activity() == after_swap, "Denied restore changed swap I/O or residency");
    check(cache.read(chat, a) == chat_bytes, "Restored bytes differ from the original bytes");
    check(cache.activity() == kv::Activity{1, 2, a.slot}, "Owner did not perform a real restore");
    std::cout << "PASS swap: cross-tenant request caused no swap I/O; owner restored all 4096 bytes.\n";

    check(cache.read(translation, b) == translation_bytes, "Translation restore changed its payload");
    check(cache.retire(chat, a), "Owner could not retire its swapped block");
    check(!cache.read(chat, a), "Retired block was still accessible");
    const auto a2 = cache.insert(chat, replacement).value();
    check(a2.slot == a.slot && a2.generation == a.generation + 1, "Slot was not reused as intended");
    const auto after_reuse = cache.activity();
    check(!cache.read(chat, a), "The original owner could read through its obsolete handle");
    check(!cache.retire(chat, a), "The obsolete handle retired the replacement block");
    check(cache.activity() == after_reuse, "Obsolete handle changed swap I/O or residency");
    check(cache.read(chat, a2) == replacement, "New handle did not read replacement bytes");
    check(cache.read(translation, b) == translation_bytes, "Could not evict the replacement block");
    const auto replacement_swapped = cache.activity();
    check(!cache.read(chat, a), "Obsolete handle could restore the swapped replacement block");
    check(cache.activity() == replacement_swapped, "Obsolete handle caused swap I/O");
    check(cache.read(chat, a2) == replacement, "New generation could not restore the replacement block");
    std::cout << "PASS reuse: same slot and owner, generation " << a.generation << " -> " << a2.generation
              << "; old handle is denied for resident reads, restores and retirement.\n";

    std::atomic<bool> concurrent_ok{true};
    const auto read_many = [&](kv::Session session, kv::Handle handle, const kv::Block& expected) {
        try {
            for (int i = 0; i < 64; ++i) {
                if (cache.read(session, handle) != expected) {
                    concurrent_ok.store(false);
                }
            }
        } catch (const std::exception&) {
            concurrent_ok.store(false);
        }
    };
    {
        std::jthread reader_a([&] { read_many(chat, a2, replacement); });
        std::jthread reader_b([&] { read_many(translation, b, translation_bytes); });
    }
    check(concurrent_ok.load(), "Concurrent session reads did not preserve their own payloads");
    std::cout << "PASS concurrency: two threads each read their own complete payload 64 times.\n";

    // Alternate sessions so each timed access restores one slot and writes the previous one.
    check(cache.read(translation, b) == translation_bytes, "Restore warm-up failed");
    const auto before_timing = cache.activity();
    std::vector<double> latencies;
    latencies.reserve(200);
    for (std::size_t i = 0; i < 200; ++i) {
        const bool use_chat = i % 2 == 0;
        const auto start = Clock::now();
        const auto payload = cache.read(use_chat ? chat : translation, use_chat ? a2 : b);
        const auto elapsed = Us(Clock::now() - start).count();
        check(payload == (use_chat ? replacement : translation_bytes), "Timing run returned incorrect bytes");
        latencies.push_back(elapsed);
        csv << "swap," << i + 1 << ",,,,";
        csv << elapsed << '\n';
    }
    const auto end = cache.activity();
    check(end.swap_reads == before_timing.swap_reads + latencies.size()
              && end.swap_writes == before_timing.swap_writes + latencies.size(),
          "Each timed swap must contain one read and one write");
    std::cout << "Swap path (200 accesses): median " << percentile(latencies, 50)
              << " us, p95 " << percentile(latencies, 95) << " us.\n";
}

struct Request {
    kv::Session session;
    kv::Handle handle;
};

struct Batch {
    double ns_per_lookup;
    std::uint64_t checksum;
};

template<class Lookup>
Batch time_batch(const std::vector<Request>& requests, Lookup lookup) {
    constexpr std::size_t repeats = 512;
    std::uint64_t checksum = 0;
    const auto start = Clock::now();
    for (std::size_t i = 0; i < repeats; ++i) {
        for (const auto& request : requests) {
            const auto* entry = lookup(request);
            checksum += entry ? entry->generation : 0;
        }
    }
    return {Ns(Clock::now() - start).count() / (repeats * requests.size()), checksum};
}

void authorization_benchmark(std::ostream& csv) {
    // The baseline uses only synthetic metadata. It cannot access any KV payload.
    using kv::detail::Location;
    const kv::detail::Directory slots{{
        {chat, 11, Location::resident}, {translation, 29, Location::swapped},
    }};
    std::vector<Request> requests;
    std::mt19937 rng(20261230);
    requests.reserve(4096);
    for (std::size_t i = 0; i < 4096; ++i) {
        const std::size_t index = rng() % slots.size();
        requests.push_back({slots[index].owner, {index, slots[index].generation}});
    }
    const auto lifecycle_only = [&] {
        return time_batch(requests, [&](const Request& r) { return kv::detail::find_live(slots, r.handle); });
    };
    const auto scoped = [&] {
        return time_batch(requests, [&](const Request& r) { return kv::detail::find_owned(slots, r.session, r.handle); });
    };

    check(lifecycle_only().checksum == scoped().checksum, "Benchmark warm-up disagreed on legal requests");
    std::vector<double> base_times, guarded_times, deltas;
    for (std::size_t i = 0; i < 31; ++i) {
        Batch base{}, guarded{};
        if (i % 2 == 0) {
            base = lifecycle_only();
            guarded = scoped();
        } else {
            guarded = scoped();
            base = lifecycle_only();
        }
        check(base.checksum != 0 && base.checksum == guarded.checksum, "Lookup paths disagreed");
        base_times.push_back(base.ns_per_lookup);
        guarded_times.push_back(guarded.ns_per_lookup);
        deltas.push_back(guarded.ns_per_lookup - base.ns_per_lookup);
        csv << "lookup," << i + 1 << ',' << base_times.back() << ',' << guarded_times.back()
            << ',' << deltas.back() << ",\n";
    }
    std::cout << "Metadata lookup (31 paired batches, 2097152 lookups per path per batch):\n"
              << "  lifecycle only median: " << percentile(base_times, 50) << " ns\n"
              << "  with owner checks median: " << percentile(guarded_times, 50) << " ns\n"
              << "  median paired difference: " << percentile(deltas, 50) << " ns"
              << " [p05 " << percentile(deltas, 5) << ", p95 " << percentile(deltas, 95) << "]\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: kv_cache_experiment.exe <existing-scratch-directory> <timings.csv>\n";
        return 2;
    }
    try {
        std::ofstream csv(argv[2]);
        csv.exceptions(std::ios::badbit | std::ios::failbit);
        csv << std::fixed << std::setprecision(6)
            << "experiment,sample,lifecycle_ns,scoped_ns,paired_delta_ns,swap_us\n";
        std::cout << std::fixed << std::setprecision(3);
        lifecycle_checks(argv[1], csv);
        authorization_benchmark(csv);
        csv.close();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
