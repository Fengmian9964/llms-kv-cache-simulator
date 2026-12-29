#include <algorithm>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

enum class App { chat, translation };

constexpr int kRamCapacity = 12;
constexpr int kTokensPerBlock = 16;

struct Block {
    std::string_view id;
    App owner;
    int bits;
    bool resident = false;
    bool disk_copy = false;
    int last_use = 0;

    int units() const { return bits / 2; }
};

using Blocks = std::vector<Block>;
using BlockIds = std::vector<std::size_t>;

std::string block_names(const Blocks& blocks, const BlockIds& ids) {
    std::string names;
    for (const auto id : ids) {
        if (!names.empty()) {
            names += "、";
        }
        names += blocks.at(id).id;
    }
    return names.empty() ? "无" : names;
}

int used_ram(const Blocks& blocks) {
    int used = 0;
    for (const auto& block : blocks) {
        if (block.resident) {
            used += block.units();
        }
    }
    return used;
}

BlockIds missing_blocks(const Blocks& blocks, App active) {
    BlockIds missing;
    for (std::size_t id = 0; id < blocks.size(); ++id) {
        if (blocks[id].owner == active && !blocks[id].resident) {
            missing.push_back(id);
        }
    }
    return missing;
}

BlockIds make_room(Blocks& blocks, App active, const BlockIds& incoming) {
    int needed = 0;
    for (const auto id : incoming) {
        needed += blocks.at(id).units();
    }
    BlockIds candidates;
    for (std::size_t id = 0; id < blocks.size(); ++id) {
        const auto& block = blocks[id];
        if (block.resident && block.owner != active && block.disk_copy) {
            candidates.push_back(id);
        }
    }
    // LCTRU 的课堂简化版：大块优先，同尺寸里越久没用越先回收。
    std::stable_sort(candidates.begin(), candidates.end(), [&blocks](auto left, auto right) {
        const auto& a = blocks[left];
        const auto& b = blocks[right];
        if (a.units() != b.units()) {
            return a.units() > b.units();
        }
        return a.last_use < b.last_use;
    });
    BlockIds evicted;
    for (const auto id : candidates) {
        if (used_ram(blocks) + needed <= kRamCapacity) {
            break;
        }
        blocks[id].resident = false;
        evicted.push_back(id);
    }
    if (used_ram(blocks) + needed > kRamCapacity) {
        throw std::runtime_error("接下来要用的工作集超出这次实验的内存预算");
    }
    return evicted;
}

void put_in_ram(Blocks& blocks, const BlockIds& ids, int turn) {
    for (const auto id : ids) {
        blocks.at(id).resident = true;
        blocks.at(id).last_use = turn;
    }
}

void finish_turn(Blocks& blocks, App active, int turn) {
    for (auto& block : blocks) {
        if (block.owner == active && block.resident) {
            // 两个 App 第一次请求产生的块都视为已修改，返回阶段做磁盘备份。
            block.disk_copy = true;
            block.last_use = turn;
        }
    }
}

void show_ram(const Blocks& blocks) {
    BlockIds residents;
    for (std::size_t id = 0; id < blocks.size(); ++id) {
        if (blocks[id].resident) {
            residents.push_back(id);
        }
    }
    std::cout << "  RAM " << used_ram(blocks) << '/' << kRamCapacity << "："
              << block_names(blocks, residents) << '\n';
}

struct Timing {
    std::string_view label;
    double disk_ms_per_unit;
    double recompute_ms_per_block;
};

struct RecoveryPlan {
    BlockIds read;
    BlockIds recompute;
    double disk_ms = 0;
    double compute_ms = 0;

    double elapsed_ms() const { return std::max(disk_ms, compute_ms); }
};

RecoveryPlan choose_recovery(const Blocks& blocks, const BlockIds& missing, const Timing& timing) {
    // 这个演示只枚举很小的缺块集合。原论文按压缩档位规划。
    if (missing.size() > 16) {
        throw std::runtime_error("缺块数超出枚举实验范围");
    }
    RecoveryPlan best;
    double best_ms = std::numeric_limits<double>::infinity();
    const auto choices = std::size_t{1} << missing.size();
    for (std::size_t read_mask = 0; read_mask < choices; ++read_mask) {
        RecoveryPlan plan;
        bool possible = true;
        for (std::size_t i = 0; i < missing.size(); ++i) {
            const auto id = missing[i];
            if ((read_mask & (std::size_t{1} << i)) != 0) {
                if (!blocks.at(id).disk_copy) {
                    possible = false;
                    break;
                }
                plan.read.push_back(id);
                plan.disk_ms += blocks[id].units() * timing.disk_ms_per_unit;
            } else {
                plan.recompute.push_back(id);
                plan.compute_ms += timing.recompute_ms_per_block;
            }
        }
        // 同耗时时保留枚举遇到的第一组，保证演示结果可重复。
        if (possible && plan.elapsed_ms() < best_ms) {
            best_ms = plan.elapsed_ms();
            best = plan;
        }
    }
    return best;
}

int main() {
    Blocks blocks{
        {"A1", App::chat, 8}, {"A2", App::chat, 8}, {"A3", App::chat, 4},
        {"A4", App::chat, 2}, {"B1", App::translation, 8}, {"B2", App::translation, 4},
    };
    std::cout << "块大小：" << kTokensPerBlock << " token；RAM 预算：" << kRamCapacity
              << " 单位。8/4/2 位块分别占 4/2/1 单位。\n\n";

    std::cout << "1. 聊天 App 回复完毕，提前写好 A 的磁盘副本\n";
    const auto chat = missing_blocks(blocks, App::chat);
    make_room(blocks, App::chat, chat);
    put_in_ram(blocks, chat, 1);
    finish_turn(blocks, App::chat, 1);
    show_ram(blocks);

    std::cout << "\n2. 切到翻译 App，腾空间并生成 B 的缓存\n";
    const auto translation = missing_blocks(blocks, App::translation);
    const auto chat_evicted = make_room(blocks, App::translation, translation);
    std::cout << "  释放 RAM：" << block_names(blocks, chat_evicted) << '\n';
    put_in_ram(blocks, translation, 2);
    finish_turn(blocks, App::translation, 2);
    show_ram(blocks);

    std::cout << "\n3. 切回聊天 App，先为缺失的块腾位置\n";
    const auto missing = missing_blocks(blocks, App::chat);
    const auto translation_evicted = make_room(blocks, App::chat, missing);
    std::cout << "  释放 RAM：" << block_names(blocks, translation_evicted) << '\n';
    show_ram(blocks);
    std::cout << "  需要恢复：" << block_names(blocks, missing) << "\n\n";

    const Timing timings[] = {
        {"基准", 1.00, 5.00},
        {"只加快读盘", 0.25, 5.00},
        {"只加快重算", 1.00, 1.50},
        {"只放慢读盘", 3.00, 5.00},
    };
    std::cout << std::fixed << std::setprecision(2);
    for (const auto& timing : timings) {
        const auto plan = choose_recovery(blocks, missing, timing);
        auto restored = blocks;
        put_in_ram(restored, plan.read, 3);
        put_in_ram(restored, plan.recompute, 3);
        std::cout << timing.label << "（读盘 " << timing.disk_ms_per_unit << " ms/单位，重算 "
                  << timing.recompute_ms_per_block << " ms/块）\n"
                  << "  读盘 " << block_names(blocks, plan.read) << "，耗时 " << plan.disk_ms
                  << " ms；重算 " << block_names(blocks, plan.recompute) << "，耗时 "
                  << plan.compute_ms << " ms\n"
                  << "  估算恢复耗时 " << plan.elapsed_ms() << " ms\n";
        show_ram(restored);
    }
}
