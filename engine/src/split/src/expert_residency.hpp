// Choose cold experts for RAM without taking a size pool below the cache's window floor.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace fnx {

struct ExpertResidency {
    std::vector<std::vector<char>> resident;
    double moved = 0;
    int count = 0;
};

// sizes are whole experts' (gate|up, down) bytes. Every card scales both by its FF slice, so these
// are the same pools Up::expert_cache builds from the sliced strides, including unequal card splits.
inline ExpertResidency expert_residency(const std::vector<std::pair<size_t, size_t>>& sizes,
                                      const std::vector<double>& score, int nexp, int floor,
                                      double want, int extra, const uint8_t* owner = nullptr, int rank = 0) {
    std::vector<std::pair<size_t, size_t>> pools;
    std::vector<int> pool_of, left;
    for (const auto& size : sizes) {
        auto it = std::find(pools.begin(), pools.end(), size);
        if (it == pools.end()) {
            pools.push_back(size);
            left.push_back(0);
            it = pools.end() - 1;
        }
        const int p = (int) (it - pools.begin());
        pool_of.push_back(p);
        const size_t l = pool_of.size() - 1;
        for (int e = 0; e < nexp; ++e)
            if (!owner || owner[l * nexp + e] == rank) ++left[(size_t) p];
    }
    std::vector<int> floors(left.size(), floor);
    for (size_t p = 0; p < left.size(); ++p) {
        if (owner && left[p] > 0) floors[p] = std::min(floor, left[p]);
        else if (left[p] < floor) throw std::runtime_error("expert residency: a size pool has fewer experts than a window needs");
    }
    std::vector<int> order(sizes.size() * (size_t) nexp);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[(size_t) a] < score[(size_t) b]; });
    ExpertResidency plan;
    plan.resident.assign(sizes.size(), std::vector<char>((size_t) nexp, 1));
    int added = 0;
    for (int i : order) {
        if (owner && owner[i] != rank) {
            plan.resident[(size_t) (i / nexp)][(size_t) (i % nexp)] = 0;
        }
    }
    for (int i : order) {
        if (plan.moved >= want && added >= extra) break;
        const size_t l = (size_t) (i / nexp), p = (size_t) pool_of[l];
        if (left[p] == floors[p] || (owner && owner[i] != rank)) continue;
        if (plan.moved >= want) ++added;
        plan.resident[l][(size_t) (i % nexp)] = 0;
        --left[p];
        plan.moved += (double) sizes[l].first + sizes[l].second;
        ++plan.count;
    }
    if (plan.moved < want || added < extra)
        throw std::runtime_error("expert residency: requested RAM placement leaves too few slots for a window in every size pool");
    return plan;
}

// Keep likely-resident experts balanced across the cards and assign the
// remaining experts in proportion to the host links' expected transfer rates.
inline std::vector<uint8_t> ep2_link_owners(const std::vector<std::pair<size_t, size_t>>& sizes,
                                            const std::vector<double>& score, int nexp, int local_floor,
                                            int narrow, double hot_bytes, double narrow_share, bool cold_on_wide = false) {
    double total_bytes = 0.;
    for (const auto& [gu, dn] : sizes) total_bytes += (double) (gu + dn) * nexp;
    const auto hot = expert_residency(sizes, score, nexp, 2 * local_floor, std::max(0., total_bytes - hot_bytes), 0);
    std::vector<uint8_t> owner(score.size(), (uint8_t) (1 - narrow));
    for (size_t l = 0; l < sizes.size(); ++l) {
        const size_t base = l * nexp;
        std::vector<int> order(nexp);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[base + a] > score[base + b]; });
        const auto cold = std::stable_partition(order.begin(), order.end(), [&](int e) { return hot.resident[l][e] != 0; });
        double load[2] = {};
        int local_hot = 0;
        for (auto i = order.begin(); i != cold;) {
            const int first = load[0] <= load[1] ? 0 : 1;
            for (int p = 0; p < 2 && i != cold; ++p, ++i) {
                const int rank = first ^ p;
                owner[base + *i] = (uint8_t) rank;
                load[rank] += score[base + *i];
                local_hot += rank == narrow;
            }
        }
        if (cold_on_wide) continue;
        const int keep = nexp / 2 - local_hot;
        if (!keep) continue;
        const auto sum = [&](auto first, auto last) {
            return std::accumulate(first, last, 0., [&](double v, int e) { return v + score[base + e]; });
        };
        const double target = narrow_share * sum(cold, order.end());
        auto best = cold;
        double weight = sum(cold, cold + keep), best_error = std::abs(weight - target);
        for (auto first = cold + 1; first <= order.end() - keep; ++first) {
            weight += score[base + first[keep - 1]] - score[base + first[-1]];
            const double error = std::abs(weight - target);
            if (error < best_error) {
                best = first;
                best_error = error;
            }
        }
        for (auto i = best; i != best + keep; ++i) owner[base + *i] = (uint8_t) narrow;
    }
    return owner;
}

}  // namespace fnx
