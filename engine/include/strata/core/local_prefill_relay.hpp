// Opt-in, local two-GPU relay for streamed prompt experts on asymmetric PCIe links.
#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "strata/core/on_device.hpp"

#if defined(CUDART_VERSION) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(SYCL_LANGUAGE_VERSION)
namespace strata::core {

class LocalPrefillRelay {
    static constexpr size_t kSlotBytes = 4 * 1024 * 1024;
    static constexpr int kMaxSlots = 8;
    static constexpr int kDirectBeforeEvs = 8;
    static constexpr size_t kMaxDirectMarks = 128;   // power of 2; at <=50% direct with ring<=256, max ~128 in flight
    unsigned char* slots_[kMaxSlots]{};
    cudaStream_t upload_ = nullptr;
    cudaStream_t direct_stream_ = nullptr;
    cudaEvent_t ready_[kMaxSlots]{}, done_[kMaxSlots]{}, before_ = nullptr;
    cudaEvent_t direct_before_[kDirectBeforeEvs]{};
    cudaEvent_t direct_done_[kMaxDirectMarks]{};
    size_t direct_mark_entry_[kMaxDirectMarks]{};
    std::atomic<size_t> marks_head_{0};
    std::atomic<size_t> marks_tail_{0};
    bool used_[kMaxSlots]{}, active_ = false;
    int n_slots_ = 2;
    int direct_pct_ = 0;
    int direct_acc_ = 0;
    size_t direct_before_next_ = 0;
    int donor_ = -1, receiver_ = -1;
    size_t next_ = 0, chunk_blobs_ = 0, chunk_bytes_ = 0;
    size_t chunk_direct_staged_bytes_ = 0;
    size_t chunk_direct_stripe_blobs_ = 0, chunk_direct_stripe_bytes_ = 0;
    int64_t chunk_pos_ = 0, chunk_tokens_ = 0;

    static int link_width(const char* bus) {
        char path[128];
        std::snprintf(path, sizeof path, "/sys/bus/pci/devices/%s/current_link_width", bus);
        for (char* c = path; *c != '\0'; ++c) *c = (char) std::tolower((unsigned char) *c);
        std::FILE* file = std::fopen(path, "r");
        if (file == nullptr) return 0;
        int width = 0;
        if (std::fscanf(file, "%d", &width) != 1) width = 0;
        std::fclose(file);
        return width;
    }

    static cudaError_t enable_peer(int other) {
        const cudaError_t e = cudaDeviceEnablePeerAccess(other, 0);
        if (e == cudaErrorPeerAccessAlreadyEnabled) { (void) cudaGetLastError(); return cudaSuccess; }
        return e;
    }
public:
    LocalPrefillRelay() = default;
    LocalPrefillRelay(const LocalPrefillRelay&) = delete;
    LocalPrefillRelay& operator=(const LocalPrefillRelay&) = delete;

    static bool requested() {
        const char* e = std::getenv("STRATA_LOCAL_PREFILL_RELAY");
        return e != nullptr && e[0] == '1';
    }
    bool active() const { return active_; }
    int receiver() const { return receiver_; }
    bool direct_striping() const { return active_ && direct_pct_ > 0 && direct_stream_ != nullptr; }
    size_t submitted_bytes() const { return chunk_bytes_; }
    cudaError_t open(int device) {
        return requested() ? open(device, "STRATA_LOCAL_PREFILL_RELAY", true, 0) : cudaSuccess;
    }
    cudaError_t open(int device, const char* setting, bool allow_prefill_tuning = false, int forced_slots = 0) {
        if (active_) return cudaSuccess;
        int count = 0, can01 = 0, can10 = 0;
        cudaError_t e = cudaGetDeviceCount(&count);
        if (e != cudaSuccess) return e;
        if (count != 2) return cudaErrorPeerAccessUnsupported;
        char bus[2][32]{};
        for (int i = 0; i < 2; ++i) {
            e = cudaDeviceGetPCIBusId(bus[i], sizeof bus[i], i);
            if (e != cudaSuccess) return e;
        }
        const int width[] = {link_width(bus[0]), link_width(bus[1])};
        const char* override = std::getenv("STRATA_LOCAL_PREFILL_RELAY_DONOR");
        if (override != nullptr) {
            if ((override[0] != '0' && override[0] != '1') || override[1] != '\0') return cudaErrorInvalidValue;
            donor_ = override[0] - '0';
        } else if (width[0] > 0 && width[1] > 0 && width[0] != width[1]) {
            donor_ = width[0] > width[1] ? 0 : 1;
        } else {
            return cudaErrorNotSupported;
        }
        receiver_ = 1 - donor_;
        if (device != receiver_) return cudaSuccess;
        e = cudaDeviceCanAccessPeer(&can01, 0, 1);
        if (e == cudaSuccess) e = cudaDeviceCanAccessPeer(&can10, 1, 0);
        if (e != cudaSuccess) return e;
        if (!can01 || !can10) return cudaErrorPeerAccessUnsupported;
        n_slots_ = 2;
        if (forced_slots > 0) {
            n_slots_ = std::clamp(forced_slots, 2, kMaxSlots);
        } else if (allow_prefill_tuning) {
            if (const char* sv = std::getenv("STRATA_PREFILL_RELAY_SLOTS"); sv != nullptr && sv[0] != '\0')
                n_slots_ = std::clamp(std::atoi(sv), 2, kMaxSlots);
        }
        direct_pct_ = 0;
        if (allow_prefill_tuning) {
            if (const char* dv = std::getenv("STRATA_PREFILL_RELAY_DIRECT_PCT"); dv != nullptr && dv[0] != '\0')
                direct_pct_ = std::clamp(std::atoi(dv), 0, 50);
        }
        {
            const OnDevice on(receiver_);
            if ((e = enable_peer(donor_)) == cudaSuccess)
                e = cudaEventCreateWithFlags(&before_, cudaEventDisableTiming);
            for (int i = 0; e == cudaSuccess && i < n_slots_; ++i)
                e = cudaEventCreateWithFlags(&done_[i], cudaEventDisableTiming);
            if (e == cudaSuccess && direct_pct_ > 0) {
                e = cudaStreamCreateWithFlags(&direct_stream_, cudaStreamNonBlocking);
                for (int i = 0; e == cudaSuccess && i < kDirectBeforeEvs; ++i)
                    e = cudaEventCreateWithFlags(&direct_before_[i], cudaEventDisableTiming);
                for (size_t i = 0; e == cudaSuccess && i < kMaxDirectMarks; ++i)
                    e = cudaEventCreateWithFlags(&direct_done_[i], cudaEventDisableTiming);
            }
        }
        if (e != cudaSuccess) return e;
        {
            const OnDevice on(donor_);
            if ((e = enable_peer(receiver_)) == cudaSuccess)
                e = cudaStreamCreateWithFlags(&upload_, cudaStreamNonBlocking);
            for (int i = 0; e == cudaSuccess && i < n_slots_; ++i) {
                e = cudaMalloc((void**) &slots_[i], kSlotBytes);
                if (e == cudaSuccess) e = cudaEventCreateWithFlags(&ready_[i], cudaEventDisableTiming);
            }
        }
        if (e != cudaSuccess) return e;
        active_ = true;
        std::fprintf(stderr, "strata: %s active: RAM -> CUDA%d [%s x%d] -> CUDA%d [%s x%d]; %d x 4 MiB%s",
                     setting, donor_, bus[donor_], width[donor_], receiver_, bus[receiver_], width[receiver_], n_slots_,
                     direct_pct_ > 0 ? "" : "\n");
        if (direct_pct_ > 0) {
            std::fprintf(stderr, " (+ %d%% dual-link direct on CUDA%d x%d)\n", direct_pct_, receiver_, width[receiver_]);
        }
        return cudaSuccess;
    }

    cudaError_t begin_chunk(cudaStream_t consumer, int64_t pos, int64_t tokens) {
        if (!active_) return cudaSuccess;
        chunk_pos_ = pos;
        chunk_tokens_ = tokens;
        chunk_blobs_ = chunk_bytes_ = chunk_direct_staged_bytes_ = 0;
        chunk_direct_stripe_blobs_ = chunk_direct_stripe_bytes_ = 0;
        direct_acc_ = 0;
        marks_head_.store(0, std::memory_order_relaxed);
        marks_tail_.store(0, std::memory_order_relaxed);
        {
            const OnDevice on(receiver_);
            cudaError_t e = cudaEventRecord(before_, consumer);
            if (e != cudaSuccess) return e;
            if (direct_stream_ != nullptr) {
                e = cudaStreamWaitEvent(direct_stream_, before_, 0);
                if (e != cudaSuccess) return e;
            }
        }
        const OnDevice on(donor_);
        return cudaStreamWaitEvent(upload_, before_, 0);
    }

    // Dual-link striping: when entry_idx != SIZE_MAX and STRATA_PREFILL_RELAY_DIRECT_PCT > 0, send ~direct_pct_%
    // of pinned blobs directly over the receiver's own PCIe link on direct_stream_ in parallel with CUDA0 x16+NVLink.
    // The compute stream MUST call wait_direct_up_to(compute_stream, k) whenever it waits on m.copied[k % ring].
    cudaError_t copy(void* dst, const void* src, size_t bytes, cudaStream_t consumer, bool staged,
                     size_t entry_idx = SIZE_MAX) {
        // Stager events and its buffers belong to the receiver. Keep this upload there, including pageable fallback.
        if (staged) {
            const cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, consumer);
            if (e == cudaSuccess) chunk_direct_staged_bytes_ += bytes;
            return e;
        }
        if (dst == nullptr || src == nullptr) return cudaErrorInvalidValue;
        if (direct_pct_ > 0 && direct_stream_ != nullptr && entry_idx != SIZE_MAX) {
            direct_acc_ += direct_pct_;
            if (direct_acc_ >= 100) {
                direct_acc_ -= 100;
                const size_t h = marks_head_.load(std::memory_order_relaxed);
                const size_t t = marks_tail_.load(std::memory_order_acquire);
                if (h - t < kMaxDirectMarks - 4) {
                    const OnDevice receiver(receiver_);
                    const int bev = (int) (direct_before_next_++ % (size_t) kDirectBeforeEvs);
                    const size_t mslot = h & (kMaxDirectMarks - 1);
                    cudaError_t e = cudaEventRecord(direct_before_[bev], consumer);
                    if (e == cudaSuccess) e = cudaStreamWaitEvent(direct_stream_, direct_before_[bev], 0);
                    if (e == cudaSuccess) e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, direct_stream_);
                    if (e == cudaSuccess) e = cudaEventRecord(direct_done_[mslot], direct_stream_);
                    if (e != cudaSuccess) return e;
                    direct_mark_entry_[mslot] = entry_idx;
                    marks_head_.store(h + 1, std::memory_order_release);
                    ++chunk_direct_stripe_blobs_;
                    chunk_direct_stripe_bytes_ += bytes;
                    return cudaSuccess;
                }
            }
        }
        const OnDevice donor(donor_);
        for (size_t off = 0; off < bytes; off += kSlotBytes) {
            const int slot = int(next_++ % (size_t) n_slots_);
            const size_t n = std::min(kSlotBytes, bytes - off);
            if (used_[slot]) {
                const cudaError_t e = cudaStreamWaitEvent(upload_, done_[slot], 0);
                if (e != cudaSuccess) return e;
            }
            cudaError_t e = cudaMemcpyAsync(slots_[slot], static_cast<const unsigned char*>(src) + off,
                                            n, cudaMemcpyHostToDevice, upload_);
            if (e == cudaSuccess) e = cudaEventRecord(ready_[slot], upload_);
            if (e != cudaSuccess) return e;
            {
                const OnDevice receiver(receiver_);
                e = cudaStreamWaitEvent(consumer, ready_[slot], 0);
                if (e == cudaSuccess)
                    e = cudaMemcpyPeerAsync(static_cast<unsigned char*>(dst) + off, receiver_, slots_[slot], donor_, n, consumer);
                if (e == cudaSuccess) e = cudaEventRecord(done_[slot], consumer);
            }
            if (e != cudaSuccess) return e;
            used_[slot] = true;
        }
        ++chunk_blobs_;
        chunk_bytes_ += bytes;
        return cudaSuccess;
    }

    // Called by compute stream (single consumer) when waiting for entries <= entry_k to finish copying.
    // Because direct_stream_ is strictly FIFO, waiting on the latest direct mark <= entry_k covers all earlier ones.
    void wait_direct_up_to(cudaStream_t compute_stream, size_t entry_k) {
        if (direct_stream_ == nullptr) return;
        const size_t h = marks_head_.load(std::memory_order_acquire);
        size_t t = marks_tail_.load(std::memory_order_relaxed);
        cudaEvent_t last_ev = nullptr;
        while (t < h) {
            const size_t mslot = t & (kMaxDirectMarks - 1);
            if (direct_mark_entry_[mslot] > entry_k) break;
            last_ev = direct_done_[mslot];
            ++t;
        }
        if (last_ev != nullptr) {
            cudaStreamWaitEvent(compute_stream, last_ev, 0);
            marks_tail_.store(t, std::memory_order_release);
        }
    }

    void end_chunk() const {
        if (!active_ || chunk_tokens_ <= 0) return;
        std::fprintf(stderr, "strata: PREFILL_RELAY chunk receiver=CUDA%d pos=%lld tokens=%lld submitted_blobs=%zu submitted_bytes=%zu "
                             "direct_staged_bytes=%zu direct_stripe_blobs=%zu direct_stripe_bytes=%zu\n",
                     receiver_, (long long) chunk_pos_, (long long) chunk_tokens_,
                     chunk_blobs_, chunk_bytes_, chunk_direct_staged_bytes_,
                     chunk_direct_stripe_blobs_, chunk_direct_stripe_bytes_);
    }

    ~LocalPrefillRelay() {
        if (!before_ && !upload_ && !slots_[0] && !slots_[1] && !direct_stream_) return;
        {
            const OnDevice on(receiver_);
            for (int i = 0; i < n_slots_; ++i) if (used_[i] && done_[i]) (void) cudaEventSynchronize(done_[i]);
            if (direct_stream_) (void) cudaStreamSynchronize(direct_stream_);
        }
        {
            const OnDevice on(donor_);
            if (upload_) (void) cudaStreamSynchronize(upload_);
        }
        {
            const OnDevice on(receiver_);
            for (int i = 0; i < kMaxSlots; ++i) if (done_[i]) (void) cudaEventDestroy(done_[i]);
            for (int i = 0; i < kDirectBeforeEvs; ++i) if (direct_before_[i]) (void) cudaEventDestroy(direct_before_[i]);
            for (size_t i = 0; i < kMaxDirectMarks; ++i) if (direct_done_[i]) (void) cudaEventDestroy(direct_done_[i]);
            if (direct_stream_) (void) cudaStreamDestroy(direct_stream_);
            if (before_) (void) cudaEventDestroy(before_);
        }
        {
            const OnDevice on(donor_);
            for (int i = 0; i < kMaxSlots; ++i) {
                if (ready_[i]) (void) cudaEventDestroy(ready_[i]);
                if (slots_[i]) (void) cudaFree(slots_[i]);
            }
            if (upload_) (void) cudaStreamDestroy(upload_);
        }
    }
};

}  // namespace strata::core
#else
namespace strata::core {

struct LocalPrefillRelay {
    static bool requested() { return false; }
    bool active() const { return false; }
    int receiver() const { return -1; }
    bool direct_striping() const { return false; }
    size_t submitted_bytes() const { return 0; }
    cudaError_t open(int) { return cudaSuccess; }
    cudaError_t open(int, const char*, bool = false, int = 0) { return cudaSuccess; }
    cudaError_t begin_chunk(cudaStream_t, int64_t, int64_t) { return cudaSuccess; }
    cudaError_t copy(void* dst, const void* src, size_t bytes, cudaStream_t consumer, bool, size_t = SIZE_MAX) {
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, consumer);
    }
    void wait_direct_up_to(cudaStream_t, size_t) {}
    void end_chunk() const {}
};

}  // namespace strata::core
#endif
