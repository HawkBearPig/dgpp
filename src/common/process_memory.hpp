#pragma once

#include <cstddef>
#include <string>

namespace dgpp {

// Raise only the soft RLIMIT_MEMLOCK to the existing hard limit. Call before
// CUDA/RDMA setup: every MR charges pinned pages, even for a shared buffer.
// This does not lock memory and is independent of DGPP_MLOCK=off.
bool raise_memlock_soft_limit(std::string* error = nullptr);

// Limits and /proc/self/status VmPin, with unavailable fields named explicitly.
// Capture before registration: a failed ibv_reg_mr rolls back its page charge.
std::string memlock_status();

// Pins the pages of the process's current mappings into RAM as they are
// touched (mlockall MCL_CURRENT | MCL_ONFAULT) and reports what happened. A
// page nothing has touched stays on disk: the libraries' unused text is not
// read in to be locked.
//
// Why a serving process wants this: the decode loop's host side is a few
// hundred kilobytes of hot code and tables (tokenizer vocab, pick scratch,
// the bus engine's heap) sitting next to ~80 GB of resident model. When
// the box runs at its memory watermark the kernel swaps those cold-looking
// pages out, and the next step pays a 2-10 ms major fault for a vocab
// entry (2026-09-02: every ~10th token on the fabric, in lockstep across
// ranks because the token is shared). Serving locks before model construction
// so checkpoint mappings are excluded.
//
// MCL_CURRENT only — MCL_FUTURE would turn every later allocation into a
// hard failure when RLIMIT_MEMLOCK is finite, and the hot set exists by
// the time this is called. The soft RLIMIT_MEMLOCK is raised to the hard
// one first (unprivileged, and ssh-spawned ranks arrive with a finite soft
// limit). Best effort: a hard limit below the process's current footprint
// or a missing CAP_IPC_LOCK makes the kernel refuse; the caller logs
// `*error` and keeps serving — locking is a latency measure, not a
// correctness one. Returns true when the lock is in place; `locked_bytes`
// (optional) receives the kernel's VmLck figure for the log line.
bool lock_process_memory(std::string* error, size_t* locked_bytes = nullptr);

// What the driver keeps for the device memory it hands out, as a share of
// that memory: a page array, a descriptor and an IOMMU entry for every 4 KiB
// page. Measured on a GB10 node holding 114.59 GiB for Ergo at world 4: 1.55
// GiB (0.70 GiB of page arrays in vmalloc, 0.63 GiB of kernel slab and 0.22
// GiB of IOMMU page tables). The memory checks add it to what they are about
// to allocate, so they compare a node's free memory with what it will lose.
inline constexpr double kDevicePageRecordShare = 0.0135;

// /proc/meminfo's MemAvailable in bytes (0 when unreadable): what the kernel
// will hand out. It counts the page cache the kernel can drop, which
// cudaMemGetInfo's "free" on the GB10's unified pool does not (after one
// resident load the checkpoint's file pages sit in that cache), and it
// leaves out what the kernel never hands out and that figure counts: the
// low-memory zone's reserve (0.48 GiB on a GB10 node) and the watermarks
// (0.1 to 0.3 GiB).
size_t host_memory_available_bytes();

// The process's resident memory split the way the residual ledger needs
// (2026-09-13): anonymous (heap, the allocator), shared (/dev/zero mappings
// — pinned host memory the CUDA runtime, the bus and the engine allocate),
// file-backed (library images, reclaimable), and the locked total; plus the
// node's MemAvailable. Bytes; zeros when /proc is unreadable.
struct ProcessMemory {
  size_t rss = 0, anon = 0, shmem = 0, file = 0, locked = 0, node_available = 0;
};
ProcessMemory process_memory_snapshot();

}  // namespace dgpp
