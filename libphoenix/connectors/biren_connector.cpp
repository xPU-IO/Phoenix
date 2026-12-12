// SPDX-License-Identifier: Apache-2.0
/*
 * Biren DevConnector (BR200, via SUPA runtime)
 *
 * All Biren-specific code in the user library lives here. Core libphoenix
 * never includes SUPA headers or calls SUPA APIs directly.
 *
 * SUPA is Biren's CUDA-compatible runtime (supaMalloc/supaMemcpyAsync/
 * supaLaunchHostFunc/supaDeviceGetPCIBusId mirror their cuda equivalents),
 * so this connector is a port of nvidia_connector.cpp with the prefix
 * swapped.
 *
 * Build: cmake -DPHXFS_VENDOR=BIREN; links against libsupart.
 */

#include <supa_runtime.h>

#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <pthread.h>
#include <unistd.h>

#include "devconnector.h"

#define BR_MAX_GPUS 64        /* SUPA-GPU cache size */
/* sysfs scan bound: must match PHXFS_MAX_DEVICES and the kernel's 16-device
 * table, so find_device() can resolve GPU indices 0..15. */
#define PHXFS_DEV_SCAN_MAX 16

/* ------------------------------------------------------------------ */
/* Device discovery: SUPA device ID -> phxfs index via PCI BDF match  */
/* ------------------------------------------------------------------ */

/* Cache SUPA-GPU -> phxfs-index. -2 = unresolved; only success is cached, so
 * a device that appears later can still be found. */
static int             g_dev_cache[BR_MAX_GPUS];
static bool            g_dev_cache_init = false;
static pthread_mutex_t g_dev_cache_lock = PTHREAD_MUTEX_INITIALIZER;

/* Case-insensitive compare: SUPA and sysfs BDFs differ only in hex case. */
static bool bdf_equal(const char *a, const std::string &b)
{
    size_t i = 0;
    for (; a[i] && i < b.size(); i++)
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i]))
            return false;
    return a[i] == '\0' && i == b.size();
}

static int biren_find_device_uncached(int supa_gpu_id)
{
    /* Full PCI bus id "domain:bus:device.function" straight from SUPA — no
     * assumption that the function is 0, and no fragile separator parsing. */
    char supa_bdf[32];
    if (supaDeviceGetPCIBusId(supa_bdf, sizeof(supa_bdf), supa_gpu_id) != supaSuccess) {
        fprintf(stderr, "biren_find_device: supaDeviceGetPCIBusId failed for GPU %d\n",
                supa_gpu_id);
        return -1;
    }

    /* Match against sysfs pci_bdf entries. A missing phxfs_devN does not stop
     * the scan (indices need not be contiguous). */
    for (int i = 0; i < PHXFS_DEV_SCAN_MAX; i++) {
        std::string sysfs_path = "/sys/class/phxfs-generic/phxfs_dev"
                                 + std::to_string(i) + "/pci_bdf";
        std::ifstream ifs(sysfs_path);
        if (!ifs.is_open())
            continue;
        std::string sysfs_bdf;
        if (!std::getline(ifs, sysfs_bdf))
            continue;
        while (!sysfs_bdf.empty() &&
               (sysfs_bdf.back() == '\n' || sysfs_bdf.back() == '\r' ||
                sysfs_bdf.back() == ' '  || sysfs_bdf.back() == '\t'))
            sysfs_bdf.pop_back();
        if (bdf_equal(supa_bdf, sysfs_bdf))
            return i;
    }
    return -1;
}

static int biren_find_device(int supa_gpu_id)
{
    if (supa_gpu_id < 0 || supa_gpu_id >= BR_MAX_GPUS)
        return biren_find_device_uncached(supa_gpu_id);

    pthread_mutex_lock(&g_dev_cache_lock);
    if (!g_dev_cache_init) {
        for (int i = 0; i < BR_MAX_GPUS; i++)
            g_dev_cache[i] = -2;   /* unresolved */
        g_dev_cache_init = true;
    }
    int cached = g_dev_cache[supa_gpu_id];
    pthread_mutex_unlock(&g_dev_cache_lock);
    if (cached >= 0)
        return cached;             /* only successful lookups are cached */

    int idx = biren_find_device_uncached(supa_gpu_id);
    if (idx >= 0) {
        /* Cache success only. A negative result is deliberately NOT cached, so
         * a device that appears after the first query (module inserted / sysfs
         * node created later) is found on a later call without restarting the
         * process. */
        pthread_mutex_lock(&g_dev_cache_lock);
        g_dev_cache[supa_gpu_id] = idx;
        pthread_mutex_unlock(&g_dev_cache_lock);
    }
    return idx;
}

/* ------------------------------------------------------------------ */
/* Staging-mode device memory operations                              */
/* ------------------------------------------------------------------ */

/* Device-memory operations take the public SUPA ordinal, never a sysfs index.
 * find_device() performs the separate ordinal-to-kernel-index lookup. */
static int biren_mem_alloc(int device_id, size_t size, void **dptr)
{
    if (!dptr)
        return -EINVAL;
    int n_gpus = 0;
    if (supaGetDeviceCount(&n_gpus) != supaSuccess ||
        device_id < 0 || device_id >= n_gpus) {
        return -ENODEV;
    }
    int supa_id = device_id;
    /* Allocate on the phxfs device's accelerator, but restore the caller's
     * current device afterwards so we don't disturb the application's SUPA
     * context state. */
    int prev = -1;
    supaGetDevice(&prev);
    if (supaSetDevice(supa_id) != supaSuccess)
        return -EIO;
    void *p = nullptr;
    supaError_t rc = supaMalloc(&p, size);
    if (prev >= 0)
        supaSetDevice(prev);
    if (rc != supaSuccess) {
        fprintf(stderr, "biren_mem_alloc: supaMalloc(%zu) failed: %s\n",
                size, supaGetErrorString(rc));
        return -ENOMEM;
    }
    *dptr = p;
    return 0;
}

static void biren_mem_free(void *dptr)
{
    if (dptr)
        supaFree(dptr);
}

/* Synchronous device-to-device copy. supaMemcpy(...DeviceToDevice) does not
 * return to the host until the copy has completed, which is the completion
 * contract the staging path relies on. */
static int biren_memcpy_dtod(void *dst, const void *src, size_t n)
{
    supaError_t rc = supaMemcpy(dst, src, n, supaMemcpyDeviceToDevice);
    if (rc != supaSuccess) {
        fprintf(stderr, "biren_memcpy_dtod: %s\n", supaGetErrorString(rc));
        return -EIO;
    }
    return 0;
}

static int biren_host_alloc(size_t size, void **ptr)
{
    if (!ptr || size == 0)
        return -EINVAL;
    supaError_t rc = supaMallocHost(ptr, size);
    if (rc != supaSuccess) {
        fprintf(stderr, "biren_host_alloc: %s\n", supaGetErrorString(rc));
        *ptr = nullptr;
        return -ENOMEM;
    }
    return 0;
}

static void biren_host_free(void *ptr)
{
    if (ptr)
        supaFreeHost(ptr);
}

static int biren_set_device(int device_id)
{
    int n_gpus = 0;
    if (supaGetDeviceCount(&n_gpus) != supaSuccess ||
        device_id < 0 || device_id >= n_gpus ||
        supaSetDevice(device_id) != supaSuccess)
        return -ENODEV;
    return 0;
}

static int biren_memcpy_h2d(void *dst, const void *src, size_t n)
{
    supaError_t rc = supaMemcpy(dst, src, n, supaMemcpyHostToDevice);
    return rc == supaSuccess ? 0 : -EIO;
}

static int biren_memcpy_d2h(void *dst, const void *src, size_t n)
{
    supaError_t rc = supaMemcpy(dst, src, n, supaMemcpyDeviceToHost);
    return rc == supaSuccess ? 0 : -EIO;
}

/* ------------------------------------------------------------------ */
/* Asynchronous D2D: one stream per (SUPA device, staging slot)       */
/* ------------------------------------------------------------------ */

/*
 * Non-blocking streams so the staging path's copies never serialise against
 * the application's work on the legacy default stream. Created lazily on first
 * use and kept for the process lifetime (a handful of streams per device).
 */
#define BR_MAX_QUEUES 4   /* per device; >= PHX_STAGING_SLOTS */

static supaStream_t    g_streams[PHXFS_DEV_SCAN_MAX][BR_MAX_QUEUES];
static pthread_mutex_t g_stream_lock = PTHREAD_MUTEX_INITIALIZER;

/* Fetch (creating on first use) the stream for (device_id, slot). */
static int biren_stream_get(int device_id, int slot, supaStream_t *out)
{
    if (device_id < 0 || device_id >= PHXFS_DEV_SCAN_MAX ||
        slot < 0 || slot >= BR_MAX_QUEUES)
        return -EINVAL;

    pthread_mutex_lock(&g_stream_lock);
    if (g_streams[device_id][slot] == nullptr) {
        int supa_id = device_id;
        int n_gpus = 0;
        if (supaGetDeviceCount(&n_gpus) != supaSuccess ||
            supa_id < 0 || supa_id >= n_gpus) {
            pthread_mutex_unlock(&g_stream_lock);
            return -ENODEV;
        }
        /* A stream belongs to a device, so create it with that device current,
         * then restore the caller's. */
        int prev = -1;
        supaGetDevice(&prev);
        if (supaSetDevice(supa_id) != supaSuccess) {
            pthread_mutex_unlock(&g_stream_lock);
            return -EIO;
        }
        supaStream_t s = nullptr;
        supaError_t rc = supaStreamCreateWithFlags(&s, supaStreamNonBlocking);
        if (prev >= 0)
            supaSetDevice(prev);
        if (rc != supaSuccess) {
            fprintf(stderr, "biren_stream_get: supaStreamCreateWithFlags: %s\n",
                    supaGetErrorString(rc));
            pthread_mutex_unlock(&g_stream_lock);
            return -EIO;
        }
        g_streams[device_id][slot] = s;
    }
    *out = g_streams[device_id][slot];
    pthread_mutex_unlock(&g_stream_lock);
    return 0;
}

static int biren_memcpy_dtod_async(int device_id, int slot, void *dst,
                                   const void *src, size_t n)
{
    supaStream_t s = nullptr;
    int rc = biren_stream_get(device_id, slot, &s);
    if (rc != 0)
        return rc;

    supaError_t err = supaMemcpyAsync(dst, src, n, supaMemcpyDeviceToDevice, s);
    if (err != supaSuccess) {
        fprintf(stderr, "biren_memcpy_dtod_async: %s\n",
                supaGetErrorString(err));
        return -EIO;
    }
    return 0;
}

static int biren_queue_sync(int device_id, int slot)
{
    if (device_id < 0 || device_id >= PHXFS_DEV_SCAN_MAX ||
        slot < 0 || slot >= BR_MAX_QUEUES)
        return -EINVAL;

    /* No stream created => nothing was ever enqueued on it. */
    pthread_mutex_lock(&g_stream_lock);
    supaStream_t s = g_streams[device_id][slot];
    pthread_mutex_unlock(&g_stream_lock);
    if (!s)
        return 0;

    supaError_t err = supaStreamSynchronize(s);
    if (err != supaSuccess) {
        fprintf(stderr, "biren_queue_sync: %s\n", supaGetErrorString(err));
        return -EIO;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Stream-ordered I/O primitive (host-function model)                 */
/* ------------------------------------------------------------------ */

/*
 * Enqueue a host callback on the user stream. SUPA guarantees the callback
 * runs after all previously enqueued work on the stream and blocks all work
 * enqueued after it — the entire ordering contract of phx_stream.cpp rests
 * on this. Consecutive host functions on one stream are officially
 * supported ("the stream will remain idle across consecutive host
 * functions"). The callback itself must not make SUPA API calls; the core
 * only runs pure-host I/O inside it.
 */
static int biren_launch_host_func(void *stream,
                                  void (*fn)(void *), void *arg)
{
    if (!stream || !fn)
        return -EINVAL;
    supaError_t rc = supaLaunchHostFunc((supaStream_t)stream,
                                        (supaHostFn_t)fn, arg);
    if (rc != supaSuccess) {
        fprintf(stderr, "biren_launch_host_func: %s\n",
                supaGetErrorString(rc));
        return -EIO;
    }
    return 0;
}

/* Owning ordinal of device/managed memory; -ENOENT for host memory. */
static int biren_pointer_device(const void *ptr)
{
    struct supaPointerAttributes attrs;
    if (supaPointerGetAttributes(&attrs, ptr) != supaSuccess) {
        (void)supaGetLastError();   /* older runtimes report host ptrs as errors */
        return -ENOENT;
    }
    if (attrs.type == supaMemoryTypeDevice ||
        attrs.type == supaMemoryTypeManaged)
        return attrs.device;
    return -ENOENT;
}

static int biren_memcpy_dtod_on_stream(int device_id, void *dst,
                                       const void *src, size_t n, void *stream)
{
    int prev = -1;
    if (supaGetDevice(&prev) != supaSuccess)
        return -EIO;
    if (prev != device_id && supaSetDevice(device_id) != supaSuccess)
        return -EIO;
    supaError_t rc = supaMemcpyAsync(dst, src, n, supaMemcpyDeviceToDevice,
                                     (supaStream_t)stream);
    if (prev != device_id)
        (void)supaSetDevice(prev);
    if (rc != supaSuccess) {
        fprintf(stderr, "biren_memcpy_dtod_on_stream: %s\n",
                supaGetErrorString(rc));
        return -EIO;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Profiler ranges                                                    */
/* ------------------------------------------------------------------ */

/* No SUPA NVTX equivalent; range_push/range_pop stay NULL and the core
 * skips them. */

/* ------------------------------------------------------------------ */
/* Connector registration                                             */
/* ------------------------------------------------------------------ */

static int biren_init(void)
{
    /* SUPA auto-initializes on first API call */
    return 0;
}

static struct devconn_ops biren_devconn = {
    .name         = "biren",
    .page_size    = 4096,
    .init         = biren_init,
    .find_device  = biren_find_device,
    .mem_alloc    = biren_mem_alloc,
    .mem_free     = biren_mem_free,
    .memcpy_dtod  = biren_memcpy_dtod,
    .host_alloc   = biren_host_alloc,
    .host_free    = biren_host_free,
    .set_device   = biren_set_device,
    .memcpy_h2d   = biren_memcpy_h2d,
    .memcpy_d2h   = biren_memcpy_d2h,
    .memcpy_dtod_async = biren_memcpy_dtod_async,
    .queue_sync   = biren_queue_sync,
    .launch_host_func = biren_launch_host_func,
    .pointer_device = biren_pointer_device,
    .memcpy_dtod_on_stream = biren_memcpy_dtod_on_stream,
    .range_push   = NULL,
    .range_pop    = NULL,
};

/* The global connector — referenced by core code via extern */
struct devconn_ops *devconn = &biren_devconn;

int devconn_init(void)
{
    if (devconn && devconn->init)
        return devconn->init();
    return 0;
}
