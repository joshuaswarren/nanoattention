// Linux/Vulkan implementation of the fm_* bridge ABI (src/metal.m), on top of
// metal2vk's host API (m2v_*). Compile against host/m2v-host/include/metal2vk.h
// and link libm2v + libvulkan. Replaces metal.m + image.m's GPU half on
// non-Apple targets; see docs/PORT-LINUX-VULKAN.md for the audit.
//
// Payload change vs fm_open(source): `source` is the *path* of a translated
// .m2vlib (or fm_open_lib takes the embedded blob directly — the Zig side
// swaps @embedFile("*.metal") for @embedFile("*.m2vlib")). Kernel names are
// preserved, so all fm_dispatch call sites are unchanged.
//
// Known gaps by design (audit §Gap list):
//  - fm_wrap: zero-copy via m2v_buffer_import_dmabuf (memfd -> /dev/udmabuf)
//    when the driver can import dma-bufs; otherwise alloc+memcpy.
//  - fm_replay_*: Metal ICB has no Vulkan equivalent on this driver; returns
//    failure. Flint-only path — the mega engine never calls it.
//  - fm_profile_begin: no per-dispatch counter sampling on this driver.
//  - fm_replay_*/fm_profile_* above need a libm2v built with
//    m2v_event_signal (metal2vk 58484b4+) for fm_d2_signal to link.
#define _GNU_SOURCE
#include <metal2vk.h>

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/dma-buf.h>
#include <linux/memfd.h>
#include <linux/udmabuf.h>
#endif

static _Thread_local char fm_error_text[2048];
static void fail(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(fm_error_text, sizeof(fm_error_text), fmt, ap);
    va_end(ap);
}
const char *fm_error(void) {
    const char *m = m2v_last_error();
    return (m && *m) ? m : fm_error_text;
}
static int m2vf(m2v_status s, const char *what) {
    if (s == m2v_status_OK) return 1;
    const char *m = m2v_last_error();
    fail("%s: %s", what, (m && *m) ? m : "Vulkan backend error");
    return 0;
}

// ---- pending async submissions (fm_d2_*), mirroring metal.m ----
enum { FM_D2_BARRIER = 1, FM_D2_CONCURRENT = 2, FM_D2_PENDING = 64 };
typedef struct {
    m2v_cmdbuf *cmd;
    uint64_t seq;     // timeline value signaled when this submission retires
    double committed; // host seconds
    uint64_t gpu_begin, gpu_end;
    int finished;     // on_complete ran
} FMPending;

typedef struct FMContext {
    m2v_device *device;
    m2v_queue *queue;
    m2v_library *library;
    m2v_cmdbuf *command;
    m2v_encoder *encoder;
    m2v_pipeline *last_pipeline;
    uint64_t submissions, dispatches, barriers;
    double gpu_seconds;
    int has_dispatch;
    FMPending pending[FM_D2_PENDING];
    size_t pending_count;
    m2v_event *event;      // global retirement timeline
    uint64_t event_seq;
    m2v_event *gate_event; // fm_d2_gate/fm_d2_signal
    double gate_signaled;
} FMContext;

typedef struct { char *name; m2v_pipeline *pipeline; } FMCacheEntry;
enum { FM_CACHE_SIZE = 128 };
static FMCacheEntry *pipeline_cache; // process-global, mirrors metal.m's cache role
static FMContext *pipeline_owner;

static double host_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
static void submit_done(m2v_status st, uint64_t gpu_begin, uint64_t gpu_end, void *user) {
    FMPending *p = user;
    p->gpu_begin = gpu_begin;
    p->gpu_end = gpu_end;
    p->finished = (st == m2v_status_OK) ? 1 : -1;
}

static int ensure_encoder(FMContext *c) {
    if (c->encoder) return 1;
    if (!c->command && !m2vf(m2v_queue_new_command_buffer(c->queue, &c->command), "new command buffer"))
        return 0;
    if (!m2vf(m2v_cmdbuf_begin(c->command, &c->encoder), "begin compute encoder")) return 0;
    c->last_pipeline = NULL;
    c->has_dispatch = 0;
    return 1;
}
static int end_encoder(FMContext *c) {
    if (!c->encoder) return 1;
    int ok = m2vf(m2v_encoder_end(c->encoder), "end encoder");
    c->encoder = NULL;
    return ok && m2vf(m2v_cmdbuf_end(c->command), "end command buffer");
}

// Submit the open command buffer without waiting; records a pending slot and
// bumps the retirement timeline so waits/spins can observe completion.
static int commit_async(FMContext *c) {
    if (!c->command) return 1;
    if (!end_encoder(c)) return 0;
    if (c->pending_count == FM_D2_PENDING) { fail("too many pending command buffers"); return 0; }
    FMPending *p = &c->pending[c->pending_count];
    memset(p, 0, sizeof(*p));
    p->cmd = c->command;
    p->committed = host_seconds();
    if (m2v_queue_submit(c->queue, &c->command, 1, submit_done, p) != m2v_status_OK) {
        return m2vf(m2v_status_ERROR, "queue submit");
    }
    p->seq = ++c->event_seq;
    if (c->event && m2v_queue_signal_event(c->queue, c->event, p->seq) != m2v_status_OK)
        return m2vf(m2v_status_ERROR, "queue signal event");
    ++c->submissions;
    c->command = NULL;
    ++c->pending_count;
    return 1;
}
static int retire_pending(FMContext *c, FMPending *p) {
    double begin = (double)p->gpu_begin, end = (double)p->gpu_end;
    if (p->finished >= 0 && end >= begin) c->gpu_seconds += (end - begin) * 1e-9;
    int ok = 1;
    if (p->finished < 0) { fail("Vulkan submission failed"); ok = 0; }
    m2v_cmdbuf_release(p->cmd);
    p->cmd = NULL;
    return ok;
}

int fm_is_m3_ultra(void *context) {
    FMContext *c = context;
    const char *n = c ? m2v_device_name(c->device) : NULL;
    return n && strcmp(n, "Apple M3 Ultra") == 0;
}
const char *fm_device_name(void *context) {
    FMContext *c = context;
    const char *n = c ? m2v_device_name(c->device) : NULL;
    return n ? n : "unknown";
}

static void *open_common(const uint8_t *data, size_t len) {
    FMContext *c = calloc(1, sizeof(*c));
    if (!c) return NULL;
    if (!m2vf(m2v_device_new(&c->device), "device")) goto bad;
    {
        m2v_device_info info;
        if (m2v_device_get_info(c->device, &info) == m2v_status_OK && !info.subgroup_size) {
            fail("device reports no subgroup support; simdgroup kernels cannot run");
            goto bad;
        }
    }
    if (!m2vf(m2v_device_create_queue(c->device, &c->queue), "queue")) goto bad;
    if (!m2vf(m2v_library_from_bytes(c->device, data, len, &c->library), "library"))
        goto bad;
    if (m2v_device_create_event(c->device, &c->event) != m2v_status_OK) c->event = NULL;
    if (!pipeline_cache) {
        pipeline_cache = calloc(FM_CACHE_SIZE, sizeof(FMCacheEntry));
        pipeline_owner = c;
    }
    return c;
bad:
    if (c->queue) m2v_queue_release(c->queue);
    if (c->device) m2v_device_release(c->device);
    free(c);
    return NULL;
}
void *fm_open(const char *source) { // `source` names the .m2vlib on disk
    int fd = open(source, O_RDONLY);
    if (fd < 0) { fail("Cannot open kernel library %s", source); return NULL; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); fail("Cannot stat kernel library"); return NULL; }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) { fail("Cannot map kernel library"); return NULL; }
    void *c = open_common(p, (size_t)st.st_size);
    munmap(p, (size_t)st.st_size);
    return c;
}
void *fm_open_lib(const void *data, size_t len) { // embedded @embedFile blob
    return open_common(data, len);
}

int fm_finish(void *context) {
    FMContext *c = context;
    int ok = 1;
    if (c->command) {
        if (!end_encoder(c)) return 0;
        // Synchronous path: submit, wait on the retirement timeline.
        FMPending sync = { .cmd = c->command, .committed = host_seconds(), .seq = ++c->event_seq };
        if (m2v_queue_submit(c->queue, &c->command, 1, submit_done, &sync) != m2v_status_OK)
            return m2vf(m2v_status_ERROR, "queue submit");
        m2v_cmdbuf *held = c->command;
        if (c->event) m2v_queue_signal_event(c->queue, c->event, sync.seq);
        ++c->submissions;
        if (c->event) m2v_event_wait(c->event, sync.seq, UINT64_MAX);
        // The event can fire before the on_complete callback lands; spin on the
        // callback flag so callers never read a buffer the GPU still owns.
        while (!__atomic_load_n(&sync.finished, __ATOMIC_ACQUIRE)) {}
        if (sync.finished < 0) ok = m2vf(m2v_status_ERROR, "Vulkan submission failed");
        m2v_cmdbuf_release(held);
        c->command = NULL;
    }
    return ok;
}
void fm_close(void *context) {
    FMContext *c = context;
    if (!c) return;
    fm_finish(c);
    while (c->pending_count) {
        FMPending *p = &c->pending[c->pending_count - 1];
        if (c->event) m2v_event_wait(c->event, p->seq, UINT64_MAX);
        retire_pending(c, p);
        --c->pending_count;
    }
    if (c->event) m2v_event_release(c->event);
    if (c->gate_event) m2v_event_release(c->gate_event);
    if (pipeline_owner == c) {
        for (size_t i = 0; i < FM_CACHE_SIZE; ++i) {
            if (pipeline_cache[i].pipeline) m2v_pipeline_release(pipeline_cache[i].pipeline);
            free(pipeline_cache[i].name);
        }
        free(pipeline_cache);
        pipeline_cache = NULL;
        pipeline_owner = NULL;
    }
    if (c->library) m2v_library_release(c->library);
    m2v_queue_release(c->queue);
    m2v_device_release(c->device);
    free(c);
}

void *fm_alloc(void *context, size_t length) {
    FMContext *c = context;
    size_t alloc_len = ((length < 4 ? 4 : length) + 15u) & ~(size_t)15u;
    m2v_buffer *b = NULL;
    if (!m2vf(m2v_device_create_buffer(c->device, alloc_len + 16u, &b), "buffer alloc")) return NULL;
    return b;
}
void *fm_wrap(void *context, void *bytes, size_t length) {
    FMContext *c = context;
    m2v_buffer *b = NULL;
#if defined(__linux__)
    // Zero-copy when the driver imports dma-bufs: page-aligned memfd, seal
    // shrink (required before UDMABUF_CREATE_LIST), export via /dev/udmabuf,
    // import. contents() aliases the memfd pages, so the single load-time
    // copy lands straight in GPU-visible memory; both fds close after import.
    if (m2v_device_can_import_dmabuf(c->device)) {
        size_t page = (size_t)sysconf(_SC_PAGESIZE); // 16K on arm64 Asahi
        size_t alen = (length + page - 1) & ~(page - 1);
        int mfd = memfd_create("fm-wrap", MFD_CLOEXEC | MFD_ALLOW_SEALING);
        int dfd = -1;
        if (mfd >= 0 && ftruncate(mfd, (off_t)alen) == 0 &&
            fcntl(mfd, F_ADD_SEALS, F_SEAL_SHRINK) == 0) {
            int ufd = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
            if (ufd >= 0) {
                // Single-memfd create is what Mesa uses on this kernel;
                // CREATE_LIST (same layout, count 1) is the fallback.
                struct udmabuf_create one = {
                    .memfd = (uint32_t)mfd,
                    .flags = UDMABUF_FLAGS_CLOEXEC,
                    .size = alen,
                };
                dfd = ioctl(ufd, UDMABUF_CREATE, &one);
                if (dfd < 0) {
                    struct {
                        struct udmabuf_create_list h;
                        struct udmabuf_create_item item;
                    } req = {0};
                    req.h.flags = UDMABUF_FLAGS_CLOEXEC;
                    req.h.count = 1;
                    req.item.memfd = (uint32_t)mfd;
                    req.item.size = alen;
                    dfd = ioctl(ufd, UDMABUF_CREATE_LIST, &req);
                }
                close(ufd);
            }
        }
        if (dfd >= 0 &&
            m2v_buffer_import_dmabuf(c->device, dfd, alen, &b) == m2v_status_OK && b) {
            struct dma_buf_sync s = { .flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW };
            (void)ioctl(dfd, DMA_BUF_IOCTL_SYNC, &s);
            memcpy(m2v_buffer_contents(b), bytes, length);
            s.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW;
            (void)ioctl(dfd, DMA_BUF_IOCTL_SYNC, &s);
            close(dfd);
            close(mfd);
            return b;
        }
        if (dfd >= 0) close(dfd);
        if (mfd >= 0) close(mfd);
        b = NULL;
    }
#endif
    // Copy fallback: unified memory pays one load-time copy, then the caller
    // may unmap the checkpoint.
    if (!m2vf(m2v_device_create_buffer(c->device, (length + 15u) & ~(size_t)15u, &b),
              "buffer wrap (copy fallback)")) return NULL;
    memcpy(m2v_buffer_contents(b), bytes, length);
    return b;
}
void *fm_contents(void *buffer) { return m2v_buffer_contents(buffer); }
void fm_release(void *buffer) { m2v_buffer_release(buffer); }
uint64_t fm_address(void *buffer) { return m2v_buffer_gpu_address(buffer); }

int fm_resident(void *opaque, void *buffer) { (void)opaque; (void)buffer; return 1; }
int fm_resident_write(void *opaque, void *buffer) { (void)opaque; (void)buffer; return 1; }

typedef struct { uint64_t submissions, dispatches, barriers; double gpu_seconds; } FMStats;
void fm_stats(void *opaque, FMStats *out) {
    FMContext *c = opaque;
    *out = (FMStats){ c->submissions, c->dispatches, c->barriers, c->gpu_seconds };
}
uint64_t fm_recommended_working_set_size(void *opaque) {
    FMContext *c = opaque;
    m2v_device_info info;
    if (!c || m2v_device_get_info(c->device, &info) != m2v_status_OK) return 0;
    return info.total_memory;
}

static m2v_pipeline *pipeline_for(FMContext *c, const char *name) {
    // Linear scan first (m2v pipelines are interned per function name).
    for (size_t i = 0; i < FM_CACHE_SIZE; ++i)
        if (pipeline_cache[i].name && strcmp(pipeline_cache[i].name, name) == 0)
            return pipeline_cache[i].pipeline;
    m2v_pipeline *p = NULL;
    if (m2v_device_create_pipeline(c->device, c->library, name, NULL, 0, &p) != m2v_status_OK || !p) {
        const char *m = m2v_last_error();
        fail("Missing kernel %s: %s", name, (m && *m) ? m : "pipeline create failed");
        return NULL;
    }
    for (size_t i = 0; i < FM_CACHE_SIZE; ++i) {
        if (!pipeline_cache[i].name) {
            pipeline_cache[i].name = strdup(name);
            pipeline_cache[i].pipeline = p;
            break;
        }
    }
    return p;
}

static int dispatch_common(FMContext *c, const char *name, void *const *buffers, size_t count,
                           const void *params, size_t param_size, size_t threads, size_t group,
                           void *indirect_buf, size_t indirect_off, uint32_t pod_index) {
    if (!pipeline_cache) { fail("no open context"); return 0; }
    if (count > 8) { fail("Too many buffers"); return 0; }
    m2v_pipeline *pipeline = pipeline_for(c, name);
    if (!pipeline) return 0;
    if (group > m2v_pipeline_max_threads_per_threadgroup(pipeline)) { fail("Invalid threadgroup size"); return 0; }
    if (!ensure_encoder(c)) return 0;
    if (c->has_dispatch) {
        if (!m2vf(m2v_encoder_barrier(c->encoder), "buffer barrier")) return 0;
        ++c->barriers;
    }
    if (pipeline != c->last_pipeline) {
        if (!m2vf(m2v_encoder_set_pipeline(c->encoder, pipeline), "set pipeline")) return 0;
        c->last_pipeline = pipeline;
    }
    for (size_t i = 0; i < count; ++i) {
        if (!m2vf(m2v_encoder_set_address(c->encoder, (uint32_t)i,
                                          m2v_buffer_gpu_address(buffers[i])), "set buffer"))
            return 0;
    }
    // Nano kernels all take their POD block as [[buffer(8)]]; kernels with no
    // POD argument (param_size 0) need no push-constant write at all.
    if (param_size && !m2vf(m2v_encoder_set_bytes(c->encoder, pod_index, params, param_size), "set params"))
        return 0;
    m2v_status s = indirect_buf
        ? m2v_encoder_dispatch_indirect(c->encoder, m2v_buffer_gpu_address(indirect_buf) + indirect_off,
                                        (uint32_t)group, 1, 1)
        : m2v_encoder_dispatch_threads(c->encoder, (uint32_t)threads, 1, 1,
                                       (uint32_t)group, 1, 1);
    if (!m2vf(s, "dispatch")) return 0;
    c->has_dispatch = 1;
    ++c->dispatches;
    return 1;
}
int fm_dispatch(void *opaque, const char *name, void *const *buffers, size_t count,
                const void *params, size_t param_size, size_t threads, size_t group) {
    return dispatch_common(opaque, name, buffers, count, params, param_size, threads, group, NULL, 0, 8);
}
// Linux-only probe path: POD at a caller-chosen arg index, for m2v fixture
// kernels that do not follow the nano [[buffer(8)]] convention.
int fm_dispatch_pi(void *opaque, const char *name, void *const *buffers, size_t count,
                   uint32_t pod_index, const void *params, size_t param_size,
                   size_t threads, size_t group) {
    return dispatch_common(opaque, name, buffers, count, params, param_size, threads, group,
                           NULL, 0, pod_index);
}
int fm_dispatch_indirect(void *opaque, const char *name, void *const *buffers, size_t count,
                         const void *params, size_t param_size,
                         void *indirect_buf, size_t indirect_off, size_t group) {
    return dispatch_common(opaque, name, buffers, count, params, param_size, 0, group, indirect_buf, indirect_off, 8);
}
int fm_blit_copy(void *opaque, void *src, size_t src_off, void *dst, size_t dst_off, size_t size) {
    FMContext *c = opaque;
    if (!c || !src || !dst) return 0;
    if (size == 0) return 1;
    if (!ensure_encoder(c)) return 0;
    return m2vf(m2v_encoder_copy(c->encoder, src, src_off, dst, dst_off, size), "blit copy");
}

void *fm_map(const char *path, size_t *length, size_t *mapped_length) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { fail("Cannot open checkpoint file"); return NULL; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return NULL; }
    long page = sysconf(_SC_PAGESIZE);
    *length = (size_t)st.st_size;
    *mapped_length = (*length + (size_t)page - 1) / (size_t)page * (size_t)page;
    void *p = mmap(NULL, *mapped_length, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) { fail("Cannot map checkpoint file"); return NULL; }
    return p;
}
void fm_unmap(void *bytes, size_t length) { munmap(bytes, length); }

// ---- d2 asynchronous commits ----
int fm_d2_dispatch(void *opaque, const char *name, void *const *buffers, size_t count,
                   const void *params, size_t param_size, size_t threads, size_t group, int flags) {
    FMContext *c = opaque;
    if (!(flags & FM_D2_BARRIER)) c->has_dispatch = 0; // caller owns the hazard
    return dispatch_common(c, name, buffers, count, params, param_size, threads, group, NULL, 0, 8);
}
int fm_d2_dispatch_indirect(void *opaque, const char *name, void *const *buffers, size_t count,
                            const void *params, size_t param_size,
                            void *indirect_buf, size_t indirect_off, size_t group, int flags) {
    FMContext *c = opaque;
    if (!(flags & FM_D2_BARRIER)) c->has_dispatch = 0;
    return dispatch_common(c, name, buffers, count, params, param_size, 0, group, indirect_buf, indirect_off, 8);
}
int fm_d2_commit(void *opaque) { return commit_async(opaque); }
int fm_d2_flush_async(void *opaque) {
    FMContext *c = opaque;
    if (!c->command) return 1;
    return commit_async(c);
}
int fm_d2_drain(void *opaque, size_t keep) {
    FMContext *c = opaque;
    int ok = 1;
    size_t done = 0;
    while (c->pending_count - done > keep) {
        FMPending *p = &c->pending[done];
        if (c->event && !p->finished) m2v_event_wait(c->event, p->seq, UINT64_MAX);
        if (!retire_pending(c, p)) ok = 0;
        ++done;
    }
    if (done) {
        memmove(c->pending, c->pending + done, (c->pending_count - done) * sizeof(FMPending));
        c->pending_count -= done;
    }
    return ok;
}
size_t fm_d2_pending_count(void *opaque) { return ((FMContext *)opaque)->pending_count; }
int fm_d2_reap(void *opaque) {
    FMContext *c = opaque;
    int ok = 1;
    size_t done = 0;
    while (done < c->pending_count && c->pending[done].finished) {
        if (!retire_pending(c, &c->pending[done])) ok = 0;
        ++done;
    }
    if (done) {
        memmove(c->pending, c->pending + done, (c->pending_count - done) * sizeof(FMPending));
        c->pending_count -= done;
    }
    return ok;
}
int fm_d2_spin(void *opaque, size_t index, const volatile uint32_t *watch, uint32_t sentinel) {
    FMContext *c = opaque;
    if (index >= c->pending_count) { fail("no such pending buffer"); return 0; }
    FMPending *p = &c->pending[index];
    while (__atomic_load_n(watch, __ATOMIC_ACQUIRE) == sentinel && !p->finished) {}
    if (p->finished < 0) { fail("Vulkan submission failed"); return 0; }
    return 1;
}
int fm_d2_finish(void *opaque, int spin, double *times) {
    FMContext *c = opaque;
    if (!c->command) return fm_d2_drain(c, 0) ? (times ? 1 : 1) : 0;
    double t0;
    if (!end_encoder(c)) return 0;
    FMPending *p = &c->pending[c->pending_count];
    memset(p, 0, sizeof(*p));
    p->cmd = c->command;
    t0 = host_seconds();
    p->committed = t0;
    if (!m2vf(m2v_queue_submit(c->queue, &c->command, 1, submit_done, p), "queue submit")) return 0;
    p->seq = ++c->event_seq;
    if (c->event) m2v_queue_signal_event(c->queue, c->event, p->seq);
    ++c->submissions;
    c->command = NULL;
    ++c->pending_count;
    if (!spin && c->event) m2v_event_wait(c->event, p->seq, UINT64_MAX);
    else while (!p->finished) {}
    if (times) { times[0] = t0; times[1] = (double)p->gpu_begin * 1e-9; times[2] = (double)p->gpu_end * 1e-9; times[3] = host_seconds(); }
    int ok = retire_pending(c, p);
    memmove(p, p + 1, (--c->pending_count - (size_t)(p - c->pending)) * sizeof(FMPending));
    return ok;
}
int fm_d2_finish_split(void *opaque, int spin, size_t split_count, double *first_gpu_s, double *second_gpu_s) {
    FMContext *c = opaque;
    if (first_gpu_s) *first_gpu_s = 0.0;
    if (second_gpu_s) *second_gpu_s = 0.0;
    if (c->command && !commit_async(c)) return 0;
    if (!c->pending_count) return 1;
    FMPending *last = &c->pending[c->pending_count - 1];
    if (!spin && c->event) m2v_event_wait(c->event, last->seq, UINT64_MAX);
    else while (!last->finished) {}
    int ok = 1;
    for (size_t i = 0; i < c->pending_count; ++i) {
        FMPending *p = &c->pending[i];
        if (!p->finished && c->event) m2v_event_wait(c->event, p->seq, UINT64_MAX);
        double dur = (p->finished > 0 && p->gpu_end >= p->gpu_begin) ? (double)(p->gpu_end - p->gpu_begin) * 1e-9 : 0.0;
        if (i < split_count) { if (first_gpu_s) *first_gpu_s += dur; }
        else { if (second_gpu_s) *second_gpu_s += dur; }
        if (!retire_pending(c, p)) ok = 0;
    }
    c->pending_count = 0;
    return ok;
}
int fm_d2_wait_oldest(void *opaque, int spin, double *times) {
    FMContext *c = opaque;
    if (!c->pending_count) { fail("nothing pending"); return 0; }
    FMPending *p = &c->pending[0];
    if (!spin && c->event) m2v_event_wait(c->event, p->seq, UINT64_MAX);
    else while (!p->finished) {}
    if (times) {
        double t0 = p->committed;
        if (c->gate_event && c->gate_signaled > t0) t0 = c->gate_signaled;
        times[0] = t0; times[1] = (double)p->gpu_begin * 1e-9;
        times[2] = (double)p->gpu_end * 1e-9; times[3] = host_seconds();
    }
    int ok = retire_pending(c, p);
    memmove(c->pending, c->pending + 1, (--c->pending_count) * sizeof(FMPending));
    return ok;
}
int fm_d2_retire_prefix(void *opaque, size_t count, size_t split_count, double wake_s,
                        double *first_gpu_s, double *second_gpu_s) {
    (void)wake_s;
    FMContext *c = opaque;
    if (count == 0 || count > c->pending_count) return 1;
    if (first_gpu_s) *first_gpu_s = 0.0;
    if (second_gpu_s) *second_gpu_s = 0.0;
    int ok = 1;
    for (size_t i = 0; i < count; ++i) {
        FMPending *p = &c->pending[i];
        if (!p->finished && c->event) m2v_event_wait(c->event, p->seq, UINT64_MAX);
        double dur = (p->finished > 0 && p->gpu_end >= p->gpu_begin) ? (double)(p->gpu_end - p->gpu_begin) * 1e-9 : 0.0;
        if (i < split_count) { if (first_gpu_s) *first_gpu_s += dur; }
        else { if (second_gpu_s) *second_gpu_s += dur; }
        if (!retire_pending(c, p)) ok = 0;
    }
    memmove(c->pending, c->pending + count, (c->pending_count - count) * sizeof(FMPending));
    c->pending_count -= count;
    return ok;
}
int fm_d2_can_spin_async(void *opaque) { (void)opaque; return 1; }
int fm_d2_commit_and_spin(void *opaque, const volatile uint32_t *watch, uint32_t target_val,
                          size_t *out_count, double *out_wake_s) {
    FMContext *c = opaque;
    if (out_count) *out_count = 0;
    if (out_wake_s) *out_wake_s = 0.0;
    (void)watch; (void)target_val;
    if (c->command) {
        uint64_t sig = 0;
        if (c->event) sig = ++c->event_seq;
        if (!commit_async(c)) return 0;
        if (c->event) {
            // Wait on the retirement event of the just-committed buffer.
            m2v_event_wait(c->event, sig, UINT64_MAX);
        } else if (c->pending_count) {
            while (!c->pending[c->pending_count - 1].finished) {}
        }
        if (out_count) *out_count = c->pending_count;
    }
    if (out_wake_s) *out_wake_s = host_seconds();
    return 1;
}
int fm_d2_gate(void *opaque, uint64_t value) {
    FMContext *c = opaque;
    if (c->encoder) { fail("fm_d2_gate: needs a context with no open encoder"); return 0; }
    if (!c->gate_event && m2v_device_create_event(c->device, &c->gate_event) != m2v_status_OK) {
        fail("Cannot create gate event"); return 0;
    }
    if (!c->command && !m2vf(m2v_queue_new_command_buffer(c->queue, &c->command), "new command buffer"))
        return 0;
    return m2vf(m2v_queue_wait_event(c->queue, c->gate_event, value), "queue wait event");
}
int fm_d2_signal(void *opaque, uint64_t value) {
    FMContext *c = opaque;
    // MTLSharedEvent.signaledValue setter = host-side vkSignalSemaphore,
    // exposed as m2v_event_signal (metal2vk PR joshuaswarren/metal2vk#128;
    // needs a libm2v built with that change).
    if (!c->gate_event) { fail("fm_d2_signal: no event"); return 0; }
    c->gate_signaled = host_seconds();
    return m2vf(m2v_event_signal(c->gate_event, value), "host signal event");
}
int fm_d2_commit(void *opaque);

// ---- ICB replay: Metal-only, Flint-only (mega engine never calls these) ----
int fm_replay_prepare(void *opaque) { (void)opaque; fail("ICB replay unsupported on this backend"); return 0; }
int fm_replay_enable(void *opaque, int enabled) { (void)opaque; (void)enabled; fail("ICB replay unsupported on this backend"); return 0; }
int fm_replay_clear(void *opaque) { (void)opaque; fail("ICB replay unsupported on this backend"); return 0; }

// ---- per-dispatch counter profiling: no counter sets on this driver ----
int fm_profile_begin(void *opaque) { (void)opaque; fail("FLINT_PROFILE unsupported on this backend"); return 0; }
