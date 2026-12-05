// First nano Vulkan compute smoke: drive the real fm_* bridge
// (src/metal_linux.c on metal2vk) end-to-end on a Linux Vulkan device.
//
//   cc -O2 -o vulkan_smoke tools/vulkan_smoke.c src/metal_linux.c \
//      -I <metal2vk>/host/m2v-host/include -L <m2v>/host/target/release -lmetal2vk -lvulkan
//   M2V_DEVICE=<index> M2V_POLICY_FILE=<policy.json> ./vulkan_smoke <lib.m2vlib>
//
// The fixture descriptors.m2vlib from metal2vk's test suite works out of the
// box: kernel `add_scalar` computes b[i] = a[i] + k over two buffers with the
// float POD at arg 2. A translated nano mega .m2vlib works the same once
// tools/nano-m2v.sh produces one (nano POD sits at [[buffer(8)]]: use
// fm_dispatch then, not fm_dispatch_pi).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// fm_* ABI (implemented by src/metal_linux.c / src/metal.m)
extern void *fm_open(const char *source);
extern void *fm_open_lib(const void *data, size_t len);
extern void fm_close(void *ctx);
extern const char *fm_error(void);
extern const char *fm_device_name(void *ctx);
extern void *fm_alloc(void *ctx, size_t len);
extern void *fm_wrap(void *ctx, void *bytes, size_t len);
extern void *fm_contents(void *buf);
extern void fm_release(void *buf);
extern int fm_dispatch(void *ctx, const char *name, void *const *buffers, size_t count,
                       const void *params, size_t param_size, size_t threads, size_t group);
// Linux-only: POD at an explicit arg index (fixture kernels don't use [[buffer(8)]]).
extern int fm_dispatch_pi(void *ctx, const char *name, void *const *buffers, size_t count,
                          unsigned pod_index, const void *params, size_t param_size,
                          size_t threads, size_t group);
extern int fm_finish(void *ctx);

#define N 256
#define K 2.5f

static unsigned char *read_all(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    *len = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*len);
    if (!b || fread(b, 1, *len, f) != *len) { fclose(f); free(b); return NULL; }
    fclose(f);
    return b;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <lib.m2vlib>\n", argv[0]);
        return 2;
    }
    size_t lib_len = 0;
    unsigned char *lib = read_all(argv[1], &lib_len);
    if (!lib) { fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }

    void *ctx = fm_open_lib(lib, lib_len);
    if (!ctx) { fprintf(stderr, "fm_open_lib: %s\n", fm_error()); return 1; }
    printf("device: %s\n", fm_device_name(ctx));

    static float input[N];
    for (int i = 0; i < N; ++i) input[i] = (float)(i + 1);
    void *a = fm_wrap(ctx, input, N * sizeof(float));
    void *b = fm_alloc(ctx, N * sizeof(float));
    if (!a || !b) { fprintf(stderr, "fm_wrap/fm_alloc: %s\n", fm_error()); return 1; }
    float *pb = fm_contents(b);
    for (int i = 0; i < N; ++i) pb[i] = -1.0f;

    float k = K;
    void *bufs[] = { a, b };
    if (!fm_dispatch_pi(ctx, "add_scalar", bufs, 2, 2, &k, sizeof(k), N, 64)) {
        fprintf(stderr, "fm_dispatch_pi: %s\n", fm_error());
        return 1;
    }
    if (!fm_finish(ctx)) { fprintf(stderr, "fm_finish: %s\n", fm_error()); return 1; }

    int mismatches = 0;
    for (int i = 0; i < N; ++i) {
        float want = (float)(i + 1) + K;
        if (fabsf(pb[i] - want) > 1e-3f) {
            if (mismatches++ < 5) printf("  b[%d] = %.3f, want %.3f\n", i, pb[i], want);
        }
    }
    if (mismatches) {
        fprintf(stderr, "FAIL: %d mismatches\n", mismatches);
        return 1;
    }
    printf("PASS: add_scalar b[i] = a[i] + %.3f over %d lanes (device %s)\n",
           K, N, fm_device_name(ctx));
    fm_release(a);
    fm_release(b);
    fm_close(ctx);
    free(lib);
    return 0;
}
