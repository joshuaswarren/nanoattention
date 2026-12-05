// First nano Vulkan compute smoke: drive the real fm_* bridge
// (src/metal_linux.c on metal2vk) end-to-end on a Linux Vulkan device.
//
//   cc -O2 -o vulkan_smoke tools/vulkan_smoke.c src/metal_linux.c \
//      -I <metal2vk>/host/m2v-host/include -L <m2v-host>/target/release -lmetal2vk -lvulkan
//   M2V_DEVICE=<index> ./vulkan_smoke <lib.m2vlib>
//
// The fixture vary_add.m2vlib from metal2vk's test suite works out of the
// box: kernel `vary` computes out[i] = in[i] + k + len_bytes over one buffer.
// A translated nano mega .m2vlib works the same once tools/nano-m2v.sh
// produces one (then dispatch a nano kernel name instead of "vary").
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
extern void *fm_contents(void *buf);
extern void fm_release(void *buf);
extern int fm_dispatch(void *ctx, const char *name, void *const *buffers, size_t count,
                       const void *params, size_t param_size, size_t threads, size_t group);
extern int fm_finish(void *ctx);

#define N 256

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

    void *buf = fm_alloc(ctx, N * sizeof(float));
    if (!buf) { fprintf(stderr, "fm_alloc: %s\n", fm_error()); return 1; }
    float *px = fm_contents(buf);
    for (int i = 0; i < N; ++i) px[i] = (float)(i + 1);

    // `vary` takes one buffer and no POD params (param_size 0 skips set_bytes).
    void *bufs[] = { buf };
    if (!fm_dispatch(ctx, "vary", bufs, 1, NULL, 0, N, 64)) {
        fprintf(stderr, "fm_dispatch: %s\n", fm_error());
        return 1;
    }
    if (!fm_finish(ctx)) { fprintf(stderr, "fm_finish: %s\n", fm_error()); return 1; }

    // vary adds one constant offset everywhere: out[i] - in[i] is uniform and
    // nonzero (len_bytes + the function constant, 1024 + k for a 1 KiB buffer).
    int mismatches = 0;
    float delta = px[0] - 1.0f;
    for (int i = 0; i < N; ++i) {
        float d = px[i] - (float)(i + 1);
        if (fabsf(d - delta) > 1e-3f) {
            if (mismatches++ < 5) printf("  mismatch at %d: delta %.3f (want %.3f)\n", i, d, delta);
        }
    }
    if (delta == 0.0f) {
        fprintf(stderr, "FAIL: buffer unchanged — kernel did not run\n");
        return 1;
    }
    if (mismatches) {
        fprintf(stderr, "FAIL: %d non-uniform deltas\n", mismatches);
        return 1;
    }
    printf("PASS: vary out[i] = in[i] + %.3f uniformly over %d lanes (device %s)\n",
           delta, N, fm_device_name(ctx));
    fm_release(buf);
    fm_close(ctx);
    free(lib);
    return 0;
}
