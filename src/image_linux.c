// Linux implementation of the fm_load_image_* ABI (src/image.m), on stb_image
// + libcurl. The ImageIO decoder is replaced by stb_image (PNG/JPEG/GIF/BMP;
// HEIC/WebP need optional stb forks — see docs/PORT-LINUX-VULKAN.md). EXIF
// orientation is applied by a direct pixel remap (same 8 cases image.m
// expresses as CGAffineTransforms). stb is vendored as src/stb_image.h.
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_GIF
#define STBI_ONLY_BMP
#define STBI_ONLY_PNM
#define STBI_ONLY_TGA
#include "stb_image.h"

// ---- EXIF orientation (JPEG APP1), minimal reader: TIFF header -> IFD0 -> tag 0x0112 ----
static uint16_t exif_u16(const uint8_t *p, int le) {
    return le ? (uint16_t)(p[0] | (p[1] << 8)) : (uint16_t)((p[0] << 8) | p[1]);
}
static uint32_t exif_u32(const uint8_t *p, int le) {
    return le ? (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24)
              : ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}
static int jpeg_exif_orientation(const uint8_t *data, size_t len) {
    if (len < 4 || data[0] != 0xFF || data[1] != 0xD8) return 1;
    size_t off = 2;
    while (off + 4 <= len) {
        if (data[off] != 0xFF) return 1;
        uint8_t marker = data[off + 1];
        uint32_t seg = ((uint32_t)data[off + 2] << 8) | data[off + 3];
        if (marker == 0xE1 && seg >= 8 && off + 4 + seg <= len &&
            memcmp(data + off + 4, "Exif\0\0", 6) == 0) {
            const uint8_t *t = data + off + 10;
            size_t tn = (size_t)seg - 6;
            if (tn < 8) return 1;
            int le = t[0] == 'I' && t[1] == 'I';
            if (!le && !(t[0] == 'M' && t[1] == 'M')) return 1;
            if (exif_u16(t + 2, le) != 42) return 1;
            uint32_t ifd = exif_u32(t + 4, le);
            if (ifd + 2 > tn) return 1;
            uint16_t n = exif_u16(t + ifd, le);
            for (uint16_t i = 0; i < n; ++i) {
                const uint8_t *e = t + ifd + 2 + (size_t)i * 12;
                if (e + 12 > t + tn) break;
                if (exif_u16(e, le) == 0x0112 && exif_u16(e + 2, le) == 3 && exif_u32(e + 4, le) == 1) {
                    int v = exif_u16(e + 8, le);
                    return (v >= 1 && v <= 8) ? v : 1;
                }
            }
            return 1;
        }
        if (marker == 0xDA || marker == 0xD9) break; // SOS/EOI: metadata is behind us
        if (seg < 2 || off + 2 + seg > len) return 1;
        off += 2 + seg;
    }
    return 1;
}

// Orientation remap (orientations 2-8; 1 is identity), same cases image.m
// expresses as CGAffineTransforms. Returns a new buffer (caller frees the old)
// and updates *w/*h (swapped for 5-8). NULL on alloc failure (callers keep the
// unrotated image rather than fail the load).
static uint8_t *rotate_rgba(const uint8_t *px, int *w, int *h, int orient) {
    int sw = *w, sh = *h;
    int dw = (orient >= 5) ? sh : sw;
    int dh = (orient >= 5) ? sw : sh;
    uint8_t *out = malloc((size_t)dw * dh * 4);
    if (!out) return NULL;
    for (int y = 0; y < sh; ++y) {
        for (int x = 0; x < sw; ++x) {
            int dx, dy;
            switch (orient) {
                case 2: dx = sw - 1 - x; dy = y; break;             // flip horizontal
                case 3: dx = sw - 1 - x; dy = sh - 1 - y; break;    // rotate 180
                case 4: dx = x; dy = sh - 1 - y; break;             // flip vertical
                case 5: dx = y; dy = x; break;                      // transpose
                case 6: dx = sh - 1 - y; dy = x; break;             // rotate 90 CW
                case 7: dx = sh - 1 - y; dy = sw - 1 - x; break;    // transverse
                default: dx = y; dy = sw - 1 - x; break;            // 8: rotate 270 CW
            }
            memcpy(out + ((size_t)dy * dw + dx) * 4, px + ((size_t)y * sw + x) * 4, 4);
        }
    }
    *w = dw;
    *h = dh;
    return out;
}

// image.m composites images with alpha over an 8px checkerboard
// (#CCCCCC/#999999), so the model sees the same pixels a user would.
static void composite_checkerboard(uint8_t *px, int w, int h) {
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            uint8_t *p = px + ((size_t)y * w + x) * 4;
            uint8_t a = p[3];
            if (a == 255) continue;
            uint8_t bg = (((x >> 3) & 1) == ((y >> 3) & 1)) ? 0xCC : 0x99;
            p[0] = (uint8_t)((p[0] * a + bg * (255 - a) + 127) / 255);
            p[1] = (uint8_t)((p[1] * a + bg * (255 - a) + 127) / 255);
            p[2] = (uint8_t)((p[2] * a + bg * (255 - a) + 127) / 255);
            p[3] = 255;
        }
    }
}

static int decode_rgba(const uint8_t *data, size_t len,
                       uint8_t **out_rgba, uint32_t *out_w, uint32_t *out_h) {
    int orient = jpeg_exif_orientation(data, len); // 1 for non-JPEG
    int w = 0, h = 0, channels = 0;
    if (!stbi_info_from_memory(data, (int)len, &w, &h, &channels)) return 0;
    if (w <= 0 || h <= 0 || w > 32768 || h > 32768) return 0;
    uint8_t *px = stbi_load_from_memory(data, (int)len, &w, &h, NULL, 4);
    if (!px) return 0;
    if (channels == 2 || channels == 4) composite_checkerboard(px, w, h);
    if (orient != 1) {
        uint8_t *rot = rotate_rgba(px, &w, &h, orient);
        if (rot) {
            free(px);
            px = rot;
        }
    }
    *out_rgba = px;
    *out_w = (uint32_t)w;
    *out_h = (uint32_t)h;
    return 1;
}

int fm_load_image_rgba(const char *path, uint8_t **out_rgba, uint32_t *out_w, uint32_t *out_h) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return 0; }
    long n = ftell(f);
    if (n <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return 0; }
    uint8_t *buf = malloc((size_t)n);
    int ok = 0;
    if (buf && fread(buf, 1, (size_t)n, f) == (size_t)n)
        ok = decode_rgba(buf, (size_t)n, out_rgba, out_w, out_h);
    free(buf);
    fclose(f);
    return ok;
}

int fm_load_image_rgba_bytes(const uint8_t *data, size_t len, uint8_t **out_rgba,
                             uint32_t *out_w, uint32_t *out_h) {
    return decode_rgba(data, len, out_rgba, out_w, out_h);
}

// URL fetch through libcurl; link with -lcurl. http/https only.
#ifdef NANO_IMAGE_URL
#include <curl/curl.h>
struct curl_sink { uint8_t *p; size_t n, cap; };
static size_t curl_write(void *ptr, size_t sz, size_t nm, void *user) {
    struct curl_sink *s = user;
    size_t add = sz * nm;
    if (s->n + add > s->cap) {
        size_t cap = (s->n + add) * 2;
        uint8_t *p = realloc(s->p, cap);
        if (!p) return 0;
        s->p = p;
        s->cap = cap;
    }
    memcpy(s->p + s->n, ptr, add);
    s->n += add;
    return add;
}
int fm_load_image_rgba_url(const char *url, uint8_t **out_rgba, uint32_t *out_w, uint32_t *out_h) {
    if (strncmp(url, "http://", 7) != 0 && strncmp(url, "https://", 8) != 0) return 0;
    CURL *c = curl_easy_init();
    if (!c) return 0;
    struct curl_sink s = {0};
    curl_easy_setopt(c, CURLOPT_URL, url);
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, curl_write);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, &s);
    curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(c, CURLOPT_TIMEOUT, 30L);
    int ok = curl_easy_perform(c) == CURLE_OK && s.n &&
             decode_rgba(s.p, s.n, out_rgba, out_w, out_h);
    curl_easy_cleanup(c);
    free(s.p);
    return ok;
}
#else
int fm_load_image_rgba_url(const char *url, uint8_t **out_rgba, uint32_t *out_w, uint32_t *out_h) {
    (void)url; (void)out_rgba; (void)out_w; (void)out_h;
    return 0;
}
#endif

void fm_free_image(uint8_t *pixels) { free(pixels); }
