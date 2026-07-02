#include "csc_kernel.hpp"

// Resize mode: define exactly one before including this file.
//   CSC_RESIZE_STRETCH      - stretch to fit destination (independent x/y scaling)
//   CSC_RESIZE_CROP         - center crop by shortest dimension
//   CSC_RESIZE_KEEP_ASPECT  - fit entire image preserving aspect ratio (letterbox)
#if !defined(CSC_RESIZE_STRETCH) && !defined(CSC_RESIZE_CROP) && !defined(CSC_RESIZE_KEEP_ASPECT)
#define CSC_RESIZE_CROP
#endif

template<class T>
__device__ static T Clamp(T x, T lower, T upper) {
    return x < lower ? lower : (x > upper ? upper : x);
}

__global__ static void Nv12ToResizedRgbKernel(uint8_t *y_plane, int y_pitch, uint8_t *uv_plane, int uv_pitch, float* rgb_plane, int src_width, int src_height, int dst_width, int dst_height) {
    int xc = threadIdx.x + blockIdx.x * blockDim.x;
    int yc = threadIdx.y + blockIdx.y * blockDim.y;
    if (xc + 1 >= dst_width || yc + 1 >= dst_height) {
        return;
    }

#if defined(CSC_RESIZE_STRETCH)
    const float x_scale = static_cast<float>(src_width) / dst_width;
    const float y_scale = static_cast<float>(src_height) / dst_height;
    const float xs_f = (xc + 0.5f) * x_scale - 0.5f;
    const float ys_f = (yc + 0.5f) * y_scale - 0.5f;
#elif defined(CSC_RESIZE_CROP)
    const float scale = fminf(static_cast<float>(src_width) / dst_width,
                              static_cast<float>(src_height) / dst_height);
    const float x_offset = (src_width  - dst_width  * scale) * 0.5f;
    const float y_offset = (src_height - dst_height * scale) * 0.5f;
    const float xs_f = (xc + 0.5f) * scale + x_offset - 0.5f;
    const float ys_f = (yc + 0.5f) * scale + y_offset - 0.5f;
#elif defined(CSC_RESIZE_KEEP_ASPECT)
    const float scale = fmaxf(static_cast<float>(src_width) / dst_width,
                              static_cast<float>(src_height) / dst_height);
    const float x_offset = (src_width  - dst_width  * scale) * 0.5f;
    const float y_offset = (src_height - dst_height * scale) * 0.5f;
    const float xs_f = (xc + 0.5f) * scale + x_offset - 0.5f;
    const float ys_f = (yc + 0.5f) * scale + y_offset - 0.5f;
    if (xs_f < 0 || xs_f >= src_width || ys_f < 0 || ys_f >= src_height) {
        int dst_idx = xc + yc * dst_width;
        *(rgb_plane + (dst_width * dst_height * 0) + dst_idx) = 0.0f;
        *(rgb_plane + (dst_width * dst_height * 1) + dst_idx) = 0.0f;
        *(rgb_plane + (dst_width * dst_height * 2) + dst_idx) = 0.0f;
        return;
    }
#endif

    int xs = max(0, min((int)floorf(xs_f), src_width - 1));
    int ys = max(0, min((int)floorf(ys_f), src_height - 1));

    const float maxf = (1 << 8) - 1.0f;

    uint8_t *y_pixel = y_plane + ys * y_pitch + xs;
    uint8_t *u_pixel = uv_plane + (ys / 2) * uv_pitch + (xs / 2) * 2;
    uint8_t *v_pixel = uv_plane + (ys / 2) * uv_pitch + (xs / 2) * 2 + 1;

    int16_t y = *y_pixel - 16, u = *u_pixel - 128, v = *v_pixel - 128;

    int dst_idx = xc + yc * dst_width;
    *(rgb_plane + (dst_width * dst_height * 0) + dst_idx) = (uint8_t)Clamp(1.164383f * y + 1.596027f * v, 0.0f, maxf) / 255.0f;
    *(rgb_plane + (dst_width * dst_height * 1) + dst_idx) = (uint8_t)Clamp(1.164383f * y - 0.391762f * u - 0.812968f * v, 0.0f, maxf) / 255.0f;
    *(rgb_plane + (dst_width * dst_height * 2) + dst_idx) = (uint8_t)Clamp(1.164383f * y + 2.017232f * u, 0.0f, maxf) / 255.0f;
}

void Nv12ToResizedRGB(uint8_t *y_plane, int y_pitch, uint8_t *uv_plane, int uv_pitch, float* rgb_plane, int src_width, int src_height, int dst_width, int dst_height, hipStream_t hip_stream) {
    Nv12ToResizedRgbKernel
        <<<dim3((dst_width + 16 + 1) / 16, (dst_height + 16 + 1) / 16), dim3(16, 16), 0, hip_stream>>>
        (y_plane, y_pitch, uv_plane, uv_pitch, rgb_plane, src_width, src_height, dst_width, dst_height);
}