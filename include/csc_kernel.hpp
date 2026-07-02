#ifndef CSC_KERNEL_HPP
#define CSC_KERNEL_HPP

#include "hip/hip_runtime.h"

void Nv12ToResizedRGB(uint8_t *y_plane, int y_pitch, uint8_t *uv_plane, int uv_pitch, float* rgb_plane, int src_width, int src_height, int dst_width, int dst_height, hipStream_t hip_stream);

#endif // CSC_KERNEL_HPP