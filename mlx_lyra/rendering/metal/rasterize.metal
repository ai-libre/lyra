// rasterize.metal — Tile-based Gaussian rasterization for Apple Silicon
//
// Core algorithm: project 3D Gaussians to 2D, sort by depth per tile,
// alpha-composite front-to-back. Same math as gsplat CUDA, Metal backend.
//
// This is the shader stub. Full implementation requires:
// 1. Tile binning pass (assign Gaussians to screen tiles)
// 2. Per-tile sort by depth
// 3. Per-pixel alpha compositing within each tile
//
// Invoked via mx.fast.metal_kernel() from Python.

#include <metal_stdlib>
using namespace metal;

// ── Constants ──────────────────────────────────────────────────────────────

constant uint TILE_SIZE = 16;
constant float ALPHA_THRESHOLD = 1.0f / 255.0f;
constant float TRANSMITTANCE_THRESHOLD = 0.001f;

// ── Structures ─────────────────────────────────────────────────────────────

struct Gaussian3D {
    float3 mean;        // World-space position
    float  opacity;     // [0, 1]
    float3 scale;       // Positive scale factors
    float4 rotation;    // Unit quaternion (w, x, y, z)
    float3 color;       // RGB [0, 1]
};

struct Gaussian2D {
    float2 mean;        // Pixel-space center
    float2x2 cov;       // 2D covariance matrix
    float  opacity;     // [0, 1]
    float3 color;       // RGB [0, 1]
    float  depth;       // Z-depth for sorting
};

struct CameraParams {
    float4x4 viewmat;   // World-to-camera transform
    float3x3 K;         // Intrinsic matrix
    uint2 image_size;   // (width, height)
};

// ── Helper: quaternion to rotation matrix ──────────────────────────────────

float3x3 quat_to_rot(float4 q) {
    float w = q.x, x = q.y, y = q.z, z = q.w;
    float xx = x*x, yy = y*y, zz = z*z;
    float xy = x*y, xz = x*z, yz = y*z;
    float wx = w*x, wy = w*y, wz = w*z;
    return float3x3(
        float3(1-2*(yy+zz), 2*(xy+wz),   2*(xz-wy)),
        float3(2*(xy-wz),   1-2*(xx+zz),  2*(yz+wx)),
        float3(2*(xz+wy),   2*(yz-wx),    1-2*(xx+yy))
    );
}

// ── Helper: evaluate 2D Gaussian ───────────────────────────────────────────

float eval_gaussian_2d(float2 pixel, float2 mean, float2x2 cov_inv, float det) {
    float2 d = pixel - mean;
    float mahal = dot(d, cov_inv * d);
    return exp(-0.5f * mahal);
}

// ── Main rasterization kernel ──────────────────────────────────────────────
//
// Phase 1: Project + bin (one thread per Gaussian)
// Phase 2: Sort + composite (one threadgroup per tile)
//
// This stub shows the per-pixel compositing phase.

kernel void rasterize_gaussians(
    device const float3 *means       [[buffer(0)]],
    device const float  *opacities   [[buffer(1)]],
    device const float3 *scales      [[buffer(2)]],
    device const float4 *rotations   [[buffer(3)]],
    device const float3 *colors      [[buffer(4)]],
    device const float4x4 &viewmat   [[buffer(5)]],
    device const float3x3 &K         [[buffer(6)]],
    device float4 *output            [[buffer(7)]],
    device float  *depth_out         [[buffer(8)]],
    constant uint &num_gaussians     [[buffer(9)]],
    constant uint2 &image_size       [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    uint W = image_size.x;
    uint H = image_size.y;

    if (gid.x >= W || gid.y >= H) return;

    float2 pixel = float2(gid) + 0.5f;

    // Accumulate color via front-to-back alpha compositing
    float3 accumulated_color = float3(0.0f);
    float accumulated_alpha = 0.0f;
    float accumulated_depth = 0.0f;
    float T = 1.0f;  // Running transmittance

    // TODO: Replace with tile-binned sorted list for production
    // For now, iterate all Gaussians (correct but O(N) per pixel)
    for (uint i = 0; i < num_gaussians; i++) {
        float3 mean_world = means[i];

        // Transform to camera space
        float4 mean_cam4 = viewmat * float4(mean_world, 1.0f);
        float3 mean_cam = mean_cam4.xyz;

        // Skip if behind camera
        if (mean_cam.z <= 0.01f) continue;

        // Project to pixel space
        float2 mean_px;
        mean_px.x = K[0][0] * mean_cam.x / mean_cam.z + K[0][2];
        mean_px.y = K[1][1] * mean_cam.y / mean_cam.z + K[1][2];

        // Quick distance check
        float2 diff = pixel - mean_px;
        if (length(diff) > 64.0f) continue;

        // Build 3D covariance, project to 2D (simplified)
        float3x3 R = quat_to_rot(rotations[i]);
        float3 s = scales[i];
        float3x3 S = float3x3(
            float3(s.x, 0, 0),
            float3(0, s.y, 0),
            float3(0, 0, s.z)
        );
        float3x3 RS = R * S;
        float3x3 cov3d = RS * transpose(RS);

        // Jacobian of projection
        float z = mean_cam.z;
        float fx = K[0][0], fy = K[1][1];
        // J = [[fx/z, 0, -fx*x/z^2], [0, fy/z, -fy*y/z^2]]
        // Simplified 2D covariance
        float2x2 cov2d;
        float3x3 R_w2c = float3x3(viewmat[0].xyz, viewmat[1].xyz, viewmat[2].xyz);
        float3x3 cov_cam = R_w2c * cov3d * transpose(R_w2c);

        cov2d[0][0] = (fx*fx/(z*z)) * cov_cam[0][0] + 0.3f;
        cov2d[0][1] = (fx*fy/(z*z)) * cov_cam[0][1];
        cov2d[1][0] = cov2d[0][1];
        cov2d[1][1] = (fy*fy/(z*z)) * cov_cam[1][1] + 0.3f;

        // Invert 2D covariance
        float det = cov2d[0][0] * cov2d[1][1] - cov2d[0][1] * cov2d[1][0];
        if (det < 1e-10f) continue;
        float2x2 cov_inv;
        cov_inv[0][0] = cov2d[1][1] / det;
        cov_inv[0][1] = -cov2d[0][1] / det;
        cov_inv[1][0] = -cov2d[1][0] / det;
        cov_inv[1][1] = cov2d[0][0] / det;

        // Evaluate Gaussian
        float gauss_weight = eval_gaussian_2d(pixel, mean_px, cov_inv, det);
        float alpha = min(opacities[i] * gauss_weight, 0.999f);

        if (alpha < ALPHA_THRESHOLD) continue;
        if (T < TRANSMITTANCE_THRESHOLD) break;

        // Accumulate
        float weight = alpha * T;
        accumulated_color += weight * colors[i];
        accumulated_depth += weight * mean_cam.z;
        accumulated_alpha += weight;
        T *= (1.0f - alpha);
    }

    // Write output
    uint pixel_idx = gid.y * W + gid.x;
    output[pixel_idx] = float4(accumulated_color, accumulated_alpha);
    depth_out[pixel_idx] = (accumulated_alpha > 1e-6f)
        ? accumulated_depth / accumulated_alpha
        : 0.0f;
}
