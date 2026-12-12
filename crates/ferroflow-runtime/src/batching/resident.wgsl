// One workgroup owns one slot. Layer parameters are input-major followed by bias.
@group(0) @binding(0) var<storage,read> weights: array<f32>;
@group(0) @binding(1) var<storage,read_write> state: array<f32>;
@group(0) @binding(2) var<storage,read> jobs: array<vec4<u32>>;
const STRIDE = D + OBS;
const N = STRIDE + 8u;
const SECOND = (N + 1u) * A;
const LAST = SECOND + (A + 1u) * B;
var<workgroup> x: array<f32,N>;
var<workgroup> h: array<f32,A>;
var<workgroup> g: array<f32,B>;
var<workgroup> iterations: u32;

fn silu(z:f32) -> f32 { return z / (1.0 + exp(-z)); }

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let job = jobs[group.x];
    let base = job.x * STRIDE;
    let dt = 1.0 / f32(job.z);
    if lane == 0u { iterations = job.w; }
    for (var j=lane; j<D; j+=64u) { x[j] = state[base+j]; }
    for (var j=lane; j<OBS; j+=64u) { x[D+8u+j] = state[base+D+j]; }
    let count = workgroupUniformLoad(&iterations);
    for (var k=0u; k<count; k++) {
        if lane < 4u {
            let freq = vec4<f32>(1.0,0.1,0.01,0.001);
            let angle = f32(job.y+k) * dt * freq[lane] * 6.28318530718;
            x[D+lane] = sin(angle);
            x[D+4u+lane] = cos(angle);
        }
        workgroupBarrier();
        for (var j=lane; j<A; j+=64u) {
            var z = 0.0;
            for (var i=0u; i<N; i++) { z += weights[i*A+j] * x[i]; }
            h[j] = silu(z + weights[N*A+j]);
        }
        workgroupBarrier();
        for (var j=lane; j<B; j+=64u) {
            var z = 0.0;
            for (var i=0u; i<A; i++) { z += weights[SECOND+i*B+j] * h[i]; }
            g[j] = silu(z + weights[SECOND+A*B+j]);
        }
        workgroupBarrier();
        for (var j=lane; j<D; j+=64u) {
            var z = 0.0;
            for (var i=0u; i<B; i++) { z += weights[LAST+i*D+j] * g[i]; }
            x[j] += dt * (z + weights[LAST+B*D+j]);
        }
        workgroupBarrier();
    }
    for (var j=lane; j<D; j+=64u) { state[base+j] = x[j]; }
}
