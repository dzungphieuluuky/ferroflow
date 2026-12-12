// Input-major weights give adjacent lanes contiguous reads.
struct Layer {
    inputs: u32,
    outputs: u32,
    hidden: u32,
    pad: u32,
}
@group(0) @binding(0) var<uniform> layer: Layer;
@group(0) @binding(1) var<storage,read> x: array<f32>;
@group(0) @binding(2) var<storage,read> weights: array<f32>;
@group(0) @binding(3) var<storage,read> bias: array<f32>;
@group(0) @binding(4) var<storage,read_write> y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let o = id.x;
    if o >= layer.outputs { return; }
    let start = id.y * layer.inputs;
    var sum = 0.0;
    for(var i = 0u; i < layer.inputs; i++) {
        sum += weights[i * layer.outputs + o] * x[start + i];
    }
    let z = sum + bias[o];
    var value = z;
    if layer.hidden != 0u { value = z / (1.0 + exp(-z)); }
    y[id.y * layer.outputs + o] = value;
}
