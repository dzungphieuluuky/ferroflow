//! Hardware-agnostic GPU `PolicyBackend` powered by `wgpu` (WGSL compute shaders).
//! Runs natively on AMD (Vulkan, e.g. Radeon 780M), NVIDIA (Vulkan, e.g. RTX PRO 6000 / T4),
//! Apple Silicon (Metal), and Windows (DX12) from one Cargo feature (`--features gpu`).

use crate::backend::{PolicyBackend, PpoBatch, PpoUpdateParams, StdBackend, UpdateStats};
use crate::env::Rng;
use crate::mlp::Net;
use std::io;
use std::path::Path;
use std::time::Instant;
use wgpu::util::DeviceExt;

const LINEAR_WGSL: &str = r#"
struct Params {
    batch: u32,
    in_dim: u32,
    out_dim: u32,
    apply_tanh: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let o = gid.x;
    let row = gid.y;
    if (o >= params.out_dim || row >= params.batch) {
        return;
    }
    var sum: f32 = b[o];
    let x_base = row * params.in_dim;
    let w_base = o * params.in_dim;
    for (var i: u32 = 0u; i < params.in_dim; i = i + 1u) {
        sum = sum + x[x_base + i] * w[w_base + i];
    }
    if (params.apply_tanh != 0u) {
        sum = tanh(sum);
    }
    y[row * params.out_dim + o] = sum;
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct ShaderParams {
    batch: u32,
    in_dim: u32,
    out_dim: u32,
    apply_tanh: u32,
}

unsafe impl bytemuck::Pod for ShaderParams {}
unsafe impl bytemuck::Zeroable for ShaderParams {}

struct GpuLayer {
    in_dim: usize,
    out_dim: usize,
    w_buf: wgpu::Buffer,
    b_buf: wgpu::Buffer,
}

struct GpuNet {
    layers: Vec<GpuLayer>,
}

impl GpuNet {
    fn from_net(device: &wgpu::Device, net: &Net) -> Self {
        let layers = net
            .layers
            .iter()
            .map(|l| GpuLayer {
                in_dim: l.in_dim,
                out_dim: l.out_dim,
                w_buf: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("layer_w"),
                    contents: bytemuck::cast_slice(&l.w),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                }),
                b_buf: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("layer_b"),
                    contents: bytemuck::cast_slice(&l.b),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                }),
            })
            .collect();
        GpuNet { layers }
    }

    fn sync_from(&self, queue: &wgpu::Queue, net: &Net) {
        for (gl, cl) in self.layers.iter().zip(net.layers.iter()) {
            queue.write_buffer(&gl.w_buf, 0, bytemuck::cast_slice(&cl.w));
            queue.write_buffer(&gl.b_buf, 0, bytemuck::cast_slice(&cl.b));
        }
    }
}

pub struct WgpuContext {
    pub adapter_name: String,
    pub backend_name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
}

impl WgpuContext {
    pub fn new() -> Result<Self, String> {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| "no compatible wgpu GPU adapter found".to_string())?;
        let info = adapter.get_info();
        let adapter_name = info.name.clone();
        let backend_name = format!("{:?}", info.backend);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default(), None)
            .await
            .map_err(|e| format!("request_device failed: {}", e))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("linear_wgsl"),
            source: wgpu::ShaderSource::Wgsl(LINEAR_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("linear_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("linear_pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("linear_pipeline"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(WgpuContext {
            adapter_name,
            backend_name,
            device,
            queue,
            pipeline,
            bgl,
        })
    }

    fn forward_gpu(&self, gnet: &GpuNet, x: &[f32], batch: usize) -> Vec<f32> {
        let max_dim = gnet
            .layers
            .iter()
            .map(|l| l.in_dim.max(l.out_dim))
            .max()
            .unwrap_or(1);
        let buf_bytes = (batch * max_dim * 4) as u64;
        let buf_a = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ping"),
            size: buf_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let buf_b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pong"),
            size: buf_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buf_a, 0, bytemuck::cast_slice(x));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mlp_fwd"),
            });
        let last = gnet.layers.len() - 1;
        let mut src_is_a = true;
        for (li, layer) in gnet.layers.iter().enumerate() {
            let p = ShaderParams {
                batch: batch as u32,
                in_dim: layer.in_dim as u32,
                out_dim: layer.out_dim as u32,
                apply_tanh: if li != last { 1 } else { 0 },
            };
            let p_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("params"),
                    contents: bytemuck::bytes_of(&p),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let (in_buf, out_buf) = if src_is_a {
                (&buf_a, &buf_b)
            } else {
                (&buf_b, &buf_a)
            };
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("linear_bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: p_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: in_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: layer.w_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: layer.b_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                cpass.set_pipeline(&self.pipeline);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(
                    (layer.out_dim as u32).div_ceil(16),
                    (batch as u32).div_ceil(16),
                    1,
                );
            }
            src_is_a = !src_is_a;
        }

        let final_len = batch * gnet.layers[last].out_dim;
        let final_bytes = (final_len * 4) as u64;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: final_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let final_buf = if src_is_a { &buf_a } else { &buf_b };
        encoder.copy_buffer_to_buffer(final_buf, 0, &readback, 0, final_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        readback.unmap();
        out
    }

    /// Steady-state GPU forward benchmark (reuses persistent GPU buffers, no per-step readback).
    pub fn bench_forward(&self, net: &Net, batch: usize, reps: usize) -> (f64, f64) {
        let gnet = GpuNet::from_net(&self.device, net);
        let in_dim = net.layers[0].in_dim;
        let max_dim = net
            .layers
            .iter()
            .map(|l| l.in_dim.max(l.out_dim))
            .max()
            .unwrap_or(1);
        let x: Vec<f32> = (0..batch * in_dim)
            .map(|i| ((i % 89) as f32) * 0.01 - 0.4)
            .collect();
        let buf_bytes = (batch * max_dim * 4) as u64;
        let buf_a = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench_a"),
            size: buf_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let buf_b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench_b"),
            size: buf_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buf_a, 0, bytemuck::cast_slice(&x));

        let last = gnet.layers.len() - 1;
        let mut bgs = Vec::new();
        let mut src_is_a = true;
        for (li, layer) in gnet.layers.iter().enumerate() {
            let p = ShaderParams {
                batch: batch as u32,
                in_dim: layer.in_dim as u32,
                out_dim: layer.out_dim as u32,
                apply_tanh: if li != last { 1 } else { 0 },
            };
            let p_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("p"),
                    contents: bytemuck::bytes_of(&p),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let (in_buf, out_buf) = if src_is_a {
                (&buf_a, &buf_b)
            } else {
                (&buf_b, &buf_a)
            };
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: p_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: in_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: layer.w_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: layer.b_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });
            bgs.push((bg, layer.out_dim as u32));
            src_is_a = !src_is_a;
        }

        let dispatch_once = || {
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            for (bg, out_dim) in bgs.iter() {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                cpass.set_pipeline(&self.pipeline);
                cpass.set_bind_group(0, bg, &[]);
                cpass.dispatch_workgroups(out_dim.div_ceil(16), (batch as u32).div_ceil(16), 1);
            }
            self.queue.submit(Some(enc.finish()));
        };

        // Warmup
        for _ in 0..10 {
            dispatch_once();
        }
        self.device.poll(wgpu::Maintain::Wait);

        let t0 = Instant::now();
        for _ in 0..reps {
            dispatch_once();
        }
        self.device.poll(wgpu::Maintain::Wait);
        let secs = t0.elapsed().as_secs_f64();
        let rows_s = (batch * reps) as f64 / secs;
        let ms_call = secs / reps as f64 * 1000.0;
        (rows_s, ms_call)
    }
}

pub struct WgpuBackend {
    ctx: WgpuContext,
    cpu: StdBackend,
    gpu_actor: GpuNet,
    gpu_critic: GpuNet,
    gpu_batch_threshold: usize,
}

impl WgpuBackend {
    pub fn new(
        rng: &mut Rng,
        obs_dim: usize,
        act_dim: usize,
        act_bound: Vec<f32>,
    ) -> Result<Self, String> {
        let ctx = WgpuContext::new()?;
        let cpu = StdBackend::new(rng, obs_dim, act_dim, act_bound);
        let gpu_actor = GpuNet::from_net(&ctx.device, &cpu.net.actor);
        let gpu_critic = GpuNet::from_net(&ctx.device, &cpu.net.critic);
        Ok(WgpuBackend {
            ctx,
            cpu,
            gpu_actor,
            gpu_critic,
            gpu_batch_threshold: 64,
        })
    }

    pub fn device_summary(&self) -> String {
        format!("{} ({})", self.ctx.adapter_name, self.ctx.backend_name)
    }
}

impl PolicyBackend for WgpuBackend {
    fn obs_dim(&self) -> usize {
        self.cpu.obs_dim()
    }
    fn act_dim(&self) -> usize {
        self.cpu.act_dim()
    }
    fn act_bound(&self) -> &[f32] {
        self.cpu.act_bound()
    }

    fn act(&self, rng: &mut Rng, obs: &[f32]) -> (Vec<f32>, f32, Vec<f32>, f32) {
        self.cpu.act(rng, obs)
    }

    fn act_batch(
        &self,
        rng: &mut Rng,
        obs: &[f32],
        batch: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        if batch < self.gpu_batch_threshold {
            return self.cpu.act_batch(rng, obs, batch);
        }
        let ad = self.act_dim();
        let raw = self.ctx.forward_gpu(&self.gpu_actor, obs, batch);
        let vals = self.ctx.forward_gpu(&self.gpu_critic, obs, batch);
        let std = self.cpu.net.std_dev();
        let log_std = self.cpu.net.log_std;
        let mut actions = Vec::with_capacity(batch * ad);
        let mut logps = Vec::with_capacity(batch);
        for k in 0..batch {
            let mut logp = 0.0f32;
            for d in 0..ad {
                let mean = raw[k * ad + d];
                let a = mean + std * rng.normal();
                let z = (a - mean) / std;
                logp += -0.5 * z * z - log_std - 0.9189385332046727;
                actions.push(a);
            }
            logps.push(logp);
        }
        (actions, logps, vals)
    }

    fn value(&self, obs: &[f32]) -> f32 {
        self.cpu.value(obs)
    }

    fn value_batch(&self, obs: &[f32], batch: usize) -> Vec<f32> {
        if batch < self.gpu_batch_threshold {
            return self.cpu.value_batch(obs, batch);
        }
        self.ctx.forward_gpu(&self.gpu_critic, obs, batch)
    }

    fn ppo_update(&mut self, batch: &PpoBatch<'_>, params: &PpoUpdateParams) -> UpdateStats {
        let st = self.cpu.ppo_update(batch, params);
        self.gpu_actor
            .sync_from(&self.ctx.queue, &self.cpu.net.actor);
        self.gpu_critic
            .sync_from(&self.ctx.queue, &self.cpu.net.critic);
        st
    }

    fn log_std_mean(&self) -> f32 {
        self.cpu.log_std_mean()
    }

    fn save_checkpoint(&self, path: &Path) -> io::Result<()> {
        self.cpu.save_checkpoint(path)
    }

    fn load_checkpoint(&mut self, path: &Path) -> io::Result<()> {
        self.cpu.load_checkpoint(path)?;
        self.gpu_actor
            .sync_from(&self.ctx.queue, &self.cpu.net.actor);
        self.gpu_critic
            .sync_from(&self.ctx.queue, &self.cpu.net.critic);
        Ok(())
    }
}

pub fn run_gpu_bench() {
    let ctx = WgpuContext::new().expect("init wgpu GPU");
    println!("wgpu adapter: {} ({})", ctx.adapter_name, ctx.backend_name);
    let mut rng = Rng::new(1);
    let net = Net::new(&mut rng, &[11, 64, 64, 3]);
    println!("batch,gpu_fwd_rows_s,gpu_fwd_ms,cpu_fwd_rows_s,cpu_fwd_ms,gpu_over_cpu");
    for bs in [64usize, 512, 2048, 8192] {
        let reps = (100_000 / bs).clamp(50, 1000);
        let (g_rows, g_ms) = ctx.bench_forward(&net, bs, reps);
        let x: Vec<f32> = (0..bs * 11)
            .map(|i| ((i % 89) as f32) * 0.01 - 0.4)
            .collect();
        let t0 = Instant::now();
        let mut sink = 0.0f32;
        for _ in 0..reps {
            let y = net.forward_eval(&x, bs);
            sink += y[0];
        }
        let _ = std::hint::black_box(sink);
        let c_s = t0.elapsed().as_secs_f64();
        let c_rows = (bs * reps) as f64 / c_s;
        let c_ms = c_s / reps as f64 * 1000.0;
        println!(
            "{},{:.0},{:.4},{:.0},{:.4},{:.2}x",
            bs,
            g_rows,
            g_ms,
            c_rows,
            c_ms,
            g_rows / c_rows
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_forward_matches_cpu() {
        let ctx = match WgpuContext::new() {
            Ok(c) => c,
            Err(_) => return, // Skip gracefully on headless hosts without GPU
        };
        let mut rng = Rng::new(7);
        let net = Net::new(&mut rng, &[11, 64, 64, 3]);
        let gnet = GpuNet::from_net(&ctx.device, &net);
        let x: Vec<f32> = (0..64 * 11)
            .map(|i| ((i % 37) as f32) * 0.05 - 0.9)
            .collect();
        let y_cpu = net.forward_eval(&x, 64);
        let y_gpu = ctx.forward_gpu(&gnet, &x, 64);
        assert_eq!(y_cpu.len(), y_gpu.len());
        for (a, b) in y_cpu.iter().zip(y_gpu.iter()) {
            assert!((a - b).abs() < 1e-4, "cpu {} vs gpu {}", a, b);
        }
    }
}
