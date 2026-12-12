//! Persistent Vulkan FFIF model and staging buffers. One submission per tick.
use super::{
    batching::{check_buffers, validate_model},
    EngineError, FlowInferencePolicy, Layout, ModelRunner,
};
use std::sync::{
    atomic::{AtomicU8, Ordering},
    Arc,
};
use wgpu::{util::DeviceExt, BufferUsages as Usage};

pub struct VulkanRunner {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    groups: Vec<(wgpu::BindGroup, u32)>,
    ping: [wgpu::Buffer; 2],
    readback: wgpu::Buffer,
    status: Arc<AtomicU8>,
    layout: Layout,
    adapter: String,
}
impl VulkanRunner {
    pub fn adapter(&self) -> &str {
        &self.adapter
    }
    pub fn new(policy: &FlowInferencePolicy, batch: usize) -> Result<Self, EngineError> {
        let layout = validate_model(policy, batch)?;
        let (device, queue, adapter) = vulkan_device()?;
        let limit = device.limits();
        let max = policy
            .layers
            .iter()
            .map(|l| l.out_dim)
            .max()
            .unwrap()
            .max(layout.width());
        let elements = limit.max_storage_buffer_binding_size as usize / 4;
        let groups_limit = limit.max_compute_workgroups_per_dimension as usize;
        if batch > groups_limit
            || max * batch > elements
            || policy
                .layers
                .iter()
                .any(|l| l.w.len() > elements || l.out_dim.div_ceil(64) > groups_limit)
        {
            return Err(EngineError::Layout);
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("FFIF velocity"),
            source: wgpu::ShaderSource::Wgsl(include_str!("velocity.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("FFIF linear + SiLU"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bind_layout = pipeline.get_bind_group_layout(0);
        let buffer = |n: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (4 * n) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let ping = std::array::from_fn(|_| {
            buffer(
                batch * max,
                Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
            )
        });
        let readback = buffer(batch * layout.latent, Usage::MAP_READ | Usage::COPY_DST);
        let upload = |contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage,
            })
        };
        let mut groups = Vec::with_capacity(policy.layers.len());
        for (i, l) in policy.layers.iter().enumerate() {
            let mut transposed = vec![0.; l.w.len()];
            for (j, row) in l.w.chunks_exact(l.in_dim).enumerate() {
                for (k, &v) in row.iter().enumerate() {
                    transposed[k * l.out_dim + j] = v
                }
            }
            let params = [
                l.in_dim as u32,
                l.out_dim as u32,
                u32::from(i + 1 < policy.layers.len()),
                0,
            ];
            let config = upload(bytemuck::cast_slice(&params), Usage::UNIFORM);
            let weights = upload(bytemuck::cast_slice(&transposed), Usage::STORAGE);
            let bias = upload(bytemuck::cast_slice(&l.b), Usage::STORAGE);
            let buffers = [&config, &ping[i % 2], &weights, &bias, &ping[(i + 1) % 2]];
            let entries: [_; 5] = std::array::from_fn(|j| wgpu::BindGroupEntry {
                binding: j as u32,
                resource: buffers[j].as_entire_binding(),
            });
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &bind_layout,
                entries: &entries,
            });
            groups.push((group, l.out_dim.div_ceil(64) as u32));
        }
        Ok(Self {
            device,
            queue,
            pipeline,
            groups,
            ping,
            readback,
            status: Arc::new(AtomicU8::new(0)),
            layout,
            adapter,
        })
    }
}
impl ModelRunner for VulkanRunner {
    fn layout(&self) -> Layout {
        self.layout
    }
    fn evaluate(&mut self, rows: usize, input: &[f32], out: &mut [f32]) -> Result<(), EngineError> {
        check_buffers(self.layout, rows, input, out)?;
        self.queue
            .write_buffer(&self.ping[0], 0, bytemuck::cast_slice(input));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            for (group, tiles) in &self.groups {
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(*tiles, rows as u32, 1);
            }
        }
        let bytes = std::mem::size_of_val(out) as u64;
        encoder.copy_buffer_to_buffer(
            &self.ping[self.groups.len() % 2],
            0,
            &self.readback,
            0,
            bytes,
        );
        self.queue.submit(Some(encoder.finish()));
        read(&self.device, &self.readback, &self.status, out)
    }
}
pub(crate) fn read(
    device: &wgpu::Device,
    readback: &wgpu::Buffer,
    flag: &Arc<AtomicU8>,
    out: &mut [f32],
) -> Result<(), EngineError> {
    let bytes = std::mem::size_of_val(out) as u64;
    let slice = readback.slice(..bytes);
    let status = flag.clone();
    status.store(0, Ordering::Relaxed);
    slice.map_async(wgpu::MapMode::Read, move |result| {
        status.store(if result.is_ok() { 1 } else { 2 }, Ordering::Release)
    });
    device.poll(wgpu::Maintain::Wait);
    if flag.load(Ordering::Acquire) != 1 {
        return Err(EngineError::Runner("Vulkan readback failed".into()));
    }
    out.copy_from_slice(bytemuck::cast_slice(&slice.get_mapped_range()));
    readback.unmap();
    Ok(())
}
pub(crate) fn vulkan_device() -> Result<(wgpu::Device, wgpu::Queue, String), EngineError> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapter = instance
        .enumerate_adapters(wgpu::Backends::VULKAN)
        .into_iter()
        .find(|a| {
            matches!(
                a.get_info().device_type,
                wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
            )
        })
        .ok_or_else(|| EngineError::Runner("no hardware Vulkan adapter".into()))?;
    let info = adapter.get_info();
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default(), None))
            .map_err(|e| EngineError::Runner(e.to_string()))?;
    Ok((
        device,
        queue,
        format!("{} {} {}", info.name, info.driver, info.driver_info),
    ))
}
