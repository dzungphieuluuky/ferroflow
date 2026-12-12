use super::*;
use crate::vulkan::{read, vulkan_device};
use std::sync::{atomic::AtomicU8, Arc};
use wgpu::{util::DeviceExt, BufferUsages as Usage};

/// Fused three-layer FFIF Euler sampler. Persistent slots are indexed by
/// scheduler slot, independent of active-row compaction.
pub struct ResidentRunner {
    layout: Layout,
    capacity: usize,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: String,
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    state: wgpu::Buffer,
    jobs: wgpu::Buffer,
    readback: wgpu::Buffer,
    descriptors: Vec<[u32; 4]>,
    status: Arc<AtomicU8>,
    failed: bool,
    stats: ResidentStats,
}

/// Logical payload bytes excluding initialization and driver staging.
#[derive(Debug, Default, Clone, Copy)]
pub struct ResidentStats {
    pub submissions: u64,
    pub readbacks: u64,
    pub uploaded_bytes: u64,
    pub downloaded_bytes: u64,
}
impl ResidentRunner {
    pub fn adapter(&self) -> &str {
        &self.adapter
    }
    pub fn new(
        policy: &FlowInferencePolicy,
        batch: usize,
        capacity: usize,
    ) -> Result<Self, EngineError> {
        let layout = validate_model(policy, batch)?;
        layout.validate(capacity)?;
        let [a, b, _] = policy.layers.as_slice() else {
            return Err(EngineError::Layout);
        };
        let (device, queue, adapter) = vulkan_device()?;
        let limits = device.limits();
        let max = limits.max_storage_buffer_binding_size as usize / 4;
        let state_len = (layout.observation + layout.latent) * capacity;
        let params: usize = policy.layers.iter().map(|l| l.w.len() + l.b.len()).sum();
        if batch > limits.max_compute_workgroups_per_dimension as usize
            || state_len > max
            || params > max
            || layout.width() + a.out_dim + b.out_dim + 16
                > limits.max_compute_workgroup_storage_size as usize / 4
        {
            return Err(EngineError::Layout);
        }
        let source = format!(
            "const OBS={}u; const D={}u; const A={}u; const B={}u;\n{}",
            layout.observation,
            layout.latent,
            a.out_dim,
            b.out_dim,
            include_str!("resident.wgsl")
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("resident Euler"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("resident Euler"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let mut packed = Vec::with_capacity(params);
        for l in &policy.layers {
            for i in 0..l.in_dim {
                packed.extend(l.w.chunks_exact(l.in_dim).map(|row| row[i]));
            }
            packed.extend_from_slice(&l.b);
        }
        let weights = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&packed),
            usage: Usage::STORAGE,
        });
        let buffer = |n: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (4 * n) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let state = buffer(
            state_len,
            Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
        );
        let jobs = buffer(batch * 4, Usage::STORAGE | Usage::COPY_DST);
        let readback = buffer(batch * layout.latent, Usage::MAP_READ | Usage::COPY_DST);
        let buffers = [&weights, &state, &jobs];
        let entries: [_; 3] = std::array::from_fn(|i| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: buffers[i].as_entire_binding(),
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Ok(Self {
            layout,
            capacity,
            device,
            queue,
            adapter,
            pipeline,
            group,
            state,
            jobs,
            readback,
            descriptors: vec![[0; 4]; batch],
            status: Arc::new(AtomicU8::new(0)),
            failed: false,
            stats: Default::default(),
        })
    }
    /// Reuse a runner across workloads, resetting counters for the new engine.
    pub fn engine(
        mut self,
        capacity: usize,
        admission: Admission,
    ) -> Result<InferenceEngine<Self>, EngineError> {
        if capacity > self.capacity {
            return Err(EngineError::Layout);
        }
        self.check()?;
        self.stats = Default::default();
        let layout = self.layout;
        InferenceEngine::from_layout(self, capacity, admission, Euler, layout)
    }
    fn check(&self) -> Result<(), EngineError> {
        if self.failed {
            Err(EngineError::Runner(
                "recreate resident runner after readback failure".into(),
            ))
        } else {
            Ok(())
        }
    }
}
impl InferenceEngine<ResidentRunner> {
    pub fn resident_stats(&self) -> ResidentStats {
        self.runner.stats
    }

    /// Advance up to 32 steps, stopping at the next completion or caller limit.
    /// Returns total row evaluations. Use 1 for step-level cancellation.
    /// Only terminal actions are checked for finiteness. A failed readback
    /// invalidates device state. Cancel outstanding IDs and recreate the runner.
    pub fn advance(&mut self, max_steps: usize) -> Result<usize, EngineError> {
        if max_steps == 0 {
            return Err(EngineError::InvalidRequest);
        }
        let r = &mut self.runner;
        r.check()?;
        let s = &mut self.scheduler;
        s.admit();
        let rows = s.active.len();
        if rows == 0 {
            return Ok(0);
        }
        let count = s.active.iter().fold(max_steps.min(32), |n, &i| {
            let slot = s.slots[i];
            n.min(slot.steps - slot.step)
        });
        let p = &mut self.pool;
        let d = p.layout.latent;
        let o = p.layout.observation;
        let stride = d + o;
        let mut finished = 0;
        for (row, &i) in s.active.iter().enumerate() {
            let slot = s.slots[i];
            if slot.step == 0 {
                p.input[..d].copy_from_slice(&p.latents[i * d..][..d]);
                p.input[d..stride].copy_from_slice(&p.observations[i * o..][..o]);
                r.queue.write_buffer(
                    &r.state,
                    (i * stride * 4) as u64,
                    bytemuck::cast_slice(&p.input[..stride]),
                );
                r.stats.uploaded_bytes += (stride * 4) as u64;
            }
            r.descriptors[row] = [i as u32, slot.step as u32, slot.steps as u32, count as u32];
        }
        r.queue
            .write_buffer(&r.jobs, 0, bytemuck::cast_slice(&r.descriptors[..rows]));
        r.stats.uploaded_bytes += (rows * 16) as u64;
        let mut encoder = r.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&r.pipeline);
            pass.set_bind_group(0, &r.group, &[]);
            pass.dispatch_workgroups(rows as u32, 1, 1);
        }
        for &i in &s.active {
            let slot = s.slots[i];
            if slot.step + count == slot.steps {
                encoder.copy_buffer_to_buffer(
                    &r.state,
                    (i * stride * 4) as u64,
                    &r.readback,
                    (finished * d * 4) as u64,
                    (d * 4) as u64,
                );
                finished += 1;
            }
        }
        r.queue.submit(Some(encoder.finish()));
        r.stats.submissions += 1;
        if finished > 0 {
            if let Err(e) = read(
                &r.device,
                &r.readback,
                &r.status,
                &mut p.output[..finished * d],
            ) {
                r.failed = true;
                return Err(e);
            }
            r.stats.readbacks += 1;
            r.stats.downloaded_bytes += (finished * d * 4) as u64;
        } else {
            // Bound queued command and upload memory even under continuous cancellation.
            r.device.poll(wgpu::Maintain::Wait);
        }
        for row in (0..rows).rev() {
            let i = s.active[row];
            let slot = &mut s.slots[i];
            slot.step += count;
            if slot.step == slot.steps {
                finished -= 1;
                let x = &p.output[finished * d..][..d];
                let outcome = if x.iter().all(|v| v.is_finite()) {
                    p.latents[i * d..][..d].copy_from_slice(x);
                    Outcome::Completed
                } else {
                    Outcome::NonFinite
                };
                s.active.swap_remove(row);
                s.ready.push_back((i, outcome));
            }
        }
        Ok(rows * count)
    }
}
