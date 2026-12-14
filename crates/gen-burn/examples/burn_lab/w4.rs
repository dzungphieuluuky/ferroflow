//! Fixed-noise host-to-host W4 diagnostic, including output materialization.
use burn::prelude::*;
use ferroflow_runtime::{FlowInferencePolicy, SamplerScratch};
use gen_burn::{FlowMlp, GenerativePolicy};
use std::time::Instant;

fn dimension(key: &str) -> usize {
    include_str!("../../../../benchmarks/workloads/w4.toml")
        .lines()
        .filter_map(|line| line.split_once('='))
        .find(|(name, _)| name.trim() == key)
        .unwrap()
        .1
        .trim()
        .parse()
        .unwrap()
}

fn measure(
    name: &str,
    mut request: impl FnMut() -> Vec<f32>,
    reference: Option<&[f32]>,
) -> Vec<f32> {
    let mut result = Vec::new();
    for i in 0..6 {
        let start = Instant::now();
        result = request();
        let elapsed = start.elapsed().as_nanos();
        let expected = reference.unwrap_or(&result);
        assert_eq!(result.len(), expected.len());
        let mut error = 0f32;
        for (&x, &y) in result.iter().zip(expected) {
            assert!(x.is_finite() && y.is_finite());
            error = error.max((x - y).abs());
        }
        println!("{name},{i},{elapsed},{error}");
        assert!(error <= 1e-4);
    }
    result
}

pub fn run(device: &Device) {
    let [b, h, a, o, w, k] =
        ["batch", "horizon", "act_dim", "obs_dim", "width", "k_steps"].map(dimension);
    let policy = FlowInferencePolicy::new_seeded(o, h * a, w, 42);
    let data = |n: usize| {
        (0..n)
            .map(|i| (i % 101) as f32 / 50. - 1.)
            .collect::<Vec<_>>()
    };
    let obs = data(b * o);
    let noise = data(b * h * a);
    let model = FlowMlp::from_ffif(&policy, device).unwrap();
    let inputs = || {
        (
            Tensor::from_data(TensorData::new(obs.clone(), [b, o]), device),
            Tensor::from_data(TensorData::new(noise.clone(), [b, h, a]), device),
        )
    };
    let read = |x: Tensor<3>| x.into_data().try_into_vec::<f32>().unwrap();
    eprintln!("seed=42 batch={b} horizon={h} action={a} obs={o} width={w} nfe={k}");
    println!("path,request,host_ns,max_abs_vs_burn");
    let reference = measure(
        "burn",
        || {
            let (c, z) = inputs();
            read(model.sample_from_noise(&c, z, k))
        },
        None,
    );
    assert_eq!(reference.len(), b * h * a);
    let start = Instant::now();
    let sampler = model.prepare_euler(b, k).unwrap();
    device.sync().unwrap();
    eprintln!("prepare_ns={}", start.elapsed().as_nanos());
    measure(
        "prepared",
        || {
            let (c, z) = inputs();
            read(sampler.sample(&c, z))
        },
        Some(&reference),
    );
    let mut scratch = SamplerScratch::new(&policy, b);
    let output = measure(
        "native",
        || {
            let mut out = vec![0.; b * h * a];
            policy.sample_batch_in_place(&obs, &noise, b, k, &mut out, &mut scratch);
            out
        },
        Some(&reference),
    );
    if let Some(path) = std::env::args().nth(3) {
        std::fs::write(
            path,
            output
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    }
}
