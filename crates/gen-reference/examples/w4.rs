use ferroflow::{env::Rng, gen_policy::FlowPolicy};
use gen_core::{Inference, Shape};
use gen_reference::flow::{Flow, Workspace};
use gen_samplers::{Method, SamplingConfig};
use std::{hint::black_box, time::Instant};
fn main() {
    let mut rng = Rng::new(42);
    let p = FlowPolicy::new(&mut rng, 64, 256, 64);
    let obs: Vec<_> = (0..512).map(|_| rng.normal()).collect();
    let z: Vec<_> = (0..2048).map(|_| rng.normal()).collect();
    let cfg = SamplingConfig::unit(Method::Euler, 8);
    let mut s = Workspace::new(&p, 8);
    let mut out = vec![0.; 2048];
    let mut reference = vec![0.; 2048];
    let baseline = |r: &mut [f32]| {
        for i in 0..8 {
            r[i * 256..][..256].copy_from_slice(&p.sample_chunk(
                &obs[i * 64..][..64],
                &z[i * 256..][..256],
                8,
            ))
        }
    };
    let mut candidate = |r: &mut [f32]| {
        Flow(&p)
            .sample_into(&obs, Shape(8, 16, 16), &z, &cfg, r, &mut s)
            .unwrap()
    };
    baseline(&mut reference);
    let d = candidate(&mut out);
    let err = out
        .iter()
        .zip(&reference)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f32::max);
    eprintln!("max_abs={err} scratch={} nfe={}", d.scratch_bytes, d.nfe);
    assert!(err <= 1e-5);
    println!("pair,baseline_chunks_s,candidate_chunks_s");
    for i in 0..21 {
        let mut rates = [0.; 2];
        for j in 0..2 {
            let k = (i + j) % 2;
            let t = Instant::now();
            for _ in 0..32 {
                if k == 0 {
                    baseline(black_box(&mut reference))
                } else {
                    black_box(candidate(black_box(&mut out)));
                }
            }
            rates[k] = 256. / t.elapsed().as_secs_f64()
        }
        println!("{i},{},{}", rates[0], rates[1])
    }
}
