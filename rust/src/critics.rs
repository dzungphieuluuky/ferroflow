//! Shared clipped double-Q regression for SAC, TD3 and QF3.
use crate::{
    env::Rng,
    mlp::{Activation, Net, NetScratch},
    replay::ReplayBatch,
};

pub(crate) struct TwinQ {
    pub online: [Net; 2],
    targets: [Net; 2],
    scratch: Option<[NetScratch; 2]>,
    scratch_batch: usize,
    next_sa: Vec<f32>,
    grads: [Vec<f32>; 2],
    adam_t: f32,
}
impl TwinQ {
    pub fn new_with_arch(
        rng: &mut Rng,
        input: usize,
        hidden: usize,
        act: Activation,
        layer_norm: bool,
    ) -> Self {
        let online = std::array::from_fn(|_| {
            Net::new_with_act(rng, &[input, hidden, hidden, 1], act).with_layer_norm(layer_norm)
        });
        Self {
            targets: online.clone(),
            online,
            scratch: None,
            scratch_batch: 0,
            next_sa: Vec::new(),
            grads: [Vec::new(), Vec::new()],
            adam_t: 1.,
        }
    }
    pub fn update(
        &mut self,
        batch: &ReplayBatch,
        next: &[f32],
        gamma: f32,
        lr: f32,
        adjust: impl Fn(usize, f32) -> f32,
    ) {
        self.update_inner(batch, next, gamma, lr, None, adjust);
    }
    /// Fused Q-network update + Polyak target update in a single parameter pass.
    pub fn update_and_polyak(
        &mut self,
        batch: &ReplayBatch,
        next: &[f32],
        gamma: f32,
        lr: f32,
        tau: f32,
        adjust: impl Fn(usize, f32) -> f32,
    ) {
        self.update_inner(batch, next, gamma, lr, Some(tau), adjust);
    }
    fn update_inner(
        &mut self,
        batch: &ReplayBatch,
        next: &[f32],
        gamma: f32,
        lr: f32,
        polyak_tau: Option<f32>,
        adjust: impl Fn(usize, f32) -> f32,
    ) {
        let b = batch.rew.len();
        let od = batch.obs.len() / b;
        let ad = batch.act.len() / b;
        let sad = od + ad;
        if self.scratch_batch < b {
            self.scratch = Some([
                NetScratch::new(&self.online[0], b),
                NetScratch::new(&self.online[1], b),
            ]);
            self.scratch_batch = b;
            self.grads[0].resize(b, 0.0);
            self.grads[1].resize(b, 0.0);
        }
        self.next_sa.resize(b * sad, 0.0);
        concat_obs_act_into(&batch.next_obs, next, &mut self.next_sa, b, od, ad);
        let next_sa = &self.next_sa[..b * sad];
        let parallel = self.online[0].layers[0].out_dim >= 128;
        let (mut targets, other) = if parallel {
            let [t0, t1] = &self.targets;
            std::thread::scope(|s| {
                let h = s.spawn(|| t1.forward_eval(next_sa, b));
                let r0 = t0.forward_eval(next_sa, b);
                (r0, h.join().unwrap())
            })
        } else {
            (
                self.targets[0].forward_eval(next_sa, b),
                self.targets[1].forward_eval(next_sa, b),
            )
        };
        for (i, t) in targets.iter_mut().enumerate() {
            *t = batch.rew[i] + gamma * (1. - batch.done[i]) * adjust(i, t.min(other[i]));
        }
        let sa = &batch.sa;
        let adam_t = self.adam_t;
        let step_one = |net: &mut Net, tgt: &mut Net, sc: &mut NetScratch, grad: &mut [f32]| {
            let pred = net.forward_with_scratch(sa, b, sc);
            let inv_b = 2.0 / b as f32;
            for ((g, &p), &t) in grad.iter_mut().zip(pred).zip(&targets) {
                *g = (p - t) * inv_b;
            }
            net.backward_with_scratch(sa, b, grad, sc);
            if let Some(tau) = polyak_tau {
                net.adam_zero_polyak(tgt, lr, adam_t, tau);
            } else {
                net.adam_zero(lr, adam_t);
            }
        };
        let [o0, o1] = &mut self.online;
        let [t0, t1] = &mut self.targets;
        let [sc0, sc1] = self.scratch.as_mut().unwrap();
        let [g0, g1] = &mut self.grads;
        if parallel {
            std::thread::scope(|s| {
                s.spawn(|| step_one(o1, t1, sc1, &mut g1[..b]));
                step_one(o0, t0, sc0, &mut g0[..b]);
            });
        } else {
            step_one(o0, t0, sc0, &mut g0[..b]);
            step_one(o1, t1, sc1, &mut g1[..b]);
        }
        self.adam_t += 1.;
    }
    pub fn polyak(&mut self, tau: f32) {
        for (target, online) in self.targets.iter_mut().zip(&self.online) {
            target.polyak_from(online, tau);
        }
    }
}
pub(crate) fn concat_obs_act_into(
    obs: &[f32],
    act: &[f32],
    out: &mut [f32],
    batch: usize,
    od: usize,
    ad: usize,
) {
    let sad = od + ad;
    for k in 0..batch {
        let base = k * sad;
        out[base..base + od].copy_from_slice(&obs[k * od..(k + 1) * od]);
        out[base + od..base + sad].copy_from_slice(&act[k * ad..(k + 1) * ad]);
    }
}
pub(crate) fn concat_obs_act(
    obs: &[f32],
    act: &[f32],
    batch: usize,
    od: usize,
    ad: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * (od + ad)];
    concat_obs_act_into(obs, act, &mut out, batch, od, ad);
    out
}
