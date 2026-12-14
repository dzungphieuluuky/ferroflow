//! Held-out evaluation shared by the Burn trainer and imported PPO policies.
use crate::env::{Env, Pendulum, Rng};
pub const EPISODES: usize = 16;

pub fn evaluate(offset: u64, mut sample: impl FnMut(&[f32], &mut Rng) -> Vec<f32>) -> Vec<f64> {
    let mut envs: Vec<_> = (0..EPISODES).map(|_| Pendulum::new(200)).collect();
    let mut obs: Vec<_> = envs
        .iter_mut()
        .enumerate()
        .flat_map(|(i, e)| e.reset(&mut Rng::new(offset + i as u64)))
        .collect();
    let mut noise = Rng::new(offset + 100000);
    let mut returns = vec![0.; EPISODES];
    for t in 1..=200 {
        let actions = sample(&obs, &mut noise);
        assert_eq!(actions.len(), EPISODES);
        obs.clear();
        for ((e, r), a) in envs.iter_mut().zip(&mut returns).zip(actions) {
            assert!(a.is_finite());
            let (next, reward, term, trunc) = e.step_ex(&[a]);
            assert!(
                !term
                    && trunc == (t == 200)
                    && reward.is_finite()
                    && next.iter().all(|v| v.is_finite())
            );
            *r += reward as f64;
            obs.extend(next);
        }
    }
    returns
}
