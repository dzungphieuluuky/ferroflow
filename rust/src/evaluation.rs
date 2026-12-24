//! Held-out evaluation shared by the Burn trainer and imported PPO policies.
use crate::env::{ActionRef, Env, ObsMut, Pendulum, Rng};
pub const EPISODES: usize = 16;

pub fn evaluate(offset: u64, mut sample: impl FnMut(&[f32], &mut Rng) -> Vec<f32>) -> Vec<f64> {
    let mut envs: Vec<_> = (0..EPISODES).map(|_| Pendulum::new(200)).collect();
    let mut obs = [[0.; 3]; EPISODES];
    for (i, (env, slot)) in envs.iter_mut().zip(&mut obs).enumerate() {
        env.reset(&mut Rng::new(offset + i as u64), ObsMut::actor_only(slot));
    }
    let mut noise = Rng::new(offset + 100000);
    let mut returns = vec![0.; EPISODES];
    for t in 1..=200 {
        let actions = sample(obs.as_flattened(), &mut noise);
        assert_eq!(actions.len(), EPISODES);
        for (((e, r), a), next) in envs.iter_mut().zip(&mut returns).zip(actions).zip(&mut obs) {
            assert!(a.is_finite());
            let (reward, end) = e.step(ActionRef::Continuous(&[a]), ObsMut::actor_only(next));
            assert!(
                !end.terminated
                    && end.truncated == (t == 200)
                    && reward.is_finite()
                    && next.iter().all(|v| v.is_finite())
            );
            *r += reward as f64;
        }
    }
    returns
}
