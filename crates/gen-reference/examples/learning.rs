use gen_core::{Result, Rng};
use gen_reference::{Model, ALL};
fn main() -> Result<()> {
    println!("algorithm,seed,updates,eval_seed,eval_count,initial,final,actor,teacher,q0,q1,q2");
    for algo in ALL {
        for seed in 1..=5 {
            let mut r = Rng::new(seed);
            let mut m = Model::default();
            let initial = m.evaluate(algo, 1000 + seed)?;
            for _ in 0..2000 {
                let c = if r.uniform() < 0.5 { -1. } else { 1. };
                m.update(algo, c, &mut r)?
            }
            let end = m.evaluate(algo, 1000 + seed)?;
            println!(
                "{algo:?},{seed},2000,{},512,{initial},{end},{},{},{},{},{}",
                1000 + seed,
                m.actor,
                m.teacher,
                m.critic[0],
                m.critic[1],
                m.critic[2]
            );
            assert!(end > initial)
        }
    }
    Ok(())
}
