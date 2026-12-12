use ferroflow::{env::Rng, gen_policy::FlowPolicy};
use gen_core::{DifferentiablePolicy, GenerativePolicy, Inference, PolicyError, Shape};
use gen_reference::flow::{Flow, Workspace};
use gen_samplers::{Method, SamplingConfig};
use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
fn error(e: PolicyError) -> PyErr {
    PyValueError::new_err(e.to_string())
}
fn shape(a: &PyReadonlyArrayDyn<'_, f32>) -> PyResult<Shape> {
    match a.shape() {
        [b, h, d] if *b > 0 && *h > 0 && *d > 0 => Ok(Shape(*b, *h, *d)),
        _ => Err(PyValueError::new_err(
            "expected nonempty [batch,horizon,action]",
        )),
    }
}
#[pyclass]
struct FlowRuntime {
    model: FlowPolicy,
    scratch: Workspace,
    batch: usize,
}
#[pymethods]
impl FlowRuntime {
    #[new]
    fn new(
        obs_dim: usize,
        chunk_dim: usize,
        width: usize,
        batch: usize,
        seed: u64,
    ) -> PyResult<Self> {
        if [obs_dim, chunk_dim, width, batch]
            .iter()
            .any(|&n| n == 0 || n > 1_000_000)
        {
            return Err(PyValueError::new_err("invalid dimensions"));
        }
        let model = FlowPolicy::new(&mut Rng::new(seed), obs_dim, chunk_dim, width);
        let scratch = Workspace::new(&model, batch);
        Ok(Self {
            model,
            scratch,
            batch,
        })
    }
    fn set_layer(
        &mut self,
        index: usize,
        weight: PyReadonlyArrayDyn<'_, f32>,
        bias: PyReadonlyArrayDyn<'_, f32>,
    ) -> PyResult<()> {
        let l = self
            .model
            .net
            .layers
            .get_mut(index)
            .ok_or_else(|| PyValueError::new_err("layer index"))?;
        if weight.shape() != [l.out_dim, l.in_dim]
            || bias.shape() != [l.out_dim]
            || !weight.is_c_contiguous()
        {
            return Err(PyValueError::new_err(
                "expected contiguous [out,in] and [out]",
            ));
        }
        let w = weight.as_slice()?;
        let b = bias.as_slice()?;
        l.w.copy_from_slice(w);
        l.b.copy_from_slice(b);
        Ok(())
    }
    #[pyo3(signature=(obs,noise,out,steps=8,method="euler",trace=false,max_nfe=10000))]
    #[allow(clippy::too_many_arguments)]
    fn sample_into<'py>(
        &mut self,
        py: Python<'py>,
        obs: PyReadonlyArrayDyn<'py, f32>,
        noise: PyReadonlyArrayDyn<'py, f32>,
        mut out: PyReadwriteArrayDyn<'py, f32>,
        steps: usize,
        method: &str,
        trace: bool,
        max_nfe: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let sh = shape(&noise)?;
        if sh.0 != self.batch
            || obs.shape() != [self.batch, self.model.obs_dim]
            || out.shape() != noise.shape()
            || !noise.is_c_contiguous()
            || !obs.is_c_contiguous()
            || !out.is_c_contiguous()
        {
            return Err(PyValueError::new_err("incompatible batch, shape or stride"));
        }
        let method = match method {
            "euler" => Method::Euler,
            "heun" => Method::Heun,
            "rk4" => Method::Rk4,
            "adaptive" => Method::Adaptive {
                atol: 1e-4,
                rtol: 1e-3,
            },
            _ => return Err(PyValueError::new_err("unknown method")),
        };
        let cfg = SamplingConfig {
            max_nfe,
            ..SamplingConfig::unit(method, steps)
        };
        let policy = Flow(&self.model);
        let info = PyDict::new(py);
        let output = out.as_slice_mut()?;
        let d = if trace {
            let y = policy
                .sample_from_noise(obs.as_slice()?, sh, noise.as_slice()?, &cfg)
                .map_err(error)?;
            output.copy_from_slice(&y.actions);
            let tr = y.trace.unwrap();
            info.set_item("times", tr.times)?;
            info.set_item("states", tr.states)?;
            y.diagnostics
        } else {
            policy
                .sample_into(
                    obs.as_slice()?,
                    sh,
                    noise.as_slice()?,
                    &cfg,
                    output,
                    &mut self.scratch,
                )
                .map_err(error)?
        };
        info.set_item("nfe", d.nfe)?;
        info.set_item("scratch_bytes", d.scratch_bytes)?;
        info.set_item("trace_bytes", d.trace_bytes)?;
        info.set_item("error", d.error)?;
        info.set_item("elapsed_s", d.elapsed.as_secs_f64())?;
        Ok(info)
    }
    fn noise_vjp(
        &self,
        obs: PyReadonlyArrayDyn<'_, f32>,
        z: PyReadonlyArrayDyn<'_, f32>,
        steps: usize,
        up: PyReadonlyArrayDyn<'_, f32>,
        mut out: PyReadwriteArrayDyn<'_, f32>,
    ) -> PyResult<()> {
        let sh = shape(&z)?;
        if sh.0 != self.batch
            || obs.shape() != [self.batch, self.model.obs_dim]
            || up.shape() != z.shape()
            || out.shape() != z.shape()
            || !obs.is_c_contiguous()
            || !z.is_c_contiguous()
            || !up.is_c_contiguous()
            || !out.is_c_contiguous()
        {
            return Err(PyValueError::new_err("shape or stride"));
        }
        Flow(&self.model)
            .noise_vjp(
                obs.as_slice()?,
                sh,
                z.as_slice()?,
                &SamplingConfig::unit(Method::Euler, steps),
                up.as_slice()?,
                out.as_slice_mut()?,
            )
            .map_err(error)
    }
}
#[pyfunction]
fn ppo_clip_loss(ratio: f64, advantage: f64, epsilon: f64) -> PyResult<(f64, f64)> {
    gen_objectives::ppo_clip_loss(ratio, advantage, epsilon).map_err(error)
}
#[pyfunction]
fn compute_action_jerk(x: PyReadonlyArrayDyn<'_, f32>, dt_seconds: f32) -> PyResult<f64> {
    if x.ndim() != 2 || !x.is_c_contiguous() {
        return Err(PyValueError::new_err("expected contiguous [ticks,action]"));
    }
    gen_control::compute_action_jerk(x.as_slice()?, x.shape()[1], dt_seconds).map_err(error)
}
#[pyfunction]
fn compute_mmd(
    x: PyReadonlyArrayDyn<'_, f32>,
    y: PyReadonlyArrayDyn<'_, f32>,
    bandwidth: f64,
) -> PyResult<f64> {
    if x.ndim() != 2
        || y.ndim() != 2
        || x.shape()[1] != y.shape()[1]
        || !x.is_c_contiguous()
        || !y.is_c_contiguous()
    {
        return Err(PyValueError::new_err("expected [samples,features]"));
    }
    gen_eval::compute_mmd(x.as_slice()?, y.as_slice()?, x.shape()[1], bandwidth).map_err(error)
}
/// FP32 scalar loss and analytic output gradient in a caller-owned buffer.
#[pyfunction]
fn flow_matching_loss_into(
    prediction: PyReadonlyArrayDyn<'_, f32>,
    target: PyReadonlyArrayDyn<'_, f32>,
    mask: PyReadonlyArrayDyn<'_, bool>,
    mut gradient: PyReadwriteArrayDyn<'_, f32>,
) -> PyResult<f32> {
    if prediction.ndim() != 3
        || target.shape() != prediction.shape()
        || gradient.shape() != prediction.shape()
        || mask.shape() != &prediction.shape()[..2]
        || !prediction.is_c_contiguous()
        || !target.is_c_contiguous()
        || !gradient.is_c_contiguous()
        || !mask.is_c_contiguous()
    {
        return Err(PyValueError::new_err(
            "expected contiguous [B,H,A] and bool [B,H]",
        ));
    }
    gen_objectives::flow_matching_loss(
        prediction.as_slice()?,
        target.as_slice()?,
        mask.as_slice()?,
        1.,
        gradient.as_slice_mut()?,
    )
    .map_err(error)
}
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FlowRuntime>()?;
    m.add_function(wrap_pyfunction!(flow_matching_loss_into, m)?)?;
    m.add_function(wrap_pyfunction!(ppo_clip_loss, m)?)?;
    m.add_function(wrap_pyfunction!(compute_action_jerk, m)?)?;
    m.add_function(wrap_pyfunction!(compute_mmd, m)?)?;
    Ok(())
}
