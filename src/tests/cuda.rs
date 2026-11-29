use super::*;
use crate::backend::dtype::{DataKind, DataType, F32};
use crate::backend::shader::{Ptx, Shader, ShaderBinary};
use crate::safe::{Arg, ComputeDevice, DeviceConfig, MetaValue};
use crate::tools::builtins::{PortableShader, ADD, ALL, SCALE};
use crate::tools::compile::compilers::nvrtc::Nvrtc;
use crate::tools::compile::ShaderCompiler;

// The first CUDA device, or `None`, with a note, without one or without NVRTC.
fn device() -> Option<ComputeDevice<CudaBackend>> {
    let Some(info) = CudaBackend::choosable_devices().into_iter().next() else {
        eprintln!("no CUDA device; skipped");
        return None;
    };
    // SAFETY: it only tries to open the library.
    if !unsafe { cudarc::nvrtc::sys::is_culib_present() } {
        eprintln!("NVRTC isn't installed; skipped");
        return None;
    }
    let cuda = CudaBackend::attach(info).unwrap();
    Some(ComputeDevice::new(cuda, DeviceConfig::default()))
}

fn shader(builtin: &'static PortableShader) -> Shader {
    let ptx: Ptx = Nvrtc::default().compile(&builtin.cuda).unwrap();
    // SAFETY: a builtin's code keeps to its `min_lens` (docs/SHADERS.md).
    unsafe { Shader::new_unchecked(&builtin.signature, ShaderBinary::Ptx(ptx)) }
}

fn scale_meta(n: u32, factor: f32) -> [MetaValue; 2] {
    [MetaValue::Uint(n), MetaValue::Float(factor)]
}

#[test]
fn choosable_devices_never_panics() {
    let _ = CudaBackend::choosable_devices();
}

#[test]
fn every_builtin_loads() {
    let Some(dev) = device() else { return };
    for b in ALL {
        let meta: Vec<MetaValue> = b
            .signature
            .meta
            .iter()
            .map(|field| match field.ty {
                crate::backend::shader::MetaType::Uint => MetaValue::Uint(1),
                crate::backend::shader::MetaType::Float => MetaValue::Float(0.5),
            })
            .collect();
        dev.node(&shader(b), &meta, Workgroups::linear(1))
            .unwrap_or_else(|e| panic!("`{}`: {e}", b.signature.name));
    }
}

#[test]
fn add_runs() {
    let Some(dev) = device() else { return };
    let mut x = dev.tensor_from(&F32::wrap(vec![1.0, 2.0, 3.0])).unwrap();
    let mut y = dev.tensor_from(&F32::wrap(vec![10.0, 20.0, 30.0])).unwrap();
    let mut add = dev
        .node(&shader(&ADD), &[MetaValue::Uint(3)], Workgroups::linear(1))
        .unwrap();
    dev.scope(|s| {
        let (x, y, add) = (s.bind(&mut x)?, s.bind(&mut y)?, s.bind_node(&mut add)?);
        s.execute(add, &[Arg::Write(x), Arg::Read(y)])
    })
    .unwrap();
    assert_eq!(x.download_vec::<F32>().unwrap(), vec![11.0, 22.0, 33.0]);
}

// `Storage::alloc_raw` gives a valid buffer for 0 bytes.
#[test]
fn an_empty_tensor_round_trips_and_runs() {
    let Some(dev) = device() else { return };
    let mut x = dev.alloc(DataKind::F32, 0).unwrap();
    let mut y = dev.alloc(DataKind::F32, 0).unwrap();
    x.upload_slice::<F32>(&[]).unwrap();
    x.zero().unwrap();
    let mut add = dev
        .node(&shader(&ADD), &[MetaValue::Uint(0)], Workgroups::linear(1))
        .unwrap();
    dev.scope(|s| {
        let (x, y, add) = (s.bind(&mut x)?, s.bind(&mut y)?, s.bind_node(&mut add)?);
        s.execute(add, &[Arg::Write(x), Arg::Read(y)])
    })
    .unwrap();
    assert_eq!(x.download_vec::<F32>().unwrap(), Vec::<f32>::new());
}

#[test]
fn update_meta_reaches_only_the_runs_after_it() {
    let Some(dev) = device() else { return };
    let mut x = dev.tensor_from(&F32::wrap(vec![1.0, 2.0])).unwrap();
    let mut scale = dev
        .node(&shader(&SCALE), &scale_meta(2, 2.0), Workgroups::linear(1))
        .unwrap();
    // x * 2, then x * 3, queued back to back with no wait between.
    dev.scope(|s| {
        let (xs, n) = (s.bind(&mut x)?, s.bind_node(&mut scale)?);
        s.execute(n, &[Arg::Write(xs)])?;
        s.update_meta(n, &scale_meta(2, 3.0))?;
        s.execute(n, &[Arg::Write(xs)])
    })
    .unwrap();
    assert_eq!(x.download_vec::<F32>().unwrap(), vec![6.0, 12.0]);
}

#[test]
fn replay_runs_with_the_current_meta() {
    let Some(dev) = device() else { return };
    let mut x = dev.tensor_from(&F32::wrap(vec![1.0, 2.0])).unwrap();
    let mut scale = dev
        .node(&shader(&SCALE), &scale_meta(2, 2.0), Workgroups::linear(1))
        .unwrap();
    let recorded = dev.scope(|s| {
        let (xs, n) = (s.bind(&mut x)?, s.bind_node(&mut scale)?);
        s.capture(|| s.execute(n, &[Arg::Write(xs)]))
    });
    let recording = match recorded {
        Ok(recording) => recording,
        Err(e) if e.to_string().contains("can't capture") => {
            eprintln!("{e}; skipped");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    // Recording ran nothing.
    assert_eq!(x.download_vec::<F32>().unwrap(), vec![1.0, 2.0]);
    dev.scope(|s| {
        let (_, n) = (s.bind(&mut x)?, s.bind_node(&mut scale)?);
        s.replay(&recording)?;
        s.update_meta(n, &scale_meta(2, 3.0))?;
        s.replay(&recording)
    })
    .unwrap();
    assert_eq!(x.download_vec::<F32>().unwrap(), vec![6.0, 12.0]);
}

#[test]
fn ranges_copies_and_zero_round_trip() {
    let Some(dev) = device() else { return };
    let mut a = dev
        .tensor_from(&F32::wrap(vec![1.0, 2.0, 3.0, 4.0, 5.0]))
        .unwrap();
    a.upload_at(1, &F32::wrap(vec![20.0, 30.0])).unwrap();
    assert_eq!(
        F32::unwrap(a.download_range(0, 4).unwrap()),
        Some(vec![1.0, 20.0, 30.0, 4.0])
    );
    let mut b = dev.tensor_from(&F32::wrap(vec![0.0; 5])).unwrap();
    a.copy_into(1, &mut b, 2, 3).unwrap();
    assert_eq!(
        b.download_vec::<F32>().unwrap(),
        vec![0.0, 0.0, 20.0, 30.0, 4.0]
    );
    b.zero().unwrap();
    assert_eq!(b.download_vec::<F32>().unwrap(), vec![0.0; 5]);
}

#[test]
fn area_buffers_run_like_allocated_ones() {
    let Some(dev) = device() else { return };
    let area = dev.reserve(1024);
    let mut x = area.alloc(crate::backend::dtype::DataKind::F32, 3).unwrap();
    let mut y = area.alloc(crate::backend::dtype::DataKind::F32, 3).unwrap();
    x.upload(&F32::wrap(vec![1.0, 2.0, 3.0])).unwrap();
    y.upload(&F32::wrap(vec![1.0, 1.0, 1.0])).unwrap();
    let mut add = dev
        .node(&shader(&ADD), &[MetaValue::Uint(3)], Workgroups::linear(1))
        .unwrap();
    dev.scope(|s| {
        let (x, y, add) = (s.bind(&mut x)?, s.bind(&mut y)?, s.bind_node(&mut add)?);
        s.execute(add, &[Arg::Write(x), Arg::Read(y)])
    })
    .unwrap();
    assert_eq!(x.download_vec::<F32>().unwrap(), vec![2.0, 3.0, 4.0]);
}

// SHADERS.md standard 10 for the CUDA code of every builtin.
#[test]
fn min_lens_cover_what_cuda_code_touches() {
    let Some(dev) = device() else { return };
    crate::tools::builtins::tests::min_lens_cover_what_code_touches(&dev, shader);
}

// Nodes of one shader share its loaded module, each with its own meta;
// another shader loads its own.
#[test]
fn a_module_loads_once_per_shader() {
    let Some(dev) = device() else { return };
    let (add, scale) = (shader(&ADD), shader(&SCALE));
    let wg = Workgroups::linear(1);
    let mut first = dev.node(&add, &[MetaValue::Uint(1)], wg).unwrap();
    let mut both = dev.node(&add, &[MetaValue::Uint(2)], wg).unwrap();
    assert_eq!(dev.raw().functions.lock().unwrap().len(), 1);
    let _scale = dev.node(&scale, &scale_meta(1, 2.0), wg).unwrap();
    assert_eq!(dev.raw().functions.lock().unwrap().len(), 2);

    let mut x = dev.tensor_from(&F32::wrap(vec![1.0, 1.0])).unwrap();
    let mut y = dev.tensor_from(&F32::wrap(vec![10.0, 10.0])).unwrap();
    dev.scope(|s| {
        let (x, y) = (s.bind(&mut x)?, s.bind(&mut y)?);
        let (first, both) = (s.bind_node(&mut first)?, s.bind_node(&mut both)?);
        s.execute(first, &[Arg::Write(x), Arg::Read(y)])?;
        s.execute(both, &[Arg::Write(x), Arg::Read(y)])
    })
    .unwrap();
    assert_eq!(x.download_vec::<F32>().unwrap(), vec![21.0, 11.0]);
}

// Item 7 of the checks: the safe layer adds no transfer or wait to a loop
// of runs on CUDA.
#[test]
fn a_steady_loop_moves_nothing_on_cuda() {
    let Some(info) = CudaBackend::choosable_devices().into_iter().next() else {
        eprintln!("no CUDA device; skipped");
        return;
    };
    // SAFETY: it only tries to open the library.
    if !unsafe { cudarc::nvrtc::sys::is_culib_present() } {
        eprintln!("NVRTC isn't installed; skipped");
        return;
    }
    crate::safe::trace::tests::a_steady_loop_moves_nothing(
        CudaBackend::attach(info).unwrap(),
        &shader(&ADD),
    );
}

// A table of another crate gets CUDA code only through the unsafe variant;
// a copy of a builtin counts as another table.
#[test]
fn only_builtins_give_cuda_code_to_safe_code() {
    use crate::backend::shader::Signature;
    let copy: &'static PortableShader = Box::leak(Box::new(PortableShader {
        signature: Signature {
            name: ADD.signature.name,
            meta: ADD.signature.meta,
            layout: ADD.signature.layout,
            min_lens: ADD.signature.min_lens,
            workgroup_size: ADD.signature.workgroup_size,
        },
        wgsl: ADD.wgsl.clone(),
        cuda: ADD.cuda.clone(),
        native: ADD.native,
    }));
    assert!(matches!(
        copy.shader_for::<CudaBackend>(),
        Err(crate::Error::UncheckedBinary { shader: "add" })
    ));

    let Some(_dev) = device() else { return };
    assert!(ADD.shader_for::<CudaBackend>().is_ok());
    // SAFETY: the same code as the `add` builtin.
    assert!(unsafe { copy.shader_for_unchecked::<CudaBackend>() }.is_ok());
}
