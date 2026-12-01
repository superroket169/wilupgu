# Changelog

What each release changed. Versions before 0.4.3 were git tags only and
were never published to crates.io.

## 0.11.0 (2026-12-01)

### Added
- CI runs the CPU tests under Miri, with every freed address reused when
  it can be.
- `src/tests/soundness.rs`: tests that try to break the safe layer's
  assumptions (a buffer reused at a recorded address, `replace`,
  `mem::swap`, `mem::forget`, nested scopes, other threads, a panic inside
  a scope). CI runs them under Miri again with 16 seeds.
- `rust-version = "1.95"` in `Cargo.toml`, checked in CI with every
  feature on.
- `WgpuBackend::device` and `WgpuBackend::queue`, and
  `WgpuBackend::from_device`: wilupgu on a device a wgpu app already has.
- `shader_table!`, exported: the macro the builtins are defined with, so
  another crate defines its own shaders the same way.
- `compile_fail` doctests on `Scope` for what the borrow checker rejects:
  binding a buffer made inside the scope, a slot leaving its scope or
  entering another, a recording outliving its device.
- `Storage::alloc_raw` says 0 bytes is allowed and gives a valid buffer;
  empty-tensor tests for the CPU and CUDA backends.
- The `min_lens` test (exact-size vs padded buffers) runs on the WGSL and
  CUDA code of every builtin too, not only the native code.
- `scripts/miri.sh`: every CPU test under Miri in its own process, or the
  ones matching a filter with Miri's whole report, or under several thread
  schedules (`SEEDS=N`).
- CI's Miri job runs each test in its own process (cargo-nextest), then
  the doctests.
- `scripts/tester_script.sh` runs the CUDA tests again under
  `compute-sanitizer` when the toolkit has it.
- `Trace`, kept per device and chosen in `DeviceConfig`: off (the
  default), `Counts` (totals) or `Events` (each upload, download, meta
  write, wait, run, copy, clear and replay, up to a cap). Read with
  `ComputeDevice::trace`, emptied with `take_trace`. A test on each backend
  checks that a loop of runs moves no data and waits only at the scope's
  end.
- `scripts/setup.sh`: on Ubuntu or Debian (Colab included), installs Rust,
  and nvcc and NVRTC where an NVIDIA driver has no toolkit, then runs
  `scripts/tester_script.sh`.
- `Shader::new_unchecked`, `PortableShader::shader_for_unchecked`,
  `ShaderBinary::is_checked` and `Error::UncheckedBinary`: see Changed
  (breaking).
- `examples/trace.rs`: the trace of a loop of runs.

### Fixed
- A run from another scope, nested or on another thread, no longer enters
  a capture unchecked: while a scope captures, other scopes' runs and
  captures fail with `Error::CapturedElsewhere`. Two scopes starting a
  capture at once no longer panic in the backend. (#8)
- CUDA builtins compute global indices and index products in 64 bits; in
  32 bits they wrapped past 2^32 elements or threads and read or wrote the
  wrong element. SHADERS.md standard 11.
- The builtins' `min_lens` saturate instead of wrapping, so a length too
  big for `usize` (three workgroup counts, or any product on a 32-bit
  target) fails the check instead of passing a short buffer.
- Replay finds recorded tensors and nodes by id, not by address. A tensor
  reallocated at a recorded address, or a node replaced in place, no
  longer passes as the recorded one: on the CPU a shorter buffer there was
  read and written past its end, and a CUDA graph kept the replaced node's
  freed meta buffer. (#9, #10)
- The CPU replay keeps no pointer that a later `&mut` (an upload,
  `update_meta`) voids; Miri passes every CPU test.
- Safe code can no longer run CUDA code past its `min_lens`: PTX and cubin
  take an `unsafe` constructor. (#11)
- wgpu: more than 8192 compute passes without a wait no longer lose the
  device (`Parent device is lost`) on Mesa's Intel driver, whose binding
  table pool runs out there. Back-to-back runs share one pass, and past
  4096 passes since the last wait the backend waits on its own. (#12)
- A tensor whose byte count overflows a `u64` fails with
  `Error::TooLarge`. `alloc(F32, (1 << 62) + 1)` used to ask for a 4-byte
  buffer while the tensor kept its length, so every `min_lens` check
  passed (a heap overflow on CUDA).
- A carved buffer can no longer be swapped out of its `Carved` and outlive
  its area: `Carved::buffer_mut` is crate-private.
- Safe code can no longer start or end a backend recording through
  `ComputeDevice::raw` behind the safe layer's back, which lost runs and
  then poisoned the CPU backend's lock. A second `begin_capture` on the
  CPU backend no longer poisons it.
- `Node::update_meta` changes the node's bounds only after the backend
  holds the new meta, so a panic there leaves the old bounds with the old
  meta.
- The CPU backend reports an allocation the host can't give as an `Err`
  instead of aborting.

### Changed
- CUDA loads a module image once and wgpu makes a pipeline once, shared by
  every node of that shader; they used to be made per node.
- wgpu: a WGSL shader that enables `f16` fails to build on a device
  without `SHADER_F16` with an error that names the feature.
- README: a "Known limits" section, and candle, burn and cudarc in
  "Compared to".
- A replay takes tensors and nodes that moved since the recording.
- wgpu: back-to-back runs share one compute pass, and runs are submitted
  at the next wait, download, upload or `update_meta`. On an Intel HD 620,
  4000 small runs take 0.2 s on the GPU instead of 2.8 s. A log warning
  (the `log` crate) says when 1024 passes pile up between two waits.
- README: no longer aimed at low-end hardware; the backend traits are
  named.

### Changed (breaking)
- `Builtin` is `PortableShader`: other crates' shaders are made with it too.
- `backend::io_log` and `WILUPGU_LOG_IO` are gone; each device keeps its
  own trace instead (`DeviceConfig::trace`, see Added). `DeviceConfig` has
  a `trace` field, so building it field by field needs
  `..DeviceConfig::default()`.
- `Shader::new` returns a `Result`: it fails with `Error::UncheckedBinary`
  for PTX and cubin, which take the `unsafe` `Shader::new_unchecked`.
- `PortableShader::shader_for` gives CUDA code only for this crate's
  builtins; another table takes the `unsafe` `shader_for_unchecked`.
- `WgpuBackend::submit_every` is gone; the backend decides when to submit.
- Backend contract: `Capturable::replay` may get buffers and nodes that
  moved since the recording, so a capture depends only on the memory they
  point to. A backend that takes WGSL, GLSL, SPIR-V or native code keeps
  every out-of-bounds access defined.
- `DataKind::bytes_for` returns `Option<u64>`: `None` when the bits don't
  fit a `u64`.
- `Capturable::begin_capture` and `end_capture` are `unsafe fn`: while a
  recording is open, every `execute_raw` belongs to the caller's
  recording, which only the safe layer keeps.
- `Carved::buffer_mut` is crate-private.

## 0.10.0 (2026-11-12)

### Added
- Mesh, in the plan tool: tensors, and routines of calls on them, each run
  by its key. `MeshSpec` (with `MeshDesc` and `Routine::key()`) is checked
  like a `RunSpec`; `MeshSpec::build` builds every tensor once, live, and
  every routine's calls. `Mesh::bind` binds them all into the caller's
  scope once; `MeshBound::execute(key)` queues a routine's calls, and
  `apply_dynamics` sets the `Dynamic` meta of every routine.
- `Error::DuplicateId`: two routines given one key.

### Changed
- README: the mesh, in the status and the plan tool section.

## 0.9.2 (2026-10-30)

### Added
- `examples/hollow.rs`: two runs of one plan sharing a tensor, moved with
  `Run::fill_from`.
- `examples/capture.rs`: a run recorded once and replayed.

### Changed
- `examples/custom_shader.rs` checks its shader with the parity tool
  against the CPU, so it needs `tool-parity`.
- `scripts/tester_script`: stops without cargo; without nvcc, skips the
  CUDA tests and runs parity without CUDA.

## 0.9.1 (2026-10-29)

### Added
- `examples/custom_shader.rs`: a shader of your own, with its `Signature`,
  WGSL and native code.

### Changed
- README: the CUDA backend is tested, on CUDA 13.0.

## 0.9.0 (2026-10-29)

### Added
- Hollow tensors: a tensor that lives in another run. `HollowTensor` (its
  kind and length) and `AnyTensor` (live or hollow).
- `TensorSpec::build_hollow` and `RunSpec::build_hollow`: a run whose
  tensors are all hollow, made as many times as needed. A run with a
  hollow tensor doesn't bind.
- `Run::fill_from`: moves a live tensor of one run into the hollow place of
  the same tensor in another, with no copy.
- `Run::any_tensor`, `Run::contains_hollow`; `Error::Hollow`,
  `Error::NotHollow`.

### Changed
- README: which backends are tested, where the checks stop (the shader's
  code), that CUDA builtins need `compile-nvrtc`, and the planned work.
- `cuda` replaces `tensor` in the crates.io keywords.

### Changed (breaking)
- Renamed: `RunPlan` to `RunSpec`, `PlanDesc` to `RunDesc`, `Runnable` to
  `Run`, `CapturedRunnable` to `CapturedRun`.
- Renamed: `Scope::run` to `Scope::execute`; on a bound run, `run` to
  `execute` and `run_call` to `execute_call`.
- `RunSpec::build` takes the spec, so it makes one live run; on a fail it
  gives the spec back with the error.
- `Run::tensors` and `CapturedRun::tensors` give `AnyTensor`s.
- `Run` and `CapturedRun` are in `tools::plan::run`; the `runnable` module
  is gone.

### Removed (breaking)
- The `Spec` trait. `new`, `id`, `ready` and `build` are methods of each
  spec (`TensorSpec`, `NodeSpec`, `CallSpec`, `RunSpec`) on its own.

## 0.8.1 (2026-10-28)

### Added
- `PlanBuilder` and `TensorBuilder`: a `RunPlan` made a step at a time;
  ids come back to name tensors in calls.
- `Workgroups::cover`: enough workgroups for a length, from the shader's
  workgroup width.
- `From<T> for Resolvable<T>`: a fixed value is given as `n.into()`.
- Crate docs with a runnable example and a `compile_fail` doctest for the
  scope's borrow.
- Feature labels on docs.rs.

### Changed
- README: what is checked, a compile-fail example, a comparison with wgpu,
  CubeCL and krnl.
- Examples use the builder and `Workgroups::cover`.
- README links point to the release's tag; TODO.md's stays on `main`.

### Fixed
- `examples/parity.rs` builds with every backend feature set.

## 0.8.0 (2026-10-27)

### Added
- wgpu backend (`wgpu`): WGSL, GLSL and SPIR-V.
- CUDA backend (`cuda`): PTX and cubin; not yet run on an NVIDIA GPU.
- `tool-compile` with the `ShaderCompiler` trait; `compile-nvrtc` compiles
  CUDA C++ into PTX or cubin.
- `tool-parity`: one shader case on two devices from the same seeded data,
  compared slot by slot; edge cases for every builtin.
- `Builtin::shader_for`, `ComputeDevice::first`, `wilupgu::prelude`.

### Changed (breaking)
- A shader is a `Signature` and a `ShaderBinary`; backends take binaries,
  and `build_node` can fail.

## 0.7.0 (2026-10-26)

### Added
- The plan tool (`tool-plan`): the `Spec` trait, `TensorSpec`, `NodeSpec`,
  `CallSpec`, `RunPlan`, `Runnable` and `CapturedRunnable`.
- Tensor ranges, copies and zero; `Scope::copy`; `Tensor::replace`,
  `Node::replace`, `Node::meta`.
- Backend contract: offsets on upload and download, `copy_raw`,
  `clear_raw`, `COPY_ALIGN`.
- The `add` and `plan` examples.

### Changed (breaking)
- `Buf` is `Tensor`, `BufSlot` is `TensorSlot`.
- One `Error` enum for the safe layer and the tools.

### Removed
- Tools whose work the safe layer now does.

## 0.6.0 (2026-10-19)

### Added
- The safe layer: `ComputeDevice`, buffers, `Node`, and `Scope` with
  checked runs.
- `min_lens` on every shader; a run checks buffer lengths against it.
- CPU backend: capture and replay, areas; `DeviceArea`.

## 0.5.0 (2026-10-08)

### Added
- `Resolvable`, `GlobalId`, placement and a first `SpreadTensor`.
- 17 builtins with WGSL, native and CUDA code: add, mul, scale, max, min,
  clamp, sum, dot, transpose, matmul, gemv and more. Some are general
  shaders from before 0.4.3, brought back.

## 0.4.3 (2026-09-30), first on crates.io

### Changed (breaking)
- The backend contract as traits (`Storage`, `Topology`, `Areable`, ...).

### Added
- `TensorSpec`; CUDA graph capture; wgpu GL fallback.

### Removed
- The graph and the tensor structures of 0.4.x. They are unrelated to
  today's `Tensor`, which came in 0.7.0 as the new name of `Buf`.

## Before 0.4.3 (git tags v0.4.0 to v0.4.2)

- wgpu and CUDA backends with model shaders (matmul, softmax, RMSNorm,
  attention, AdamW). Most of them moved to sequexa-core.
