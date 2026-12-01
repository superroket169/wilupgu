# TODO

Open wilupgu work only. Finished items are deleted; history is in git log.
Model-specific work (attention, rope, optimizers) belongs to sequexa-core's list.

## Before announcing

The first public post (Reddit, HN) waits for these, whichever release they
land in. New tools are not on the list.

1. wgpu runs on at least one discrete GPU, and `examples/parity.rs`
   passes there.
2. README's top bullets match what has been tested by then.
3. The post names only what the release has: a naga compiler if it has
   landed, autograd and quantization as planned.
4. A soundness review is asked on users.rust-lang.org first, and the post
   invites people to break the safe API and open issues.

## Soundness

- **Break-it tests** live in `src/tests/soundness.rs`; CI runs them under
  Miri with 16 seeds. A new `// SAFETY:` note gets a test there that tries
  to break it. A test that has to hit a race sets the state up so it
  happens every time (the pool for address reuse) instead of running
  thousands of times.
- **loom** on the capture lock:
  [#15](https://github.com/superroket169/wilupgu/issues/15).
- **`CheckedBackend<B>`**: a wrapper that asserts every `# Safety`
  precondition of the contract, so tests and Miri catch a broken one
  instead of the CPU backend's own bounds checks hiding it.
- **Shuffle test backend** for lanes: each lane its own queue, run in a
  random order that keeps only the waits that were asked for, so a missing
  wait shows up as a wrong result under some seeds.

## Design

Each tool gets its own feature once it builds (`tool-plan`, `tool-parity`).
Tools import each other as a DAG; a check for that is still to write.

- Pool size: how `DeviceConfig::pool_bytes` should be picked or adjusted
  over a run (rolling) is still open.
- **`HollowSpec`**: a tensor's place in a `RunDesc` that another spec owns
  (id, kind, len), built as a hollow tensor. `TensorSpec::build_hollow`
  can't stand in: it needs the len known and carries no id. Wanted once a
  mesh routine is captured on its own (a captured run owns its tensors),
  or by spread.
- **`Run` and `Mesh`** share most of their code (build, bind,
  `long_enough`, `apply_dynamics`); a `Run` is a `Mesh` with one routine.
  Merge them.

- **Autograd** (`tools/passes/autograd.rs`, `tool-passes`). A struct
  holding a table from shader signature to derivative rule, with a method
  like `apply(spec, forward_key)` that gives back a `MeshSpec` with a
  backward routine and its key.
  - A rule belongs to a shader, not a call; builtins can ship theirs. A
    rule gets the forward call and the gradient ids of what it writes, and
    gives backward calls. `None` means stop-gradient.
  - Which slots are read or written comes from the signature's roles.
  - Gradients accumulate (`+=`); the backward routine starts by zeroing
    them.
  - It returns each tensor's gradient id (`x -> dx`); the user writes `dy`
    into the seed's tensor. `Dynamic` meta can't: it holds scalars.
  - In-place overwrites of tensors backward needs are checked at build.
  - The optimizer is not part of it; it is a routine of its own.
  - Passes that change a call (quantize) need its `CallSpec` id kept.

- **Plan steps** (`AnyStep`). A step is more than a shader call: a copy, a
  transfer between devices, a library call (`tool-blas`).
  - A crate-private `Step` trait: `accesses()` (which tensor, read or
    write, how many elements) and `check_own()` (only what is the step's
    own, like two devices for a transfer).
  - The shared checks (`long_enough`, kinds, aliasing) run once over
    `accesses()`, through `rules`, not in each step.
  - The user picks an `AnyStep`. The set is closed, so a trusted step (a
    library call) can't be added from safe code.

- **Lanes**: multi-stream, and compute overlapping transfers.
  - A scope only has `lane()`. Every operation is a lane's: `bind`,
    `upload`, `download`, `copy`, `execute`, `update_meta`, `capture`,
    `replay`.
  - `lane.bind(&mut tensor)` gives a token: the right to write the tensor
    in that lane. Handing it over is explicit, so every wait is a line in
    the code:
    - `t.share()` ends writing.
    - `lane.read(&sh)` waits for the last writer (RAW).
    - `lane.take(sh)` waits for every reader (WAR) and gives the write
      right to that lane.
    - Nothing waits within one lane.
  - Borrows last until the scope ends, which syncs, so a forgotten lane or
    token is safe.
  - `lane.capture` hands its closure a `CaptureLane` with no `read` or
    `take`: a captured stream can't wait on an event recorded outside the
    capture. A replay checks that each recorded tensor's token is in that
    lane.
  - `PinnedHost`: host memory the device allocates, given in by value for
    an async upload and taken back. How it comes back is open
    (`reclaim(ticket)`, which waits, is one way). Outside a scope, uploads
    and downloads stay synchronous.
  - Backend: an `unsafe` stream and event contract (run on a stream, record,
    wait), behind an optional trait. Single-queue backends (wgpu, CPU) put
    every lane on their one queue, and a hand-over waits for nothing.
    Streams and events come from a pool.
  - To check once the signatures are written: whether the runtime
    `not_aliased` check becomes unneeded on the lane path.
- **Plan scheduler**: lanes picked from the plan's dependency graph (each
  call's tensor ids and its signature's roles). Its choice, which call runs
  on which lane and where it waits, is readable data, like `Run::order()`,
  and can be given by hand.

- **`VerifiedWgsl`**: made only through a naga check of the code against
  its `Signature` (the builtins' `wgsl_follows_the_standards` test, opened
  to users). It becomes required once WGSL is a source for CUDA.
- **`min_lens` from naga IR**: checked, not derived, for affine indices
  under a guard (every builtin is one). Either proven or "can't tell".
- **nagacu**: a separate crate, a compiler in `tools/compile`. WGSL through
  naga IR to CUDA C++.
  - By default, every buffer access is bounded against the buffer's real
    size, passed as hidden kernel arguments, so its output runs on CUDA
    from safe code.
  - Optionally, checks an analysis proves are dropped, and the output is
    compared to the checked one with parity.
  - WGSL behavior that is undefined in CUDA C++ is emitted as defined code:
    signed overflow, integer division by zero and `INT_MIN / -1`, shifts
    past the bit width, out-of-range float to int, uninitialized `var`s and
    workgroup memory (zeroed), side-effect-free infinite loops, `bitcast`,
    `abs(INT_MIN)`, `extractBits` / `insertBits`, local arrays out of
    bounds; no `__restrict__`.
  - First goal: the builtins' WGSL, checked against their hand-written CUDA
    with parity.

- **`Device<X>`** (idea). The tools' `Device` enum keeps one variant per
  in-tree backend, each behind its feature, plus `Extra(X)` for a user's
  own backend (`X: Backend`, default an empty enum). A user with several
  backends of their own writes their own enum, implements `Backend` on it
  and passes it as `X`. No `dyn`, no fork of wilupgu.
- **SysTopology** (no draft yet). Built when wilupgu starts up: discovers
  the machine's devices, enables the backends that can run on them,
  computes device capacities and exposes the result as data. That data is
  then used to pick sizes (batch size and the like) and to distribute a
  graph across devices (suggestion functions were planned for this). A
  `Resolvable` handed to SysTopology is resolved to the largest value these
  devices can hold. Which backends are usable at runtime is decided here,
  not by `cfg`s on shader code.
- **CUDA backend**: tested on CUDA 13.0 only, on two NVIDIA GPUs, one a
  Tesla T4 on Colab (`scripts/setup.sh`). Its tests
  (`CUDARC_CUDA_VERSION=13000 cargo test --features cpu,cuda,compile-nvrtc cuda`)
  skip without a device and NVRTC.
- **`sum.cu` and `dot.cu`**: with a workgroup count above 1 in z,
  workgroups that share x and y write the same `partial[wg]`. In bounds, a
  wrong result. Needs a GPU to test.
- **wgpu backend**: tested on an Intel iGPU (Mesa, Vulkan) only.
  - Windows' GPU timeout (TDR) is untested:
    [#14](https://github.com/superroket169/wilupgu/issues/14).
  - Recording a run takes about 0.1 ms on the HD 620:
    [#13](https://github.com/superroket169/wilupgu/issues/13).
  - Fixed binding model: every slot is a whole storage buffer at offset 0;
    no uniforms, textures, push constants or indirect dispatch, and the API
    blocks through `pollster`. Fine for compute kernels, listed for later.
  - No `Areable`: WebGPU forbids one buffer bound both read-only and
    writable in one dispatch, for the whole buffer, so tensors cut out of
    one buffer can't be an `Input` and an `Output` of the same run. No
    `Capturable`: wgpu can't record compute work for replay.
  - `total_memory_bytes` is 0: wgpu doesn't tell it.
- **Builtins are F32 only**, though `DataKind` has F16, BF16, Int8, Int4.
- **CPU builtins** copy the whole slot into a `Vec` and back on every call
  (`codes/native/common.rs`), single-threaded. Fine for a reference
  backend; slow.
- **Pipeline-overridable constants** (WGSL `override`): the `Shader` /
  pipeline API has no such concept.
- **Backend errors.** The contract's methods return `String`, which the
  error enum carries as one variant. Turn it into an enum once more than
  one backend exists. If backends' errors turn out very different, each
  backend could name its own error type in the contract instead; that is
  not expected to be needed. `upload_raw`, `download_raw`, `update_meta`,
  `synchronize` and `reserve` return nothing: a driver error there means the
  device is gone, and the backend panics with the driver's message.
- **`Areable::reserve`** returns no `Result`, so a backend out of memory
  can only panic.

## Parked

- **ROCm/HIP backend** (rocBLAS-based). Low priority: wgpu/Vulkan already
  covers AMD through RADV. Candidate crates: `cubecl-hip-sys`, `rocm-rs`.
- **`tool-blas`** (`tools/blas`), on a library-call step (see Plan steps):
  the matmul family as shaders whose code calls the vendor's BLAS (cuBLAS
  on CUDA, rocBLAS or hipBLAS on ROCm, maybe MPS on Metal), so the same
  shaders run on each of those backends. It runs on most backends, not
  all; elsewhere a node fails with `UnsupportedBinary`.
- **Owner-value backend tool** for raw backends (Vulkan through ash): the
  value a buffer carries so `execute_raw` can reject another device's
  buffer. `CpuBackend` has its own copy of it.
- **WASM/WebGPU browser demo**, a natural by-product of the wgpu backend.

## Strategy notes

1. **Test edges when writing a formula.** For every parameter, test t=0,
   t=limit and t=limit+1.
2. **Make periodic review a ritual.** An independent read-through every N
   commits or after each big refactor.
3. **Verify the panic line before theorizing.** Read which call a
   `file:line` actually belongs to before guessing a cause.
