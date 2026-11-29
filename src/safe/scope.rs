use std::cell::RefCell;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::PoisonError;

use crate::backend::dtype::HostData;
use crate::backend::{Access, Backend, Capturable, Topology};
use crate::error::Error;

use super::{copy_ranges, rules, ComputeDevice, Event, MetaValue, Node, Tensor};

/// Invariant in 'scope, so a slot of one scope can't be given to another.
type Brand<'scope> = PhantomData<fn(&'scope ()) -> &'scope ()>;

// Every scope gets its own value, so a device knows which one is capturing.
static NEXT_SCOPE: AtomicU64 = AtomicU64::new(0);

/// GPU work on one device, made by [`ComputeDevice::scope`]. Buffers and nodes
/// are bound to it once, then named by their slots in as many runs as needed.
///
/// 'env is what the closure borrows from outside, 'd the device. They are
/// apart so a [`Recording`] borrows only the device, not the buffers.
///
/// # Compile-time guarantees
///
/// What the borrow checker accepts: a buffer made before the scope, reached
/// inside it only through its slot, and a recording dropped before its
/// device. Each block after this one changes one thing and doesn't compile.
/// (That the host can't touch a bound buffer is shown in the crate docs.)
///
/// ```
/// # use wilupgu::backends::CpuBackend;
/// # use wilupgu::prelude::*;
/// # fn main() -> Result<(), Error> {
/// let dev = ComputeDevice::<CpuBackend>::first()?;
/// let mut x = dev.alloc(DataKind::F32, 4)?;
/// let recording = dev.scope(|s| {
///     let slot = s.bind(&mut x)?;
///     let _ = s.download(slot);
///     s.capture(|| Ok(()))
/// })?;
/// drop(recording);
/// # Ok(())
/// # }
/// ```
///
/// A buffer made inside the scope can't be bound: it would be freed while
/// the device may still use it.
///
/// ```compile_fail,E0597
/// # use wilupgu::backends::CpuBackend;
/// # use wilupgu::prelude::*;
/// # fn main() -> Result<(), Error> {
/// # let dev = ComputeDevice::<CpuBackend>::first()?;
/// dev.scope(|s| {
///     let mut y = dev.alloc(DataKind::F32, 4)?;
///     s.bind(&mut y)?; // `y` does not live long enough
///     Ok::<(), Error>(())
/// })?;
/// # Ok(())
/// # }
/// ```
///
/// A slot can't leave its scope.
///
/// ```compile_fail
/// # use wilupgu::backends::CpuBackend;
/// # use wilupgu::prelude::*;
/// # fn main() -> Result<(), Error> {
/// # let dev = ComputeDevice::<CpuBackend>::first()?;
/// # let mut x = dev.alloc(DataKind::F32, 4)?;
/// let slot = dev.scope(|s| s.bind(&mut x))?; // lifetime may not live long enough
/// # Ok(())
/// # }
/// ```
///
/// A slot can't be given to another scope, nested or not.
///
/// ```compile_fail,E0521
/// # use wilupgu::backends::CpuBackend;
/// # use wilupgu::prelude::*;
/// # fn main() -> Result<(), Error> {
/// # let dev = ComputeDevice::<CpuBackend>::first()?;
/// # let mut x = dev.alloc(DataKind::F32, 4)?;
/// dev.scope(|s| {
///     let slot = s.bind(&mut x)?;
///     dev.scope(|s2| {
///         let _ = s2.download(slot); // borrowed data escapes outside of closure
///     });
///     Ok::<(), Error>(())
/// })?;
/// # Ok(())
/// # }
/// ```
///
/// A recording can't outlive its device.
///
/// ```compile_fail,E0597
/// # use wilupgu::backends::CpuBackend;
/// # use wilupgu::prelude::*;
/// # fn main() -> Result<(), Error> {
/// let recording = {
///     let dev = ComputeDevice::<CpuBackend>::first()?;
///     dev.scope(|s| s.capture(|| Ok(())))? // `dev` does not live long enough
/// };
/// drop(recording);
/// # Ok(())
/// # }
/// ```
pub struct Scope<'scope, 'env: 'scope, 'd: 'env, B: Backend + Topology> {
    dev: &'d ComputeDevice<B>,
    /// What `ComputeDevice::capturing` holds while this scope captures.
    id: u64,
    /// Each pointer comes from a `&'scope mut` given to `bind`/`bind_node`,
    /// so it stays valid and unaliased until the scope ends.
    bufs: RefCell<Vec<*mut Tensor<'d, B>>>,
    nodes: RefCell<Vec<*mut Node<'d, B>>>,
    /// `Some` while `capture` runs: what each `execute` queued, by id.
    recording: RefCell<Option<Vec<RecordedCall>>>,
    _brand: Brand<'scope>,
    _env: PhantomData<&'env mut &'env ()>,
}

/// A buffer bound to a scope, by [`Scope::bind`]. It can't leave the scope
/// or be given to another one.
#[derive(Clone, Copy)]
pub struct TensorSlot<'scope> {
    index: usize,
    _brand: Brand<'scope>,
}

/// A node bound to a scope, by [`Scope::bind_node`]. It can't leave the scope
/// or be given to another one.
#[derive(Clone, Copy)]
pub struct NodeSlot<'scope> {
    index: usize,
    _brand: Brand<'scope>,
}

/// One tensor slot's buffer in [`Scope::execute`].
#[derive(Clone, Copy)]
pub enum Arg<'scope> {
    /// For an `Input` slot.
    Read(TensorSlot<'scope>),
    /// For an `Output`, `InOut` or `Accumulate` slot.
    Write(TensorSlot<'scope>),
}

impl<'scope> Arg<'scope> {
    fn slot(self) -> TensorSlot<'scope> {
        match self {
            Arg::Read(slot) | Arg::Write(slot) => slot,
        }
    }
}

impl<B: Backend + Topology> ComputeDevice<B> {
    /// Runs `f` with a new [`Scope`] on this device, then waits for the device:
    /// on return and on panic, so every buffer and node bound in it stays
    /// alive and untouched by the host while the device uses it. Buffers and
    /// nodes are made before the scope, since a bound one has to outlive it.
    pub fn scope<'d, 'env, R>(
        &'d self,
        f: impl for<'scope> FnOnce(&'scope Scope<'scope, 'env, 'd, B>) -> R,
    ) -> R
    where
        'd: 'env,
    {
        // Declared before `scope`, so it drops after it: on return and on panic.
        let _sync = SyncOnDrop(self);
        let scope = Scope {
            dev: self,
            id: NEXT_SCOPE.fetch_add(1, Ordering::Relaxed),
            bufs: RefCell::new(Vec::new()),
            nodes: RefCell::new(Vec::new()),
            recording: RefCell::new(None),
            _brand: PhantomData,
            _env: PhantomData,
        };
        f(&scope)
    }
}

impl<'scope, 'env, 'd, B: Backend + Topology> Scope<'scope, 'env, 'd, B> {
    /// Binds `buf` until the scope ends. Fails if it belongs to another device.
    pub fn bind<'b>(&self, buf: &'scope mut Tensor<'b, B>) -> Result<TensorSlot<'scope>, Error> {
        rules::same_device(self.dev, buf.dev, "tensor")?;
        let mut bufs = self.bufs.borrow_mut();
        bufs.push((buf as *mut Tensor<'b, B>).cast());

        Ok(TensorSlot {
            index: bufs.len() - 1,
            _brand: PhantomData,
        })
    }

    /// Binds `node` until the scope ends. Fails if it belongs to another device.
    pub fn bind_node<'b>(&self, node: &'scope mut Node<'b, B>) -> Result<NodeSlot<'scope>, Error> {
        rules::same_device(self.dev, node.dev, "node")?;
        let mut nodes = self.nodes.borrow_mut();
        nodes.push((node as *mut Node<'b, B>).cast());

        Ok(NodeSlot {
            index: nodes.len() - 1,
            _brand: PhantomData,
        })
    }

    /// [`Tensor::upload`] on a bound buffer. It lands before the runs queued after it.
    pub fn upload(&self, slot: TensorSlot<'scope>, data: &HostData) -> Result<(), Error> {
        let buf = self.bufs.borrow()[slot.index];
        // SAFETY: see `bufs`; no other reference to this buffer lives during the call.
        unsafe { &mut *buf }.upload(data)
    }

    /// [`Tensor::download`] on a bound buffer: waits for the runs queued before it.
    pub fn download(&self, slot: TensorSlot<'scope>) -> HostData {
        let buf = self.bufs.borrow()[slot.index];
        // SAFETY: see `bufs`.
        unsafe { &*buf }.download()
    }

    /// [`Tensor::copy_into`] between two bound tensors, without waiting: it
    /// lands before the runs queued after it. Not recorded by a capture; it
    /// happens right away. Also fails if `src` and `dst` are the same tensor.
    pub fn copy(
        &self,
        src: TensorSlot<'scope>,
        src_offset: usize,
        dst: TensorSlot<'scope>,
        dst_offset: usize,
        len: usize,
    ) -> Result<(), Error> {
        if src.index == dst.index {
            return Err(Error::SameTensor);
        }
        let bufs = self.bufs.borrow();
        // SAFETY: see `bufs`; the two slots are different tensors, so the `&`
        // and the `&mut` don't alias.
        let (from_ptr, to_ptr) = (bufs[src.index], bufs[dst.index]);
        let (from_tensor, to_tensor) = unsafe { (&*from_ptr, &mut *to_ptr) };
        let (from, to) = copy_ranges(from_tensor, src_offset, to_tensor, dst_offset, len)?;

        // SAFETY: `copy_ranges` checked both ranges; both tensors are bound
        // until the scope ends, and `SyncOnDrop` synchronizes before that.
        unsafe {
            self.dev.raw.copy_raw(
                from_tensor.raw(),
                from.start,
                to_tensor.raw_mut(),
                to.start,
                to.bytes,
            )
        }
        .map_err(Error::Backend)?;
        self.dev.note(&[Event::Copy { bytes: to.bytes }]);
        Ok(())
    }

    /// [`Node::update_meta`] on a bound node; the runs queued after it use it.
    pub fn update_meta(&self, slot: NodeSlot<'scope>, meta: &[MetaValue]) -> Result<(), Error> {
        let node = self.nodes.borrow()[slot.index];
        // SAFETY: see `nodes`; no other reference to this node lives during the call.
        unsafe { &mut *node }.update_meta(meta)
    }

    /// Queues `node` to run on `args`, one per tensor slot in slot order.
    /// Doesn't wait for it to finish.
    ///
    /// Fails, before anything reaches the device, if the slot count is wrong,
    /// an `Input` slot doesn't get [`Arg::Read`] or another slot
    /// [`Arg::Write`], a buffer's kind isn't its slot's, a buffer is shorter
    /// than the shader's `min_lens` for the node's meta, or a written buffer is
    /// in another slot too, or if another scope is capturing on the device.
    pub fn execute(&self, node: NodeSlot<'scope>, args: &[Arg<'scope>]) -> Result<(), Error> {
        // Held until `execute_raw` returns, so no capture of another scope
        // starts between this check and the run.
        let capturing = self
            .dev
            .capturing
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        if capturing.is_some_and(|id| id != self.id) {
            return Err(Error::CapturedElsewhere);
        }
        // SAFETY: see `nodes`.
        let node = unsafe { &*self.nodes.borrow()[node.index] };
        self.check(node, args)?;
        let bufs = self.bufs.borrow();

        let recorded = self.recording.borrow().is_some().then(|| RecordedCall {
            node: node.id,
            node_address: std::ptr::from_ref(node) as usize,
            args: args
                .iter()
                // SAFETY: see `bufs`.
                .map(|arg| {
                    let id = unsafe { &*bufs[arg.slot().index] }.id;
                    match arg {
                        Arg::Read(_) => RecordedArg::Read(id),
                        Arg::Write(_) => RecordedArg::Write(id),
                    }
                })
                .collect(),
        });

        // SAFETY (each pointer): see `bufs`. A written buffer is in no other
        // slot (`check`), so its `&mut` is unique.
        let mut access: Vec<Access<'_, B::Buffer>> = args
            .iter()
            .map(|arg| match arg {
                Arg::Read(slot) => Access::Read(unsafe { &*bufs[slot.index] }.raw()),
                Arg::Write(slot) => {
                    let buf = bufs[slot.index];
                    Access::Write(unsafe { &mut *buf }.raw_mut())
                }
            })
            .collect();

        // SAFETY:
        // - slot count, order, roles and kinds are checked by `check`;
        //   `ComputeDevice::node` checked that the device supports every kind in the layout.
        // - every buffer holds at least the shader's `min_lens` for the node's meta
        //   (`check`); the shader's code stays within them (docs/SHADERS.md).
        // - buffers and node are borrowed until the scope ends, and `SyncOnDrop`
        //   synchronizes before that, so they live and the host can't touch them.
        unsafe { self.dev.raw.execute_raw(&node.raw, &mut access) }.map_err(Error::Backend)?;

        // `recorded` is `Some` while capturing: then nothing ran.
        match recorded {
            Some(call) => {
                if let Some(calls) = self.recording.borrow_mut().as_mut() {
                    calls.push(call);
                }
            }
            None => self.dev.note(&[Event::Run {
                shader: node.signature().name,
            }]),
        }
        Ok(())
    }

    // `execute`'s checks, made again for every call a replay runs.
    fn check(&self, node: &Node<'d, B>, args: &[Arg<'scope>]) -> Result<(), Error> {
        let bufs = self.bufs.borrow();
        let shader = node.signature();
        // SAFETY: see `bufs`.
        let tensors: Vec<&Tensor<'d, B>> = args
            .iter()
            .map(|arg| unsafe { &*bufs[arg.slot().index] })
            .collect();

        rules::slot_kinds(shader, tensors.iter().map(|t| t.kind))?;
        for (slot, (arg, role)) in args.iter().zip(shader.layout).enumerate() {
            rules::slot_access(shader, slot, role, matches!(arg, Arg::Write(_)))?;
            rules::long_enough(shader, slot, node.lens[slot], tensors[slot].len)?;
        }
        let indices: Vec<usize> = args.iter().map(|arg| arg.slot().index).collect();
        rules::not_aliased(shader, &indices)
    }
}

// Not a `Drop` on `Scope` itself: the closure borrows `Scope` for its own
// invariant 'scope, and a `Drop` there would make that borrow outlive it.
struct SyncOnDrop<'env, B: Backend + Topology>(&'env ComputeDevice<B>);

impl<B: Backend + Topology> Drop for SyncOnDrop<'_, B> {
    // Runs on panic too, so borrowed buffers are never released while the device uses them.
    fn drop(&mut self) {
        self.0.raw.synchronize();
        self.0.note(&[Event::Sync]);
    }
}

/// One `execute` queued during `capture`: the node and each slot's tensor, by id.
struct RecordedCall {
    node: u64,
    /// TODO: drop once `CpuCapture` no longer keeps a pointer to the node;
    /// until then a node that moved since the recording isn't taken.
    node_address: usize,
    args: Vec<RecordedArg>,
}

enum RecordedArg {
    Read(u64),
    Write(u64),
}

/// Runs recorded by [`Scope::capture`], to run again with [`Scope::replay`].
/// It borrows only the device; dropping it frees what the device holds for it.
pub struct Recording<'d, B: Backend + Topology + Capturable> {
    // `Some` until `Drop` releases it.
    raw: Option<B::Capture>,
    calls: Vec<RecordedCall>,
    dev: &'d ComputeDevice<B>,
}

impl<B: Backend + Topology + Capturable> Drop for Recording<'_, B> {
    fn drop(&mut self) {
        if let Some(raw) = self.raw.take() {
            self.dev.raw.release_capture(raw);
        }
    }
}

impl<B: Backend + Topology> ComputeDevice<B> {
    // Frees the device for other scopes' runs and captures, after `end_capture`.
    fn end_capturing(&self) {
        *self
            .capturing
            .write()
            .unwrap_or_else(PoisonError::into_inner) = None;
    }
}

/// Ends a capture that `f` left by panicking, so the device doesn't stay recording.
struct EndCaptureOnDrop<'a, B: Backend + Topology + Capturable> {
    dev: &'a ComputeDevice<B>,
    recording: &'a RefCell<Option<Vec<RecordedCall>>>,
    armed: bool,
}

impl<B: Backend + Topology + Capturable> Drop for EndCaptureOnDrop<'_, B> {
    fn drop(&mut self) {
        if self.armed {
            self.recording.borrow_mut().take();
            if let Ok(raw) = self.dev.raw.end_capture() {
                self.dev.raw.release_capture(raw);
            }
            self.dev.end_capturing();
        }
    }
}

impl<'scope, 'env, 'd, B: Backend + Topology + Capturable> Scope<'scope, 'env, 'd, B> {
    /// Records the [`Scope::execute`]s that `f` makes instead of running them;
    /// each one is checked as usual. Uploads and downloads inside `f` aren't
    /// recorded: they happen right away.
    ///
    /// Fails if this scope is already capturing, if another scope is capturing
    /// on the device ([`Error::CapturedElsewhere`]; until this capture ends,
    /// so do runs of other scopes), or if `f` fails; then nothing is kept,
    /// also when `f` panics.
    pub fn capture(
        &self,
        f: impl FnOnce() -> Result<(), Error>,
    ) -> Result<Recording<'d, B>, Error> {
        if self.recording.borrow().is_some() {
            return Err(Error::AlreadyCapturing);
        }
        {
            let mut capturing = self
                .dev
                .capturing
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            if capturing.is_some() {
                return Err(Error::CapturedElsewhere);
            }
            // After `begin_capture`, which panics if the backend is already
            // recording, so a panic there leaves the device free.
            self.dev.raw.begin_capture();
            *capturing = Some(self.id);
        }
        *self.recording.borrow_mut() = Some(Vec::new());
        let mut guard = EndCaptureOnDrop {
            dev: self.dev,
            recording: &self.recording,
            armed: true,
        };
        let result = f();
        guard.armed = false;

        let calls = self
            .recording
            .borrow_mut()
            .take()
            .expect("set above, only taken here or on panic");

        // Ended before the device is free again, so no run of another scope
        // reaches this recording.
        let raw = self.dev.raw.end_capture();
        self.dev.end_capturing();
        let recording = Recording {
            raw: Some(raw.map_err(Error::Backend)?),
            calls,
            dev: self.dev,
        };
        // On `Err`, dropping `recording` releases what was recorded.
        result.map(|()| recording)
    }

    /// Queues the recorded runs again, in order, each node with its current
    /// meta. Doesn't wait for them to finish.
    ///
    /// Every recorded buffer and node must be bound in this scope, in any
    /// order. A tensor or node put in place of a recorded one (`replace`, or
    /// a new one at the same address) counts as another; so, for now, does a
    /// node that has moved since the recording.
    /// Every run's checks are made again first, so a fail leaves the buffers
    /// untouched. Also fails for another device's recording, or inside
    /// [`Scope::capture`].
    pub fn replay(&self, recording: &Recording<'_, B>) -> Result<(), Error> {
        rules::same_device(self.dev, recording.dev, "recording")?;
        if self.recording.borrow().is_some() {
            return Err(Error::ReplayWhileCapturing);
        }

        for call in &recording.calls {
            let index = self
                .nodes
                .borrow()
                .iter()
                // SAFETY: see `nodes`.
                .position(|&node| {
                    unsafe { &*node }.id == call.node && node as usize == call.node_address
                })
                .ok_or(Error::NotBound { what: "node" })?;

            // SAFETY: see `nodes`.
            let node = unsafe { &*self.nodes.borrow()[index] };
            let args = call
                .args
                .iter()
                .map(|arg| {
                    let (id, write) = match *arg {
                        RecordedArg::Read(id) => (id, false),
                        RecordedArg::Write(id) => (id, true),
                    };
                    let index = self
                        .bufs
                        .borrow()
                        .iter()
                        // SAFETY: see `bufs`.
                        .position(|&buf| unsafe { &*buf }.id == id)
                        .ok_or(Error::NotBound { what: "tensor" })?;
                    let slot = TensorSlot {
                        index,
                        _brand: PhantomData,
                    };

                    Ok(if write {
                        Arg::Write(slot)
                    } else {
                        Arg::Read(slot)
                    })
                })
                .collect::<Result<Vec<_>, Error>>()?;
            self.check(node, &args)?;
        }

        // SAFETY: every recorded call passed `check` again against the very
        // buffers and nodes it recorded (by id), bound in this scope; so they
        // live, and stay untouched by the host until `SyncOnDrop`. A buffer
        // keeps its address for its whole life, and a node hasn't moved (its
        // address is checked too).
        unsafe {
            self.dev
                .raw
                .replay(recording.raw.as_ref().expect("only taken in drop"))
        }
        .map_err(Error::Backend)?;
        self.dev.note(&[Event::Replay]);
        Ok(())
    }
}
