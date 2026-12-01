//! Everything a `backends/*` implementation must provide, and the backend
//! tool `pool`. The [`safe`](crate::safe) layer is the only
//! caller of its `unsafe fn`s.

pub mod dtype;
/// Backend tool: keeps freed buffers for reuse.
pub mod pool;
/// What a shader is: its meta, tensor layout, `min_lens`, workgroup size and
/// code in each format.
pub mod shader;

use std::marker::PhantomData;

use crate::backend::dtype::DataKind;
use crate::backend::shader::{Shader, ShaderBinary, Signature, Workgroups};

/// A backend's handle to one block of device memory.
///
/// It has one owner: reading takes `&`, writing `&mut`. Dropping it frees
/// the block.
pub trait Buffer: Send + Sync + 'static {
    /// The real size of the memory block. It can be larger than the tensor
    /// stored in it; shaders take their bounds from the meta, not from this.
    fn size_bytes(&self) -> u64;

    /// Where the block starts, as the backend sees it: a device address on a
    /// GPU, a host pointer on the CPU. Tells whether a capture's buffers are
    /// still the same blocks.
    fn address(&self) -> u64;
}

/// One tensor slot's buffer, given to `execute_raw`: `Read` for an `Input`
/// slot, `Write` for `Output`, `InOut` and `Accumulate`.
pub enum Access<'a, Buf> {
    Read(&'a Buf),
    /// The slot is written, and may be read too.
    Write(&'a mut Buf),
}

/// One built dispatch, ready to run: a shader, its meta and its workgroup
/// count, in the backend's own form. It keeps the shader's signature; its
/// binary is the backend's to load and keep as it needs.
///
/// Made by `Dispatch::build_node`.
pub trait Node: Send + Sync + 'static {
    /// The largest workgroup count this backend accepts in one dimension.
    const MAX_WORKGROUPS_PER_DIM: u32 = u32::MAX;

    fn signature(&self) -> &'static Signature;
    fn workgroups(&self) -> Workgroups;

    /// Fails if any dimension of `wg` is over `MAX_WORKGROUPS_PER_DIM`.
    fn validate_workgroups(wg: Workgroups) -> Result<(), String> {
        if wg.dims().iter().all(|&d| d <= Self::MAX_WORKGROUPS_PER_DIM) {
            Ok(())
        } else {
            Err(format!(
                "workgroup count {wg:?} exceeds this backend's limit of {} per dimension",
                Self::MAX_WORKGROUPS_PER_DIM
            ))
        }
    }
}

/// What a backend can tell about one device before it is opened.
pub trait DeviceInfo: Clone + std::fmt::Debug + Send + Sync + 'static {
    /// A name for people to read, like the GPU's model name.
    fn label(&self) -> String;
    /// The device's whole memory, in bytes.
    fn total_memory_bytes(&self) -> u64;
    /// True if this device's shaders can read and write `kind`.
    fn supports_kind(&self, kind: DataKind) -> bool;
}

/// How a backend finds devices on this machine and opens them.
pub trait Topology: Sized + Send + Sync + 'static {
    /// What the backend knows about one of its devices before opening it.
    type Info: DeviceInfo;

    /// The backend's name, like `"cuda"`.
    const NAME: &'static str;

    /// Every device this backend can open on this machine.
    fn choosable_devices() -> Vec<Self::Info>;

    /// Opens the device `info` describes. Fails if it can't be opened.
    fn attach(info: Self::Info) -> Result<Self, String>;

    /// The `DeviceInfo` this device was opened from.
    fn info(&self) -> &Self::Info;
}

/// Offsets and lengths given to [`Storage`]'s methods are in bytes and are
/// multiples of this, which every backend can copy at (wgpu's rule).
pub const COPY_ALIGN: u64 = 4;

/// The memory side of a device.
///
/// Uploads, downloads, copies, clears and dispatches run in the order they
/// are called, so an upload between two runs needs no `synchronize`. This
/// holds for one stream per device.
pub trait Storage: Send + Sync + 'static {
    type Buffer: Buffer;

    /// A new buffer of at least `bytes` bytes. Its contents are unspecified.
    /// `bytes` may be 0, for an empty tensor: the buffer is still a valid
    /// one to bind, upload to and download from, so a backend whose driver
    /// refuses 0 bytes rounds up.
    fn alloc_raw(&self, bytes: u64) -> Result<Self::Buffer, String>;

    /// Writes `data` to `buf`, starting `offset` bytes in.
    ///
    /// # Safety
    /// - `offset` and `data.len()` are multiples of [`COPY_ALIGN`].
    /// - `offset + data.len()` isn't over `buf.size_bytes()`.
    unsafe fn upload_raw(&self, buf: &mut Self::Buffer, offset: u64, data: &[u8]);

    /// Reads `bytes` bytes of `buf`, starting `offset` bytes in, back to the
    /// host. Blocks until the device work queued before it is done.
    ///
    /// # Safety
    /// - `offset` and `bytes` are multiples of [`COPY_ALIGN`].
    /// - `offset + bytes` isn't over `buf.size_bytes()`.
    unsafe fn download_raw(&self, buf: &Self::Buffer, offset: u64, bytes: u64) -> Vec<u8>;

    /// Queues a copy of `bytes` bytes from `src`, starting `src_offset` bytes
    /// in, to `dst`, starting `dst_offset` bytes in, on the device. Doesn't
    /// wait for it to finish.
    ///
    /// Fails if either buffer belongs to another device.
    ///
    /// # Safety
    /// - The offsets and `bytes` are multiples of [`COPY_ALIGN`].
    /// - Both ranges are inside their buffer.
    /// - Both buffers live, and the host doesn't touch them, until
    ///   `synchronize` returns.
    unsafe fn copy_raw(
        &self,
        src: &Self::Buffer,
        src_offset: u64,
        dst: &mut Self::Buffer,
        dst_offset: u64,
        bytes: u64,
    ) -> Result<(), String>;

    /// Queues filling the whole of `buf` with zero bytes. Doesn't wait for it
    /// to finish.
    ///
    /// Fails if `buf` belongs to another device.
    ///
    /// # Safety
    /// `buf` lives, and the host doesn't touch it, until `synchronize` returns.
    unsafe fn clear_raw(&self, buf: &mut Self::Buffer) -> Result<(), String>;
}

/// The compute side of a device: builds nodes and runs them.
pub trait Dispatch: Storage {
    type Node: Node;

    /// True if this backend runs `binary`'s form. Only shaders with such a
    /// binary run on it.
    ///
    /// For a binary that [`ShaderBinary::is_checked`] calls checked, every
    /// access the code makes past its buffers must stay defined (bounded,
    /// or a panic): safe code builds such shaders with any code.
    fn accepts(binary: &ShaderBinary) -> bool;

    /// Builds one node from `shader`, whose binary this backend accepts.
    /// `meta` is the words for slot 0; the backend makes the meta buffer and
    /// owns it. Fails if the device can't load the binary.
    fn build_node(
        &self,
        shader: &Shader,
        meta: &[u32],
        workgroups: Workgroups,
    ) -> Result<Self::Node, String>;

    /// Writes new words into a node's meta buffer. Called before a run, for
    /// nodes with per-run meta fields. It must be ordered before that run's
    /// dispatches, runs queued before it must still see the old words, and
    /// it must not change the meta buffer's address.
    fn update_meta(&self, node: &mut Self::Node, meta: &[u32]);

    /// Queues `node` to run with `bindings`. Doesn't wait for it to finish.
    ///
    /// Fails if a binding's buffer belongs to another device.
    ///
    /// # Safety
    /// - `bindings` are in slot order (index 0 is slot 1), one for each entry
    ///   of the shader's layout.
    /// - An `Input` slot gets `Read`; every other slot gets `Write`.
    /// - Each buffer holds the kind its slot declares, and this device
    ///   supports that kind.
    /// - Each buffer holds at least the elements the shader's `min_lens`
    ///   gives for the node's meta and workgroup count.
    /// - Every buffer lives, and the host doesn't touch it, until
    ///   `synchronize` returns.
    unsafe fn execute_raw(
        &self,
        node: &Self::Node,
        bindings: &mut [Access<'_, Self::Buffer>],
    ) -> Result<(), String>;

    /// Blocks until all queued work on this device is done.
    fn synchronize(&self);

    /// True if this device can copy straight to `other`, without going
    /// through the host. Both must be devices of the same backend.
    fn supports_p2p(&self, other: &Self) -> bool {
        let _ = other;
        false
    }
}

/// A complete backend. Every `Dispatch` is one; code that takes a backend
/// asks for this.
pub trait Backend: Dispatch {}
impl<T: Dispatch> Backend for T {}

/// A backend that can record `execute_raw` calls once and replay them later
/// as one submission, like CUDA graphs.
pub trait Capturable: Dispatch {
    /// One recording. The caller owns it until `release_capture`.
    type Capture: Send + Sync + 'static;

    /// Starts recording. Until `end_capture`, `execute_raw` calls on this
    /// device are recorded instead of run.
    ///
    /// Panics if this device is already recording.
    ///
    /// # Safety
    /// While a recording is open, every `execute_raw` on this device belongs
    /// to the caller's recording, which checks each call again before a
    /// replay. The safe layer is the only caller that keeps this.
    unsafe fn begin_capture(&self);

    /// Stops recording and returns what was recorded. Fails if this device
    /// isn't recording.
    ///
    /// # Safety
    /// Ends only a recording the caller began with `begin_capture`.
    unsafe fn end_capture(&self) -> Result<Self::Capture, String>;

    /// Queues the recorded calls to run again, in order. Doesn't wait for
    /// them to finish. Each node runs with its current meta, so an
    /// `update_meta` between replays reaches the next one.
    ///
    /// # Safety
    /// - Every `execute_raw` safety rule holds for each recorded call.
    /// - Every recorded buffer and node is the one recorded, not another one
    ///   at its address, and still lives; the host doesn't touch the buffers
    ///   until `synchronize` returns. Either may have moved since the
    ///   recording, so a capture never depends on a buffer's or node's own
    ///   address, only on the memory it points to.
    unsafe fn replay(&self, capture: &Self::Capture) -> Result<(), String>;

    /// Frees what the backend holds for `capture`.
    fn release_capture(&self, capture: Self::Capture);
}

/// One large block of device memory, reserved up front. Tensors are then
/// cut out of it instead of being allocated one by one.
pub trait Area: Send + Sync + 'static {
    /// The whole area's size, in bytes.
    fn size_bytes(&self) -> u64;

    /// Bytes not yet cut out.
    fn remaining_bytes(&self) -> u64;
}

/// A backend that can reserve `Area`s.
pub trait Areable: Storage {
    type Area: Area;

    /// Reserves an area of at least `total_bytes` bytes.
    fn reserve(&self, total_bytes: u64) -> Self::Area;

    /// Gives the whole area back to the device.
    fn release(&self, area: Self::Area);

    /// Cuts a buffer of at least `bytes` bytes out of `area`. Fails if `area`
    /// has no room left, or belongs to another device. The buffer borrows
    /// `area`, so `release` can't run while it lives.
    fn carve<'a>(
        &self,
        area: &'a Self::Area,
        bytes: u64,
    ) -> Result<Carved<'a, Self::Buffer>, String>;
}

/// A buffer cut out of an `Area`. It can't outlive the area: outside this
/// crate its buffer is reached only as `&Buf`, so it can't be moved out,
/// not even by `mem::swap` or `mem::replace` through a `&mut Buf`.
///
/// ```
/// # use wilupgu::backend::Areable;
/// # use wilupgu::backends::CpuBackend;
/// # use wilupgu::prelude::*;
/// # fn main() -> Result<(), Error> {
/// let dev = ComputeDevice::<CpuBackend>::first()?;
/// let raw = dev.raw();
/// let area = raw.reserve(64);
/// let carved = raw.carve(&area, 16).map_err(Error::Backend)?;
/// let _ = carved.buffer();
/// drop(carved);
/// raw.release(area);
/// # Ok(())
/// # }
/// ```
///
/// Swapping another buffer in would let the carved one outlive the area.
///
/// ```compile_fail,E0624
/// # use wilupgu::backend::{Areable, Storage};
/// # use wilupgu::backends::CpuBackend;
/// # use wilupgu::prelude::*;
/// # fn main() -> Result<(), Error> {
/// let dev = ComputeDevice::<CpuBackend>::first()?;
/// let raw = dev.raw();
/// let area = raw.reserve(64);
/// let mut carved = raw.carve(&area, 16).map_err(Error::Backend)?;
/// let mut other = raw.alloc_raw(4).map_err(Error::Backend)?;
/// std::mem::swap(carved.buffer_mut(), &mut other);
/// # Ok(())
/// # }
/// ```
pub struct Carved<'a, Buf> {
    buf: Buf,
    _area: PhantomData<&'a ()>,
}

impl<Buf: Buffer> Carved<'_, Buf> {
    /// Wraps a buffer the backend cut out of an area.
    pub fn new(buf: Buf) -> Self {
        Self {
            buf,
            _area: PhantomData,
        }
    }

    pub fn buffer(&self) -> &Buf {
        &self.buf
    }

    // Only for the safe layer, which never moves the buffer out.
    pub(crate) fn buffer_mut(&mut self) -> &mut Buf {
        &mut self.buf
    }
}

#[cfg(test)]
#[path = "../tests/backend.rs"]
pub(crate) mod tests;
