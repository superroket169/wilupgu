use wilupgu::backends::CpuBackend;
use wilupgu::prelude::*;
use wilupgu::safe::{Event, Events, Trace};
use wilupgu::tools::builtins::ADD;

// What a device did, kept in its trace: here a loop of runs on tensors
// already on the device, which should move no data and wait only once.
fn traced<B: Backend + Topology>() -> Result<(), Error> {
    let config = DeviceConfig {
        trace: Trace::Events(Events::new(64)),
        ..DeviceConfig::default()
    };
    let info = B::choosable_devices()
        .into_iter()
        .next()
        .ok_or(Error::NoDevice { backend: B::NAME })?;
    let dev = ComputeDevice::new(B::attach(info).map_err(Error::Backend)?, config);

    let n = 4;
    let mut x = dev.tensor_from(&F32::wrap(vec![0.0; n as usize]))?;
    let mut y = dev.tensor_from(&F32::wrap(vec![1.0; n as usize]))?;
    let shader = ADD.shader_for::<B>()?;
    let mut add = dev.node(
        &shader,
        &[MetaValue::Uint(n)],
        Workgroups::cover(n, &shader),
    )?;

    // The two uploads so far; `take_trace` empties the trace for what follows.
    println!("setup: {:?}", dev.take_trace());

    dev.scope(|s| {
        let (x, y, add) = (s.bind(&mut x)?, s.bind(&mut y)?, s.bind_node(&mut add)?);
        (0..10).try_for_each(|_| s.execute(add, &[Arg::Write(x), Arg::Read(y)]))
    })?;
    let Trace::Events(events) = dev.take_trace() else {
        unreachable!("an events trace stays one")
    };
    for event in events.events() {
        println!("{event:?}");
    }
    // Ten runs, then the one wait at the scope's end: no upload, download or
    // other wait in between.
    let mut expected = vec![Event::Run { shader: "add" }; 10];
    expected.push(Event::Sync);
    assert!(events.events().iter().eq(&expected));

    assert_eq!(x.download_vec::<F32>()?, vec![10.0; n as usize]);
    Ok(())
}

fn main() -> Result<(), Error> {
    traced::<CpuBackend>()?;
    #[cfg(feature = "wgpu")]
    traced::<wilupgu::backends::WgpuBackend>()?;
    Ok(())
}
