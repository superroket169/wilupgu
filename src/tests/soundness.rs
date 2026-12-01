//! Tests that try to break the assumptions behind the safe layer's
//! `// SAFETY:` notes: identity by address, moves and swaps, `mem::forget`,
//! re-entrance, other threads, and panics. CI runs this file under Miri with
//! many seeds (thread schedules and allocator choices):
//! `SEEDS=16 scripts/miri.sh soundness::`.

use super::*;

// A run made during `capture` from another scope, nested or on another
// thread, would reach the backend's recording without the safe one's checks.
#[test]
fn capture_rejects_runs_from_another_scope() {
    let dev = device(0);
    let mut x = f32s(&dev, &[1.0]);
    let mut node = scale_node(&dev, 1, 2.0);

    let mut nested = Ok(());
    dev.scope(|s| {
        s.capture(|| {
            nested = dev.scope(|s2| {
                let (x, n) = (s2.bind(&mut x)?, s2.bind_node(&mut node)?);
                s2.execute(n, &[Arg::Write(x)])
            });
            Ok(())
        })
    })
    .unwrap();
    assert_eq!(
        nested,
        Err(Error::CapturedElsewhere),
        "a nested scope's run"
    );

    let mut threaded = Ok(());
    dev.scope(|s| {
        s.capture(|| {
            std::thread::scope(|t| {
                threaded = t
                    .spawn(|| {
                        dev.scope(|s2| {
                            let (x, n) = (s2.bind(&mut x)?, s2.bind_node(&mut node)?);
                            s2.execute(n, &[Arg::Write(x)])
                        })
                    })
                    .join()
                    .unwrap();
            });
            Ok(())
        })
    })
    .unwrap();
    assert_eq!(
        threaded,
        Err(Error::CapturedElsewhere),
        "another thread's run"
    );
}

// The backend records for the whole device, so two scopes can't capture at
// once; once a capture ends, other scopes run and capture again.
#[test]
fn one_scope_captures_at_a_time() {
    let dev = device(0);
    let mut x = f32s(&dev, &[1.0]);
    let mut node = scale_node(&dev, 1, 2.0);

    let mut inner = None;
    dev.scope(|s| {
        s.capture(|| {
            inner = Some(dev.scope(|s2| s2.capture(|| Ok(())).map(drop)));
            Ok(())
        })
    })
    .unwrap();
    assert_eq!(inner, Some(Err(Error::CapturedElsewhere)));

    let after = dev.scope(|s| {
        let (x, n) = (s.bind(&mut x)?, s.bind_node(&mut node)?);
        s.execute(n, &[Arg::Write(x)])?;
        s.capture(|| s.execute(n, &[Arg::Write(x)])).map(drop)
    });
    assert_eq!(after, Ok(()));
    assert_eq!(F32::unwrap(x.download()), Some(vec![2.0]));
}

// A buffer freed after the recording can come back at the same address as
// another tensor, possibly shorter than the recorded one.
#[test]
fn replay_rejects_another_tensor_at_a_recorded_address() {
    let dev = device(1024);
    let mut node = scale_node(&dev, 1, 2.0);
    let (rec, address) = {
        let mut x = f32s(&dev, &[1.0]);
        let address = x.raw().address();
        let rec = dev
            .scope(|s| {
                let (x, n) = (s.bind(&mut x)?, s.bind_node(&mut node)?);
                s.capture(|| s.execute(n, &[Arg::Write(x)]))
            })
            .unwrap();
        (rec, address)
    };

    // the pool gives the freed buffer to the next tensor of its kind and length
    let mut y = f32s(&dev, &[1.0]);
    assert_eq!(
        y.raw().address(),
        address,
        "the pool didn't reuse the buffer"
    );
    let replayed = dev.scope(|s| {
        s.bind(&mut y)?;
        s.bind_node(&mut node)?;
        s.replay(&rec)
    });
    assert!(replayed.is_err());
    assert_eq!(F32::unwrap(y.download()), Some(vec![1.0]), "no replay ran");
}

// A replaced node stays at the same address, but a backend's recording may
// still hold the old one (a CUDA graph keeps its kernel and meta buffer).
#[test]
fn replay_rejects_a_node_replaced_in_place() {
    let dev = device(0);
    let mut x = f32s(&dev, &[1.0]);
    let mut node = scale_node(&dev, 1, 2.0);
    let rec = dev
        .scope(|s| {
            let (x, n) = (s.bind(&mut x)?, s.bind_node(&mut node)?);
            s.capture(|| s.execute(n, &[Arg::Write(x)]))
        })
        .unwrap();

    let _old = node
        .replace(scale_node(&dev, 1, 3.0))
        .map_err(|(_, e)| e)
        .unwrap();
    let replayed = dev.scope(|s| {
        s.bind(&mut x)?;
        s.bind_node(&mut node)?;
        s.replay(&rec)
    });
    assert!(replayed.is_err());
    assert_eq!(F32::unwrap(x.download()), Some(vec![1.0]), "no replay ran");
}

// `mem::swap` moves each tensor's id with its buffer, so a replay follows
// the recorded buffer to whichever variable now holds it.
#[test]
fn swapped_tensors_take_their_ids_along() {
    let dev = device(0);
    let mut x = f32s(&dev, &[1.0]);
    let mut z = f32s(&dev, &[5.0]);
    let mut node = scale_node(&dev, 1, 2.0);
    let rec = dev
        .scope(|s| {
            let (x, n) = (s.bind(&mut x)?, s.bind_node(&mut node)?);
            s.capture(|| s.execute(n, &[Arg::Write(x)]))
        })
        .unwrap();

    std::mem::swap(&mut x, &mut z);
    let only_x = dev.scope(|s| {
        s.bind(&mut x)?;
        s.bind_node(&mut node)?;
        s.replay(&rec)
    });
    assert_eq!(only_x, Err(Error::NotBound { what: "tensor" }));

    dev.scope(|s| {
        s.bind(&mut x)?;
        s.bind(&mut z)?;
        s.bind_node(&mut node)?;
        s.replay(&rec)
    })
    .unwrap();
    assert_eq!(F32::unwrap(x.download()), Some(vec![5.0]));
    assert_eq!(F32::unwrap(z.download()), Some(vec![2.0]));
}

#[test]
fn swapped_nodes_take_their_ids_along() {
    let dev = device(0);
    let mut x = f32s(&dev, &[1.0]);
    let mut a = scale_node(&dev, 1, 2.0);
    let mut b = scale_node(&dev, 1, 3.0);
    let rec = dev
        .scope(|s| {
            let (x, n) = (s.bind(&mut x)?, s.bind_node(&mut a)?);
            s.capture(|| s.execute(n, &[Arg::Write(x)]))
        })
        .unwrap();

    std::mem::swap(&mut a, &mut b);
    let only_a = dev.scope(|s| {
        s.bind(&mut x)?;
        s.bind_node(&mut a)?;
        s.replay(&rec)
    });
    assert_eq!(only_a, Err(Error::NotBound { what: "node" }));

    dev.scope(|s| {
        s.bind(&mut x)?;
        s.bind_node(&mut a)?;
        s.bind_node(&mut b)?;
        s.replay(&rec)
    })
    .unwrap();
    assert_eq!(
        F32::unwrap(x.download()),
        Some(vec![2.0]),
        "the recorded node, x2"
    );
}

// A forgotten recording only leaks what the backend holds for it. Miri
// reports the leak, which is the point, so it skips this one.
#[test]
#[cfg_attr(miri, ignore = "leaks on purpose")]
fn a_forgotten_recording_leaves_the_device_able_to_capture() {
    let dev = device(0);
    let mut x = f32s(&dev, &[1.0]);
    let mut node = scale_node(&dev, 1, 2.0);
    let capture = |x: &mut Tensor<'_, CpuBackend>, node: &mut Node<'_, CpuBackend>| {
        dev.scope(|s| {
            let (x, n) = (s.bind(x)?, s.bind_node(node)?);
            s.capture(|| s.execute(n, &[Arg::Write(x)]))
        })
    };
    std::mem::forget(capture(&mut x, &mut node).unwrap());

    let rec = capture(&mut x, &mut node).unwrap();
    dev.scope(|s| {
        s.bind(&mut x)?;
        s.bind_node(&mut node)?;
        s.replay(&rec)
    })
    .unwrap();
    assert_eq!(F32::unwrap(x.download()), Some(vec![2.0]));
}

// A replay from another scope during a capture runs right away; it doesn't
// end up in the recording.
#[test]
fn a_replay_from_another_scope_stays_out_of_a_capture() {
    let dev = device(0);
    let mut x = f32s(&dev, &[1.0]);
    let mut y = f32s(&dev, &[1.0]);
    let mut node = scale_node(&dev, 1, 2.0);
    let on_y = dev
        .scope(|s| {
            let (y, n) = (s.bind(&mut y)?, s.bind_node(&mut node)?);
            s.capture(|| s.execute(n, &[Arg::Write(y)]))
        })
        .unwrap();

    let mut nested = Ok(());
    let on_x = dev
        .scope(|s| {
            s.bind(&mut x)?;
            s.capture(|| {
                nested = dev.scope(|s2| {
                    s2.bind(&mut y)?;
                    s2.bind_node(&mut node)?;
                    s2.replay(&on_y)
                });
                Ok(())
            })
        })
        .unwrap();
    assert_eq!(nested, Ok(()));
    assert_eq!(F32::unwrap(y.download()), Some(vec![2.0]), "ran right away");

    // `on_x` recorded nothing: replaying it touches neither tensor
    dev.scope(|s| {
        s.bind(&mut x)?;
        s.bind(&mut y)?;
        s.replay(&on_x)
    })
    .unwrap();
    assert_eq!(F32::unwrap(x.download()), Some(vec![1.0]));
    assert_eq!(F32::unwrap(y.download()), Some(vec![2.0]));
}

// A panic inside a scope still waits for the device before the borrows end,
// so the tensors are usable afterwards and hold what ran.
#[test]
fn a_panic_inside_a_scope_leaves_its_tensors_usable() {
    let dev = device(0);
    let mut x = f32s(&dev, &[1.0]);
    let mut node = scale_node(&dev, 1, 2.0);
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        dev.scope(|s| {
            let (x, n) = (s.bind(&mut x)?, s.bind_node(&mut node)?);
            s.execute(n, &[Arg::Write(x)])?;
            panic!("inside the scope");
            #[allow(unreachable_code)]
            Ok::<(), Error>(())
        })
    }));
    assert!(caught.is_err());
    assert_eq!(F32::unwrap(x.download()), Some(vec![2.0]));
    assert!(dev
        .scope(|s| {
            let (x, n) = (s.bind(&mut x)?, s.bind_node(&mut node)?);
            s.execute(n, &[Arg::Write(x)])
        })
        .is_ok());
}

// A length whose bytes overflow a u64 used to wrap to a tiny buffer while the
// tensor kept its huge length, so every `min_lens` check passed.
#[test]
fn a_length_whose_bytes_overflow_is_too_large() {
    let dev = device(0);
    let len = (1 << 62) + 1;
    let kind = DataKind::F32;
    assert_eq!(
        dev.alloc(kind, len).err(),
        Some(Error::TooLarge { kind, len })
    );
    let area = dev.reserve(64);
    assert_eq!(
        area.alloc(kind, len).err(),
        Some(Error::TooLarge { kind, len })
    );
    // The rounding up to whole host words overflows too.
    let (kind, len) = (DataKind::Int4, usize::MAX);
    assert_eq!(
        dev.alloc(kind, len).err(),
        Some(Error::TooLarge { kind, len })
    );
}
