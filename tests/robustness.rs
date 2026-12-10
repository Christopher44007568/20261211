//! Robustness guarantees: duplicate chunks never overwrite confirmed data,
//! octopus output is deferred (not cached), auxiliary state stays under
//! 128 KiB, and scanning sustains at least 300 MB/s.

mod builder;

use builder::*;
use commit_graph_stream::{Error, Event, HashAlgo, Parser};
use std::time::Instant;

fn parse_all(bytes: &[u8], chunk: usize) -> Result<Vec<Event>, Error> {
    let mut parser = Parser::new();
    let mut events = Vec::new();
    if chunk == 0 {
        parser.feed(bytes, &mut events)?;
    } else {
        for slice in bytes.chunks(chunk) {
            parser.feed(slice, &mut events)?;
        }
    }
    parser.finish(&mut events)?;
    Ok(events)
}

fn is_data_event(e: &Event) -> bool {
    matches!(
        e,
        Event::Fanout { .. }
            | Event::Oid { .. }
            | Event::Commit { .. }
            | Event::ExtraParent { .. }
            | Event::Trailer { .. }
    )
}

#[test]
fn duplicate_chunk_does_not_overwrite_confirmed_data() {
    let specs = history(200, 9);
    let (parts, _, _) = chunk_parts(HashAlgo::Sha1, &specs, true);
    let (baseline_bytes, _) = assemble(HashAlgo::Sha1, &parts);
    let baseline: Vec<Event> = parse_all(&baseline_bytes, 13)
        .unwrap()
        .into_iter()
        .filter(is_data_event)
        .collect();
    // Append a second CDAT chunk full of garbage after all real chunks.
    let cdat_len = parts.iter().find(|(id, _)| id == b"CDAT").unwrap().1.len();
    let garbage: Vec<u8> = (0..cdat_len as u32)
        .map(|i| (i.wrapping_mul(97) & 0xFF) as u8)
        .collect();
    let mut dup_parts = parts.clone();
    dup_parts.push((*b"CDAT", garbage));
    let (bytes, _) = assemble(HashAlgo::Sha1, &dup_parts);
    for chunk in [1usize, 7, 512, 0] {
        let events = parse_all(&bytes, chunk).expect("duplicate chunk must be tolerated");
        let infos: Vec<&Event> = events
            .iter()
            .filter(|e| matches!(e, Event::ChunkInfo { .. }))
            .collect();
        assert_eq!(infos.len(), parts.len() + 1);
        let last = infos.last().unwrap();
        assert!(
            matches!(
                last,
                Event::ChunkInfo {
                    id,
                    duplicate_ignored: true,
                    ..
                } if id == b"CDAT"
            ),
            "duplicate CDAT must be reported as ignored"
        );
        let data: Vec<Event> = events.into_iter().filter(is_data_event).collect();
        assert_eq!(
            data, baseline,
            "duplicate chunk must not overwrite confirmed data (chunk {chunk})"
        );
    }
}

#[test]
fn octopus_output_is_deferred_not_cached() {
    let specs = history(100, 6);
    let (bytes, _) = build_graph(HashAlgo::Sha1, &specs, false);
    let events = parse_all(&bytes, 11).unwrap();
    let last_commit = events
        .iter()
        .rposition(|e| matches!(e, Event::Commit { .. }))
        .unwrap();
    let first_extra = events
        .iter()
        .position(|e| matches!(e, Event::ExtraParent { .. }))
        .expect("history has octopus merges");
    assert!(
        last_commit < first_extra,
        "extra parents must be deferred until the EDGE chunk"
    );
    let octo_commits = events
        .iter()
        .filter(|e| {
            matches!(
                e,
                Event::Commit {
                    parent2: commit_graph_stream::Parent::Octopus { .. },
                    ..
                }
            )
        })
        .count();
    let expected_octo = specs.iter().filter(|s| s.parents.len() > 2).count();
    assert_eq!(octo_commits, expected_octo);
}

#[test]
fn empty_graph_parses() {
    let (bytes, layout) = build_graph(HashAlgo::Sha1, &[], false);
    assert_eq!(layout.num_commits, 0);
    let events = parse_all(&bytes, 1).unwrap();
    assert_eq!(events.last(), Some(&Event::Trailer { checksum_ok: true }));
    assert!(!events.iter().any(|e| matches!(e, Event::Commit { .. })));
}

#[test]
fn aux_state_stays_under_128kib() {
    const LIMIT: usize = 128 * 1024;
    assert!(std::mem::size_of::<Parser>() < 8 * 1024);
    let specs = history(100_000, 50); // ~2000 octopus merges pending in the queue
    let (bytes, _) = build_graph(HashAlgo::Sha1, &specs, true);
    let mut parser = Parser::new();
    let mut commits = 0u64;
    let mut sink = |e: Event| {
        if matches!(e, Event::Commit { .. }) {
            commits += 1;
        }
    };
    let mut max_aux = 0usize;
    let mut feeds = 0u64;
    for slice in bytes.chunks(13) {
        parser.feed(slice, &mut sink).unwrap();
        feeds += 1;
        if feeds.is_multiple_of(997) {
            max_aux = max_aux.max(parser.aux_state_bytes());
        }
    }
    parser.finish(&mut sink).unwrap();
    max_aux = max_aux.max(parser.aux_state_bytes());
    assert_eq!(commits, 100_000);
    assert!(
        max_aux < LIMIT,
        "auxiliary state {max_aux} bytes exceeds 128 KiB"
    );
    println!("max aux state: {max_aux} bytes");
}

/// Raw chunk bodies for `n` commits without per-commit hashing, so the
/// benchmark measures parsing, not fixture generation.
fn synthetic_parts(n: usize) -> Vec<([u8; 4], Vec<u8>)> {
    let mut oidf = Vec::with_capacity(1024);
    for _ in 0..256 {
        oidf.extend_from_slice(&(n as u32).to_be_bytes());
    }
    let mut oidl = Vec::with_capacity(n * 20);
    let mut cdat = Vec::with_capacity(n * 36);
    for i in 0..n as u32 {
        oidl.extend_from_slice(&i.to_be_bytes());
        oidl.extend_from_slice(&[0x5A; 16]);
        cdat.extend_from_slice(&[0xC3; 20]); // tree oid
        let p1 = if i == 0 { NO_PARENT } else { i - 1 };
        cdat.extend_from_slice(&p1.to_be_bytes());
        cdat.extend_from_slice(&NO_PARENT.to_be_bytes());
        cdat.extend_from_slice(&(7u32 << 2).to_be_bytes());
        cdat.extend_from_slice(&1_700_000_000u32.to_be_bytes());
    }
    vec![(*b"OIDF", oidf), (*b"OIDL", oidl), (*b"CDAT", cdat)]
}

#[test]
fn throughput_at_least_300_mbs() {
    let n = 2_000_000;
    let (bytes, _) = assemble(HashAlgo::Sha1, &synthetic_parts(n));
    let mb = bytes.len() as f64 / 1e6;
    let mut parser = Parser::new();
    let mut seen = 0u64;
    let mut sink = |e: Event| {
        seen += matches!(e, Event::Oid { .. } | Event::Commit { .. }) as u64;
    };
    let start = Instant::now();
    for slice in bytes.chunks(4 * 1024 * 1024) {
        parser.feed(slice, &mut sink).unwrap();
    }
    parser.finish(&mut sink).unwrap();
    let elapsed = start.elapsed().as_secs_f64();
    let rate = mb / elapsed;
    println!("parsed {mb:.1} MB in {elapsed:.3}s = {rate:.0} MB/s ({seen} records)");
    assert_eq!(seen, 2 * n as u64);
    #[cfg(not(debug_assertions))]
    assert!(rate >= 300.0, "scan rate {rate:.0} MB/s below 300 MB/s");
}
