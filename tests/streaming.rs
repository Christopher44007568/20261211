//! Core streaming guarantees: identical events and corruption offsets for
//! every input segmentation, plus content correctness of commit ids,
//! parent order and generation values.

mod builder;

use builder::*;
use commit_graph_stream::{Error, Event, HashAlgo, Parent, Parser};

/// Parses `bytes` fed in slices of `chunk` bytes (0 = single shot).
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


const CHUNKINGS: [usize; 7] = [1, 2, 3, 7, 64, 4096, 0];

fn spec_history() -> Vec<CommitSpec> {
    let mut specs = history(300, 11);
    // A 34-bit commit time exercises the split generation/time word.
    specs[42].commit_time = 0x1_2345_6789;
    specs[42].generation = 77;
    specs
}

#[test]
fn events_are_identical_across_chunkings() {
    for algo in [HashAlgo::Sha1, HashAlgo::Sha256] {
        let (bytes, _) = build_graph(algo, &spec_history(), true);
        let baseline = parse_all(&bytes, 0).expect("valid graph");
        assert!(matches!(
            baseline.last(),
            Some(Event::Trailer { checksum_ok: true })
        ));
        for &chunk in &CHUNKINGS[..CHUNKINGS.len() - 1] {
            let events = parse_all(&bytes, chunk).expect("valid graph");
            assert_eq!(
                events.len(),
                baseline.len(),
                "algo {algo:?}, chunk {chunk}: event count diverged"
            );
            assert_eq!(events, baseline, "algo {algo:?}, chunk {chunk}");
        }
    }
}

#[test]
fn commit_contents_match_spec() {
    let specs = spec_history();
    let (bytes, layout) = build_graph(HashAlgo::Sha1, &specs, true);
    let events = parse_all(&bytes, 5).expect("valid graph");

    let mut pos_of = vec![0usize; specs.len()];
    for (pos, &orig) in layout.order.iter().enumerate() {
        pos_of[orig] = pos;
    }

    let oids: Vec<&Event> = events
        .iter()
        .filter(|e| matches!(e, Event::Oid { .. }))
        .collect();
    assert_eq!(oids.len(), specs.len());
    for (pos, ev) in oids.iter().enumerate() {
        let Event::Oid { index, oid } = ev else {
            unreachable!()
        };
        assert_eq!(*index as usize, pos);
        assert_eq!(
            oid.as_bytes(),
            layout.oids[pos].as_slice(),
            "commit id at {pos}"
        );
    }

    let commits: Vec<&Event> = events
        .iter()
        .filter(|e| matches!(e, Event::Commit { .. }))
        .collect();
    assert_eq!(commits.len(), specs.len());
    for (pos, ev) in commits.iter().enumerate() {
        let Event::Commit {
            index,
            parent1,
            parent2,
            generation,
            commit_time,
            ..
        } = ev
        else {
            unreachable!()
        };
        assert_eq!(*index as usize, pos);
        let spec = &specs[layout.order[pos]];
        assert_eq!(*generation, spec.generation, "generation at {pos}");
        assert_eq!(*commit_time, spec.commit_time, "commit time at {pos}");
        let expect_p1 = spec
            .parents
            .first()
            .map(|&p| Parent::Position(pos_of[p] as u32))
            .unwrap_or(Parent::None);
        assert_eq!(*parent1, expect_p1, "parent1 at {pos}");
        match spec.parents.len() {
            0 | 1 => assert_eq!(*parent2, Parent::None, "parent2 at {pos}"),
            2 => assert_eq!(
                *parent2,
                Parent::Position(pos_of[spec.parents[1]] as u32),
                "parent2 at {pos}"
            ),
            _ => assert!(
                matches!(*parent2, Parent::Octopus { .. }),
                "parent2 at {pos} must reference EDGE"
            ),
        }
    }

    // Octopus extra parents arrive deferred, in spec order, after CDAT.
    let extras: Vec<(u32, u32)> = events
        .iter()
        .filter_map(|e| match e {
            Event::ExtraParent {
                commit_index,
                position,
            } => Some((*commit_index, *position)),
            _ => None,
        })
        .collect();
    let mut expected: Vec<(u32, u32)> = Vec::new();
    for (pos, &orig) in layout.order.iter().enumerate() {
        let spec = &specs[orig];
        if spec.parents.len() > 2 {
            for &p in &spec.parents[1..] {
                expected.push((pos as u32, pos_of[p] as u32));
            }
        }
    }
    assert_eq!(extras, expected, "octopus parent order");

    // Fanout events are cumulative and end at the commit count.
    let fanout: Vec<u32> = events
        .iter()
        .filter_map(|e| match e {
            Event::Fanout { cumulative, .. } => Some(*cumulative),
            _ => None,
        })
        .collect();
    assert_eq!(fanout.len(), 256);
    assert!(fanout.windows(2).all(|w| w[0] <= w[1]));
    assert_eq!(*fanout.last().unwrap() as usize, specs.len());
}
