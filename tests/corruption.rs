//! Corruption detection: every malformed file fails with a specific error
//! at an absolute offset that is identical for every input segmentation —
//! including files whose commit count is correct but whose parent links
//! are misaligned.

mod builder;

use builder::*;
use commit_graph_stream::{Error, ErrorKind, Event, HashAlgo, Parser};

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

/// The same corrupted file must produce the exact same error (kind and
/// offset) no matter how the input is sliced.
fn err_across_chunkings(bytes: &[u8]) -> Error {
    let mut baseline: Option<Error> = None;
    for chunk in [1usize, 3, 7, 64, 4096, 0] {
        let err = parse_all(bytes, chunk).expect_err("corrupted graph must fail");
        if let Some(prev) = &baseline {
            assert_eq!(&err, prev, "error diverged for chunk size {chunk}");
        } else {
            baseline = Some(err);
        }
    }
    baseline.unwrap()
}

fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
}

fn chunk_offset(layout: &Layout, id: &[u8; 4]) -> (usize, usize) {
    layout
        .chunks
        .iter()
        .find(|(cid, _, _)| cid == id)
        .map(|(_, off, len)| (*off, *len))
        .expect("chunk present")
}

fn cdat_record(layout: &Layout, pos: usize) -> usize {
    let (off, _) = chunk_offset(layout, b"CDAT");
    off + pos * (layout.hash_len + 16)
}

#[test]
fn parent_out_of_range_fails_despite_correct_count() {
    let specs = history(50, 0);
    let (mut bytes, layout) = build_graph(HashAlgo::Sha1, &specs, false);
    let p1 = cdat_record(&layout, 5) + layout.hash_len;
    put_u32(&mut bytes, p1, 50); // == num_commits: out of range
    let err = err_across_chunkings(&bytes);
    assert_eq!(err.offset, p1 as u64);
    assert_eq!(
        err.kind,
        ErrorKind::ParentOutOfRange {
            commit: 5,
            position: 50
        }
    );
}

#[test]
fn self_parent_fails() {
    let specs = history(50, 0);
    let (mut bytes, layout) = build_graph(HashAlgo::Sha1, &specs, false);
    let p1 = cdat_record(&layout, 5) + layout.hash_len;
    put_u32(&mut bytes, p1, 5);
    let err = err_across_chunkings(&bytes);
    assert_eq!(err.offset, p1 as u64);
    assert_eq!(err.kind, ErrorKind::SelfParent { commit: 5 });
}

#[test]
fn octopus_flag_in_first_parent_fails() {
    let specs = history(50, 0);
    let (mut bytes, layout) = build_graph(HashAlgo::Sha1, &specs, false);
    let p1 = cdat_record(&layout, 5) + layout.hash_len;
    put_u32(&mut bytes, p1, OCTOPUS_FLAG);
    let err = err_across_chunkings(&bytes);
    assert_eq!(err.offset, p1 as u64);
    assert_eq!(err.kind, ErrorKind::OctopusInFirstParent { commit: 5 });
}

#[test]
fn second_parent_out_of_range_fails() {
    let specs = history(50, 0);
    let (mut bytes, layout) = build_graph(HashAlgo::Sha1, &specs, false);
    let p2 = cdat_record(&layout, 7) + layout.hash_len + 4;
    put_u32(&mut bytes, p2, 9999);
    let err = err_across_chunkings(&bytes);
    assert_eq!(err.offset, p2 as u64);
    assert_eq!(
        err.kind,
        ErrorKind::ParentOutOfRange {
            commit: 7,
            position: 9999
        }
    );
}

#[test]
fn fanout_must_be_monotonic() {
    let specs = history(50, 0);
    let (mut bytes, layout) = build_graph(HashAlgo::Sha1, &specs, false);
    let (oidf, _) = chunk_offset(&layout, b"OIDF");
    put_u32(&mut bytes, oidf, 5);
    put_u32(&mut bytes, oidf + 4, 2);
    let err = err_across_chunkings(&bytes);
    assert_eq!(err.offset, (oidf + 4) as u64);
    assert_eq!(err.kind, ErrorKind::BadFanout { bucket: 1 });
}

#[test]
fn unknown_chunk_is_rejected_not_skipped() {
    let specs = history(50, 0);
    let (mut parts, _, _) = chunk_parts(HashAlgo::Sha1, &specs, false);
    parts.push((*b"XTRA", vec![0; 8]));
    let (bytes, layout) = assemble(HashAlgo::Sha1, &parts);
    let err = err_across_chunkings(&bytes);
    // XTRA is the 4th TOC entry (index 3): 8 + 3 * 12.
    assert_eq!(err.offset, 8 + 3 * 12);
    assert_eq!(err.kind, ErrorKind::UnknownChunk(*b"XTRA"));
    let _ = layout;
}

#[test]
fn missing_required_chunk_fails() {
    let specs = history(50, 0);
    let (parts, _, _) = chunk_parts(HashAlgo::Sha1, &specs, false);
    let without_oidl: Vec<_> = parts.into_iter().filter(|(id, _)| id != b"OIDL").collect();
    let (bytes, layout) = assemble(HashAlgo::Sha1, &without_oidl);
    let err = err_across_chunkings(&bytes);
    assert_eq!(err.offset, layout.trailer as u64);
    assert_eq!(err.kind, ErrorKind::MissingChunk(*b"OIDL"));
}

#[test]
fn checksum_mismatch_points_at_trailer() {
    let specs = history(50, 0);
    let (mut bytes, layout) = build_graph(HashAlgo::Sha1, &specs, true);
    let (bdat, _) = chunk_offset(&layout, b"BDAT");
    bytes[bdat] ^= 0x01;
    let err = err_across_chunkings(&bytes);
    assert_eq!(err.offset, layout.trailer as u64);
    assert_eq!(err.kind, ErrorKind::ChecksumMismatch);
}

#[test]
fn dangling_edge_data_fails() {
    let specs = history(50, 7);
    let (mut parts, _, _) = chunk_parts(HashAlgo::Sha1, &specs, false);
    let edge = parts.iter_mut().find(|(id, _)| id == b"EDGE").unwrap();
    let orig_len = edge.1.len();
    edge.1.extend_from_slice(&0u32.to_be_bytes());
    let (bytes, layout) = assemble(HashAlgo::Sha1, &parts);
    let (edge_off, _) = chunk_offset(&layout, b"EDGE");
    let err = err_across_chunkings(&bytes);
    assert_eq!(err.offset, (edge_off + orig_len) as u64);
    assert_eq!(err.kind, ErrorKind::DanglingEdgeData);
}

#[test]
fn unresolved_octopus_fails() {
    let specs = history(50, 7);
    let (parts, _, _) = chunk_parts(HashAlgo::Sha1, &specs, false);
    assert!(parts.iter().any(|(id, _)| id == b"EDGE"));
    let without_edge: Vec<_> = parts.into_iter().filter(|(id, _)| id != b"EDGE").collect();
    let (bytes, layout) = assemble(HashAlgo::Sha1, &without_edge);
    let err = err_across_chunkings(&bytes);
    assert_eq!(err.offset, layout.trailer as u64);
    assert!(matches!(err.kind, ErrorKind::UnresolvedOctopus { .. }));
}

#[test]
fn misaligned_edge_offset_fails() {
    let specs = history(50, 7);
    let (mut bytes, layout) = build_graph(HashAlgo::Sha1, &specs, false);
    // First octopus commit in sorted order: bump its EDGE offset by 4.
    let octo_pos = (0..specs.len())
        .filter(|&i| specs[i].parents.len() > 2)
        .map(|orig| layout.order.iter().position(|&o| o == orig).unwrap())
        .min()
        .expect("history contains octopus commits");
    let p2 = cdat_record(&layout, octo_pos) + layout.hash_len + 4;
    put_u32(&mut bytes, p2, OCTOPUS_FLAG | 4);
    let (edge_off, _) = chunk_offset(&layout, b"EDGE");
    let err = err_across_chunkings(&bytes);
    assert_eq!(err.offset, edge_off as u64);
    assert_eq!(
        err.kind,
        ErrorKind::EdgeOffsetMisaligned {
            commit: octo_pos as u32,
            expected: 4,
            actual: 0,
        }
    );
}

#[test]
fn edge_parent_out_of_range_fails() {
    let specs = history(50, 7);
    let (mut bytes, layout) = build_graph(HashAlgo::Sha1, &specs, false);
    let (edge_off, _) = chunk_offset(&layout, b"EDGE");
    put_u32(&mut bytes, edge_off, 50); // first extra parent out of range
    let err = err_across_chunkings(&bytes);
    assert_eq!(err.offset, edge_off as u64);
    assert!(matches!(err.kind, ErrorKind::ParentOutOfRange { .. }));
}

#[test]
fn toc_offsets_must_not_decrease() {
    let specs = history(50, 0);
    let (mut bytes, _) = build_graph(HashAlgo::Sha1, &specs, false);
    // Second TOC entry: offset field starts at 8 + 12 + 4.
    put_u32(&mut bytes, 8 + 12 + 8, 0);
    let err = err_across_chunkings(&bytes);
    assert_eq!(err.offset, 8 + 12);
    assert_eq!(err.kind, ErrorKind::BadTocOffset);
}

#[test]
fn bad_chunk_length_fails() {
    let specs = history(50, 0);
    let (mut parts, _, _) = chunk_parts(HashAlgo::Sha1, &specs, false);
    let oidl = parts.iter_mut().find(|(id, _)| id == b"OIDL").unwrap();
    oidl.1.truncate(oidl.1.len() - 20);
    let (bytes, layout) = assemble(HashAlgo::Sha1, &parts);
    let (oidl_off, _) = chunk_offset(&layout, b"OIDL");
    let err = err_across_chunkings(&bytes);
    assert_eq!(err.offset, oidl_off as u64);
    assert!(matches!(
        err.kind,
        ErrorKind::BadChunkLength { id, .. } if &id == b"OIDL"
    ));
}

#[test]
fn header_validation() {
    let specs = history(10, 0);
    let (bytes, _) = build_graph(HashAlgo::Sha1, &specs, false);

    let mut bad = bytes.clone();
    bad[0] = b'X';
    let err = err_across_chunkings(&bad);
    assert_eq!((err.offset, err.kind), (0, ErrorKind::BadMagic));

    let mut bad = bytes.clone();
    bad[4] = 9;
    let err = err_across_chunkings(&bad);
    assert_eq!(
        (err.offset, err.kind),
        (4, ErrorKind::UnsupportedVersion(9))
    );

    let mut bad = bytes.clone();
    bad[5] = 77;
    let err = err_across_chunkings(&bad);
    assert_eq!(
        (err.offset, err.kind),
        (5, ErrorKind::UnsupportedHashId(77))
    );

    let mut bad = bytes.clone();
    bad[6] = 0;
    let err = err_across_chunkings(&bad);
    assert_eq!((err.offset, err.kind), (6, ErrorKind::ZeroChunks));
}

#[test]
fn truncation_and_trailing_garbage() {
    let specs = history(50, 7);
    let (bytes, _) = build_graph(HashAlgo::Sha1, &specs, true);

    let cut = &bytes[..bytes.len() - 5];
    let err = err_across_chunkings(cut);
    assert_eq!(err.offset, cut.len() as u64);
    assert_eq!(err.kind, ErrorKind::Truncated);

    let mut extended = bytes.clone();
    extended.push(0);
    let err = err_across_chunkings(&extended);
    assert_eq!(err.offset, bytes.len() as u64);
    assert_eq!(err.kind, ErrorKind::TrailingGarbage);
}

#[test]
fn sha256_corruption_offsets_are_stable() {
    let specs = history(50, 7);
    let (mut bytes, layout) = build_graph(HashAlgo::Sha256, &specs, true);
    let p1 = cdat_record(&layout, 3) + layout.hash_len;
    put_u32(&mut bytes, p1, 51);
    let err = err_across_chunkings(&bytes);
    assert_eq!(err.offset, p1 as u64);
    assert_eq!(
        err.kind,
        ErrorKind::ParentOutOfRange {
            commit: 3,
            position: 51
        }
    );
}
