//! Streaming parser for Git `commit-graph` files (format version 1).
//!
//! The parser is an incremental state machine: feed arbitrary byte slices via
//! [`Parser::feed`] and receive [`Event`]s through a [`Sink`]. Results are
//! identical for any input segmentation, parser state stays bounded (a fixed
//! 64-byte record buffer plus the chunk table and the pending-octopus queue),
//! and commits are emitted as a stream instead of being cached.
//!
//! Design notes:
//! - Unknown chunk ids are rejected, never silently skipped.
//! - A duplicated chunk id never overwrites already confirmed data: the first
//!   occurrence is parsed, later occurrences are consumed but ignored.
//! - Octopus extra parents live in the EDGE chunk after CDAT, so they are
//!   emitted later as [`Event::ExtraParent`] (deferred output) while only the
//!   small `(commit, edge_offset)` pairs are queued.
//! - Every error carries the absolute file offset at which the corruption was
//!   detected; the offset does not depend on how the input was split.

mod sha;

pub use sha::{HashAlgo, Hasher};

pub const CHUNK_OID_FANOUT: [u8; 4] = *b"OIDF";
pub const CHUNK_OID_LOOKUP: [u8; 4] = *b"OIDL";
pub const CHUNK_COMMIT_DATA: [u8; 4] = *b"CDAT";
pub const CHUNK_EXTRA_EDGES: [u8; 4] = *b"EDGE";
pub const CHUNK_BLOOM_INDEX: [u8; 4] = *b"BIDX";
pub const CHUNK_BLOOM_DATA: [u8; 4] = *b"BDAT";

const HEADER_LEN: usize = 8;
const TOC_ENTRY_LEN: usize = 12;
const FANOUT_LEN: u64 = 256 * 4;
const NO_PARENT: u32 = 0xFFFF_FFFF;
const OCTOPUS_FLAG: u32 = 0x8000_0000;
const MAX_RECORD: usize = 64;

fn is_known_chunk(id: &[u8; 4]) -> bool {
    matches!(
        *id,
        CHUNK_OID_FANOUT
            | CHUNK_OID_LOOKUP
            | CHUNK_COMMIT_DATA
            | CHUNK_EXTRA_EDGES
            | CHUNK_BLOOM_INDEX
            | CHUNK_BLOOM_DATA
    )
}

/// A 20- or 32-byte object id.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Oid {
    pub bytes: [u8; 32],
    pub len: u8,
}

impl Oid {
    fn from_slice(data: &[u8]) -> Self {
        let mut bytes = [0u8; 32];
        bytes[..data.len()].copy_from_slice(data);
        Oid {
            bytes,
            len: data.len() as u8,
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len as usize]
    }

    pub fn to_hex(&self) -> String {
        self.as_bytes().iter().map(|b| format!("{b:02x}")).collect()
    }
}

/// Parent reference stored in a CDAT record.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Parent {
    None,
    /// Position of the parent commit in the file's commit list.
    Position(u32),
    /// Extra parents are stored in the EDGE chunk at this byte offset;
    /// they are delivered later via [`Event::ExtraParent`].
    Octopus {
        edge_offset: u32,
    },
}

/// Events emitted by the parser, in file order.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Event {
    Header {
        version: u8,
        hash_id: u8,
        num_chunks: u8,
        base_graphs: u8,
    },
    /// One event per table-of-contents entry, emitted once the TOC is
    /// complete. `duplicate_ignored` marks repeated chunk ids whose bytes
    /// are consumed but never parsed.
    ChunkInfo {
        id: [u8; 4],
        offset: u64,
        len: u64,
        duplicate_ignored: bool,
    },
    /// One event per fanout bucket; `cumulative` is the number of commits
    /// whose oid sorts into buckets `0..=bucket`.
    Fanout { bucket: u8, cumulative: u32 },
    /// One event per commit id in the OIDL chunk.
    Oid { index: u32, oid: Oid },
    /// One event per commit in the CDAT chunk.
    Commit {
        index: u32,
        tree: Oid,
        parent1: Parent,
        parent2: Parent,
        generation: u32,
        commit_time: u64,
    },
    /// One extra parent of an octopus merge, emitted while reading EDGE.
    ExtraParent { commit_index: u32, position: u32 },
    /// The trailing checksum matched every preceding byte.
    Trailer { checksum_ok: bool },
}

/// What went wrong, with the absolute file offset of the corruption.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Error {
    pub offset: u64,
    pub kind: ErrorKind,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "commit-graph error at offset {}: {:?}",
            self.offset, self.kind
        )
    }
}

impl std::error::Error for Error {}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ErrorKind {
    BadMagic,
    UnsupportedVersion(u8),
    UnsupportedHashId(u8),
    ZeroChunks,
    UnknownChunk([u8; 4]),
    MissingChunk([u8; 4]),
    BadTocOffset,
    ChunkOutOfOrder([u8; 4]),
    BadChunkLength {
        id: [u8; 4],
        expected: u64,
        actual: u64,
    },
    BadFanout {
        bucket: u8,
    },
    ParentOutOfRange {
        commit: u32,
        position: u32,
    },
    SelfParent {
        commit: u32,
    },
    OctopusInFirstParent {
        commit: u32,
    },
    EdgeOffsetMisaligned {
        commit: u32,
        expected: u64,
        actual: u64,
    },
    DanglingEdgeData,
    UnresolvedOctopus {
        commit: u32,
    },
    ChecksumMismatch,
    TrailingGarbage,
    Truncated,
}

/// Receives parser events. Implemented for `Vec<Event>` and closures.
pub trait Sink {
    fn event(&mut self, event: Event);
}

impl Sink for Vec<Event> {
    fn event(&mut self, event: Event) {
        self.push(event);
    }
}

impl<F: FnMut(Event)> Sink for F {
    fn event(&mut self, event: Event) {
        self(event);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SegKind {
    OidFanout,
    OidLookup,
    CommitData,
    ExtraEdges,
    BloomIndex,
    BloomData,
    /// Duplicate chunk id: bytes are consumed but never parsed, so already
    /// confirmed data from the first occurrence cannot be overwritten.
    IgnoredDuplicate,
}

#[derive(Clone, Copy, Debug)]
struct Segment {
    offset: u64,
    len: u64,
    kind: SegKind,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum State {
    Header,
    Toc,
    Segment,
    Trailer,
    Done,
}

/// Incremental commit-graph parser. See the crate docs for guarantees.
pub struct Parser {
    state: State,
    pos: u64,
    rec: [u8; MAX_RECORD],
    rec_len: usize,
    algo: HashAlgo,
    hasher: Option<Hasher>,
    num_chunks: u8,
    toc_entries_seen: u32,
    toc: Vec<([u8; 4], u64)>,
    segments: Vec<Segment>,
    seg_idx: usize,
    seg_remaining: u64,
    trailer_start: Option<u64>,
    trailer_got: usize,
    trailer_buf: [u8; 32],
    num_commits: Option<u32>,
    fanout_prev: u32,
    fanout_bucket: u32,
    record_index: u32,
    edge_cursor: u64,
    edge_active: bool,
    last_edge_offset: Option<u32>,
    pending_octopus: std::collections::VecDeque<(u32, u32)>,
}

impl Default for Parser {
    fn default() -> Self {
        Self::new()
    }
}

impl Parser {
    pub fn new() -> Self {
        Parser {
            state: State::Header,
            pos: 0,
            rec: [0; MAX_RECORD],
            rec_len: 0,
            algo: HashAlgo::Sha1,
            hasher: None,
            num_chunks: 0,
            toc_entries_seen: 0,
            toc: Vec::new(),
            segments: Vec::new(),
            seg_idx: 0,
            seg_remaining: 0,
            trailer_start: None,
            trailer_got: 0,
            trailer_buf: [0; 32],
            num_commits: None,
            fanout_prev: 0,
            fanout_bucket: 0,
            record_index: 0,
            edge_cursor: 0,
            edge_active: false,
            last_edge_offset: None,
            pending_octopus: std::collections::VecDeque::new(),
        }
    }

    /// Approximate number of bytes of auxiliary parser state, including heap
    /// allocations. Stays far below 128 KiB for well-formed inputs; the only
    /// input-dependent growth is one 8-byte entry per octopus merge awaiting
    /// its EDGE data.
    pub fn aux_state_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.toc.capacity() * std::mem::size_of::<([u8; 4], u64)>()
            + self.segments.capacity() * std::mem::size_of::<Segment>()
            + self.pending_octopus.capacity() * std::mem::size_of::<(u32, u32)>()
    }

    fn err<T>(&self, offset: u64, kind: ErrorKind) -> Result<T, Error> {
        Err(Error { offset, kind })
    }

    /// Feeds the next slice of the file. Slices may be split at any byte
    /// boundary; emitted events and error offsets are unaffected.
    pub fn feed(&mut self, input: &[u8], sink: &mut impl Sink) -> Result<(), Error> {
        if input.is_empty() {
            return Ok(());
        }
        if self.state == State::Done {
            return self.err(self.pos, ErrorKind::TrailingGarbage);
        }
        let pre_len = match self.trailer_start {
            Some(ts) => {
                let remaining = ts.saturating_sub(self.pos);
                (remaining as usize).min(input.len())
            }
            None => input.len(),
        };
        let (pre, post) = input.split_at(pre_len);
        if !pre.is_empty() {
            self.parse_pre_trailer(pre, sink)?;
        }
        if self.state != State::Trailer
            && self.state != State::Done
            && self.trailer_start == Some(self.pos)
        {
            self.enter_trailer()?;
        }
        if !post.is_empty() {
            self.feed_trailer(post, sink)?;
        }
        Ok(())
    }

    /// Must be called at end of input; reports truncation if the file ended
    /// before the trailer checksum was complete.
    pub fn finish(&mut self, _sink: &mut impl Sink) -> Result<(), Error> {
        if self.state != State::Done {
            return self.err(self.pos, ErrorKind::Truncated);
        }
        Ok(())
    }

    /// Accumulates bytes into the fixed record buffer until `n` are ready.
    /// Checksum hashing happens per TOC entry, per header, and per
    /// `parse_segment` call, so consumed bytes are hashed exactly once.
    fn fill(&mut self, data: &mut &[u8], n: usize) -> bool {
        debug_assert!(n <= MAX_RECORD);
        let need = n - self.rec_len;
        let take = need.min(data.len());
        let (consumed, rest) = data.split_at(take);
        self.rec[self.rec_len..self.rec_len + take].copy_from_slice(consumed);
        self.rec_len += take;
        self.pos += take as u64;
        *data = rest;
        self.rec_len == n
    }

    /// Skips `take` bytes that carry no parseable records (chunk gaps,
    /// bloom filters, ignored duplicate chunks).
    fn skip_bytes(&mut self, data: &mut &[u8], take: usize) {
        let (consumed, rest) = data.split_at(take);
        let _ = consumed;
        self.pos += take as u64;
        *data = rest;
    }

    fn take_record<const N: usize>(&mut self) -> [u8; N] {
        let mut out = [0u8; N];
        out.copy_from_slice(&self.rec[..N]);
        self.rec_len = 0;
        out
    }

    fn parse_pre_trailer(&mut self, mut data: &[u8], sink: &mut impl Sink) -> Result<(), Error> {
        while !data.is_empty() {
            match self.state {
                State::Header => {
                    if self.fill(&mut data, HEADER_LEN) {
                        let rec: [u8; HEADER_LEN] = self.take_record();
                        self.parse_header(rec, sink)?;
                    }
                }
                State::Toc => {
                    if self.fill(&mut data, TOC_ENTRY_LEN) {
                        let rec: [u8; TOC_ENTRY_LEN] = self.take_record();
                        self.parse_toc_entry(rec, sink)?;
                    }
                }
                State::Segment => {
                    if self.seg_idx >= self.segments.len() {
                        // All chunks consumed: remaining bytes are the trailer.
                        self.enter_trailer()?;
                        self.feed_trailer(data, sink)?;
                        return Ok(());
                    }
                    self.parse_segment(&mut data, sink)?;
                }
                State::Trailer => {
                    self.feed_trailer(data, sink)?;
                    return Ok(());
                }
                State::Done => {
                    return self.err(self.pos, ErrorKind::TrailingGarbage);
                }
            }
        }
        Ok(())
    }

    fn feed_trailer(&mut self, data: &[u8], sink: &mut impl Sink) -> Result<(), Error> {
        if self.state == State::Done {
            return self.err(self.pos, ErrorKind::TrailingGarbage);
        }
        let hash_len = self.algo.digest_len();
        let mut rest = data;
        while !rest.is_empty() {
            let need = hash_len - self.trailer_got;
            let take = need.min(rest.len());
            self.trailer_buf[self.trailer_got..self.trailer_got + take]
                .copy_from_slice(&rest[..take]);
            self.trailer_got += take;
            self.pos += take as u64;
            rest = &rest[take..];
            if self.trailer_got == hash_len {
                let mut expected = [0u8; 32];
                self.hasher
                    .take()
                    .expect("hasher present until trailer")
                    .finalize_into(&mut expected);
                if expected[..hash_len] != self.trailer_buf[..hash_len] {
                    return self.err(
                        self.trailer_start.expect("trailer start known"),
                        ErrorKind::ChecksumMismatch,
                    );
                }
                sink.event(Event::Trailer { checksum_ok: true });
                self.state = State::Done;
                if !rest.is_empty() {
                    return self.err(self.pos, ErrorKind::TrailingGarbage);
                }
            }
        }
        Ok(())
    }

    fn parse_header(&mut self, rec: [u8; HEADER_LEN], sink: &mut impl Sink) -> Result<(), Error> {
        if &rec[0..4] != b"CGPH" {
            return self.err(0, ErrorKind::BadMagic);
        }
        let version = rec[4];
        if version != 1 {
            return self.err(4, ErrorKind::UnsupportedVersion(version));
        }
        let hash_id = rec[5];
        let algo = match HashAlgo::from_id(hash_id) {
            Some(a) => a,
            None => return self.err(5, ErrorKind::UnsupportedHashId(hash_id)),
        };
        let num_chunks = rec[6];
        if num_chunks == 0 {
            return self.err(6, ErrorKind::ZeroChunks);
        }
        self.algo = algo;
        let mut hasher = Hasher::new(algo);
        hasher.update(&rec);
        self.hasher = Some(hasher);
        self.num_chunks = num_chunks;
        self.state = State::Toc;
        sink.event(Event::Header {
            version,
            hash_id,
            num_chunks,
            base_graphs: rec[7],
        });
        Ok(())
    }

    fn parse_toc_entry(
        &mut self,
        rec: [u8; TOC_ENTRY_LEN],
        sink: &mut impl Sink,
    ) -> Result<(), Error> {
        let entry_offset = self.pos - TOC_ENTRY_LEN as u64;
        let id: [u8; 4] = rec[0..4].try_into().expect("slice length checked");
        let offset = u64::from_be_bytes(rec[4..12].try_into().expect("slice length checked"));
        if let Some(h) = self.hasher.as_mut() {
            h.update(&rec);
        }
        let index = self.toc_entries_seen as usize;
        self.toc_entries_seen += 1;

        if index < self.num_chunks as usize && !is_known_chunk(&id) {
            return self.err(entry_offset, ErrorKind::UnknownChunk(id));
        }
        if let Some(&(_, prev_offset)) = self.toc.last() {
            if offset < prev_offset {
                return self.err(entry_offset, ErrorKind::BadTocOffset);
            }
        } else {
            let toc_end = HEADER_LEN as u64 + (self.num_chunks as u64 + 1) * TOC_ENTRY_LEN as u64;
            if offset < toc_end {
                return self.err(entry_offset, ErrorKind::BadTocOffset);
            }
        }
        self.toc.push((id, offset));

        if self.toc_entries_seen as usize == self.num_chunks as usize + 1 {
            self.trailer_start = Some(offset);
            self.build_segments(sink)?;
            self.state = State::Segment;
        }
        Ok(())
    }

    /// Turns the TOC into an ordered segment plan. The first occurrence of a
    /// chunk id is confirmed; later duplicates become `IgnoredDuplicate`
    /// segments so they can never overwrite confirmed data.
    fn build_segments(&mut self, sink: &mut impl Sink) -> Result<(), Error> {
        let entries = std::mem::take(&mut self.toc);
        let trailer_start = self.trailer_start.expect("set before build_segments");
        // The last TOC entry is the terminator; it only marks the trailer.
        let (chunk_entries, _) = entries.split_at(entries.len() - 1);
        let mut seen: Vec<[u8; 4]> = Vec::with_capacity(chunk_entries.len());
        for (i, &(id, offset)) in chunk_entries.iter().enumerate() {
            let end = chunk_entries
                .get(i + 1)
                .map(|&(_, next)| next)
                .unwrap_or(trailer_start);
            let len = end - offset;
            let duplicate = seen.contains(&id);
            let kind = if duplicate {
                SegKind::IgnoredDuplicate
            } else {
                seen.push(id);
                match id {
                    CHUNK_OID_FANOUT => SegKind::OidFanout,
                    CHUNK_OID_LOOKUP => SegKind::OidLookup,
                    CHUNK_COMMIT_DATA => SegKind::CommitData,
                    CHUNK_EXTRA_EDGES => SegKind::ExtraEdges,
                    CHUNK_BLOOM_INDEX => SegKind::BloomIndex,
                    CHUNK_BLOOM_DATA => SegKind::BloomData,
                    _ => unreachable!("unknown chunks rejected while reading the TOC"),
                }
            };
            sink.event(Event::ChunkInfo {
                id,
                offset,
                len,
                duplicate_ignored: duplicate,
            });
            self.segments.push(Segment { offset, len, kind });
        }
        for required in [CHUNK_OID_FANOUT, CHUNK_OID_LOOKUP, CHUNK_COMMIT_DATA] {
            if !seen.contains(&required) {
                return self.err(trailer_start, ErrorKind::MissingChunk(required));
            }
        }
        Ok(())
    }

    /// Wraps the segment state machine and feeds every consumed byte to the
    /// trailer checksum in one contiguous run.
    fn parse_segment(&mut self, data: &mut &[u8], sink: &mut impl Sink) -> Result<(), Error> {
        let original: &[u8] = data;
        let result = self.parse_segment_inner(data, sink);
        let consumed = original.len() - data.len();
        if consumed > 0 {
            if let Some(h) = self.hasher.as_mut() {
                h.update(&original[..consumed]);
            }
        }
        result
    }

    fn parse_segment_inner(&mut self, data: &mut &[u8], sink: &mut impl Sink) -> Result<(), Error> {
        loop {
            if self.seg_idx >= self.segments.len() {
                // All chunks consumed; feed() moves us into the trailer.
                return Ok(());
            }
            let seg = self.segments[self.seg_idx];
            if self.seg_remaining == 0 && self.pos < seg.offset {
                // Gap between chunks (or before the first): skip, but hash.
                let take = ((seg.offset - self.pos) as usize).min(data.len());
                self.skip_bytes(data, take);
                if data.is_empty() {
                    return Ok(());
                }
                continue;
            }
            if self.seg_remaining == 0 {
                self.begin_segment(seg)?;
                if self.seg_remaining == 0 {
                    // Zero-length segment (e.g. empty EDGE chunk).
                    self.end_segment(seg)?;
                    self.seg_idx += 1;
                    continue;
                }
            }
            match seg.kind {
                SegKind::OidFanout => self.parse_fanout_word(data, sink)?,
                SegKind::OidLookup => self.parse_oid_record(data, sink)?,
                SegKind::CommitData => self.parse_commit_record(data, sink)?,
                SegKind::ExtraEdges => self.parse_edge_word(data, sink)?,
                SegKind::BloomIndex | SegKind::BloomData | SegKind::IgnoredDuplicate => {
                    let take = (self.seg_remaining as usize).min(data.len());
                    self.seg_remaining -= take as u64;
                    self.skip_bytes(data, take);
                }
            }
            if self.seg_remaining == 0 {
                self.end_segment(seg)?;
                self.seg_idx += 1;
            }
            if data.is_empty() {
                return Ok(());
            }
        }
    }

    fn begin_segment(&mut self, seg: Segment) -> Result<(), Error> {
        self.seg_remaining = seg.len;
        self.record_index = 0;
        match seg.kind {
            SegKind::OidFanout => {
                if seg.len != FANOUT_LEN {
                    return self.err(
                        seg.offset,
                        ErrorKind::BadChunkLength {
                            id: CHUNK_OID_FANOUT,
                            expected: FANOUT_LEN,
                            actual: seg.len,
                        },
                    );
                }
                self.fanout_prev = 0;
                self.fanout_bucket = 0;
            }
            SegKind::OidLookup => {
                let n = self.require_fanout(seg)?;
                let expected = n as u64 * self.algo.digest_len() as u64;
                if seg.len != expected {
                    return self.err(
                        seg.offset,
                        ErrorKind::BadChunkLength {
                            id: CHUNK_OID_LOOKUP,
                            expected,
                            actual: seg.len,
                        },
                    );
                }
            }
            SegKind::CommitData => {
                let n = self.require_fanout(seg)?;
                let expected = n as u64 * (self.algo.digest_len() as u64 + 16);
                if seg.len != expected {
                    return self.err(
                        seg.offset,
                        ErrorKind::BadChunkLength {
                            id: CHUNK_COMMIT_DATA,
                            expected,
                            actual: seg.len,
                        },
                    );
                }
            }
            SegKind::ExtraEdges => {
                if self.num_commits.is_none() {
                    return self.err(seg.offset, ErrorKind::ChunkOutOfOrder(CHUNK_EXTRA_EDGES));
                }
                if !seg.len.is_multiple_of(4) {
                    return self.err(
                        seg.offset,
                        ErrorKind::BadChunkLength {
                            id: CHUNK_EXTRA_EDGES,
                            expected: seg.len / 4 * 4,
                            actual: seg.len,
                        },
                    );
                }
                self.edge_cursor = 0;
                self.edge_active = false;
            }
            SegKind::BloomIndex => {
                let n = self.require_fanout(seg)?;
                let expected = n as u64 * 4;
                if seg.len != expected {
                    return self.err(
                        seg.offset,
                        ErrorKind::BadChunkLength {
                            id: CHUNK_BLOOM_INDEX,
                            expected,
                            actual: seg.len,
                        },
                    );
                }
            }
            SegKind::BloomData | SegKind::IgnoredDuplicate => {}
        }
        Ok(())
    }

    /// Like [`Parser::fill`], but accounts bytes against the current segment.
    fn fill_segment(&mut self, data: &mut &[u8], n: usize) -> bool {
        let before = data.len();
        let full = self.fill(data, n);
        self.seg_remaining -= (before - data.len()) as u64;
        full
    }

    fn parse_fanout_word(&mut self, data: &mut &[u8], sink: &mut impl Sink) -> Result<(), Error> {
        if self.fill_segment(data, 4) {
            let word_offset = self.pos - 4;
            let rec: [u8; 4] = self.take_record();
            let count = u32::from_be_bytes(rec);
            let bucket = self.fanout_bucket as u8;
            if count < self.fanout_prev {
                return self.err(word_offset, ErrorKind::BadFanout { bucket });
            }
            self.fanout_prev = count;
            self.fanout_bucket += 1;
            sink.event(Event::Fanout {
                bucket,
                cumulative: count,
            });
            if self.fanout_bucket == 256 {
                self.num_commits = Some(count);
            }
        }
        Ok(())
    }

    fn parse_oid_record(&mut self, data: &mut &[u8], sink: &mut impl Sink) -> Result<(), Error> {
        let n = self.algo.digest_len();
        if self.fill_segment(data, n) {
            let oid = Oid::from_slice(&self.rec[..n]);
            self.rec_len = 0;
            let index = self.record_index;
            self.record_index += 1;
            sink.event(Event::Oid { index, oid });
        }
        Ok(())
    }

    fn check_parent_pos(&self, commit: u32, pos: u32, offset: u64) -> Result<Parent, Error> {
        let n = self.num_commits.expect("fanout is parsed before CDAT");
        if pos >= n {
            return self.err(
                offset,
                ErrorKind::ParentOutOfRange {
                    commit,
                    position: pos,
                },
            );
        }
        if pos == commit {
            return self.err(offset, ErrorKind::SelfParent { commit });
        }
        Ok(Parent::Position(pos))
    }

    fn parse_commit_record(&mut self, data: &mut &[u8], sink: &mut impl Sink) -> Result<(), Error> {
        let hash_len = self.algo.digest_len();
        let n = hash_len + 16;
        if self.fill_segment(data, n) {
            let rec_start = self.pos - n as u64;
            let mut rec = [0u8; MAX_RECORD];
            rec[..n].copy_from_slice(&self.rec[..n]);
            self.rec_len = 0;
            let index = self.record_index;
            self.record_index += 1;

            let tree = Oid::from_slice(&rec[..hash_len]);
            let be32 = |at: usize| u32::from_be_bytes(rec[at..at + 4].try_into().expect("4 bytes"));
            let raw_p1 = be32(hash_len);
            let raw_p2 = be32(hash_len + 4);
            let gen_word = be32(hash_len + 8);
            let time_word = be32(hash_len + 12);
            let generation = gen_word >> 2;
            let commit_time = ((gen_word & 0x3) as u64) << 32 | time_word as u64;

            let p1_offset = rec_start + hash_len as u64;
            let p2_offset = p1_offset + 4;
            let parent1 = match raw_p1 {
                NO_PARENT => Parent::None,
                p if p & OCTOPUS_FLAG != 0 => {
                    return self.err(p1_offset, ErrorKind::OctopusInFirstParent { commit: index });
                }
                p => self.check_parent_pos(index, p, p1_offset)?,
            };
            let parent2 = match raw_p2 {
                NO_PARENT => Parent::None,
                p if p & OCTOPUS_FLAG != 0 => {
                    let edge_offset = p & !OCTOPUS_FLAG;
                    if let Some(last) = self.last_edge_offset {
                        if edge_offset < last {
                            return self.err(
                                p2_offset,
                                ErrorKind::EdgeOffsetMisaligned {
                                    commit: index,
                                    expected: last as u64,
                                    actual: edge_offset as u64,
                                },
                            );
                        }
                    }
                    self.last_edge_offset = Some(edge_offset);
                    self.pending_octopus.push_back((index, edge_offset));
                    Parent::Octopus { edge_offset }
                }
                p => self.check_parent_pos(index, p, p2_offset)?,
            };

            sink.event(Event::Commit {
                index,
                tree,
                parent1,
                parent2,
                generation,
                commit_time,
            });
        }
        Ok(())
    }

    fn parse_edge_word(&mut self, data: &mut &[u8], sink: &mut impl Sink) -> Result<(), Error> {
        if self.fill_segment(data, 4) {
            let word_offset = self.pos - 4;
            let rec: [u8; 4] = self.take_record();
            let word = u32::from_be_bytes(rec);

            if !self.edge_active {
                let Some(&(commit, edge_offset)) = self.pending_octopus.front() else {
                    return self.err(word_offset, ErrorKind::DanglingEdgeData);
                };
                if edge_offset as u64 != self.edge_cursor {
                    return self.err(
                        word_offset,
                        ErrorKind::EdgeOffsetMisaligned {
                            commit,
                            expected: edge_offset as u64,
                            actual: self.edge_cursor,
                        },
                    );
                }
                self.edge_active = true;
            }

            self.edge_cursor += 4;
            if word == NO_PARENT {
                self.edge_active = false;
                self.pending_octopus.pop_front();
                return Ok(());
            }
            let (commit, _) = *self.pending_octopus.front().expect("active edge target");
            let n = self.num_commits.expect("fanout is parsed before EDGE");
            if word >= n {
                return self.err(
                    word_offset,
                    ErrorKind::ParentOutOfRange {
                        commit,
                        position: word,
                    },
                );
            }
            if word == commit {
                return self.err(word_offset, ErrorKind::SelfParent { commit });
            }
            sink.event(Event::ExtraParent {
                commit_index: commit,
                position: word,
            });
        }
        Ok(())
    }

    fn require_fanout(&self, seg: Segment) -> Result<u32, Error> {
        match self.num_commits {
            Some(n) => Ok(n),
            None => {
                let id = match seg.kind {
                    SegKind::OidLookup => CHUNK_OID_LOOKUP,
                    SegKind::CommitData => CHUNK_COMMIT_DATA,
                    SegKind::BloomIndex => CHUNK_BLOOM_INDEX,
                    _ => unreachable!(),
                };
                Err(Error {
                    offset: seg.offset,
                    kind: ErrorKind::ChunkOutOfOrder(id),
                })
            }
        }
    }

    fn end_segment(&mut self, seg: Segment) -> Result<(), Error> {
        let end_offset = seg.offset + seg.len;
        if seg.kind == SegKind::ExtraEdges {
            if self.edge_active {
                let (commit, _) = *self.pending_octopus.front().expect("active edge target");
                return self.err(end_offset, ErrorKind::UnresolvedOctopus { commit });
            }
            if let Some(&(commit, _)) = self.pending_octopus.front() {
                return self.err(end_offset, ErrorKind::UnresolvedOctopus { commit });
            }
        }
        Ok(())
    }

    fn enter_trailer(&mut self) -> Result<(), Error> {
        if let Some(&(commit, _)) = self.pending_octopus.front() {
            return self.err(self.pos, ErrorKind::UnresolvedOctopus { commit });
        }
        self.state = State::Trailer;
        Ok(())
    }
}
