//! Builds synthetic commit-graph files (valid or deliberately corrupted)
//! for exercising the streaming parser.

use commit_graph_stream::{HashAlgo, Hasher};

pub const NO_PARENT: u32 = 0xFFFF_FFFF;
pub const OCTOPUS_FLAG: u32 = 0x8000_0000;

#[derive(Clone)]
pub struct CommitSpec {
    /// Parent commits by original (unsorted) index, in order.
    pub parents: Vec<usize>,
    pub generation: u32,
    pub commit_time: u64,
}

#[allow(dead_code)]
pub struct Layout {
    pub hash_len: usize,
    /// (chunk id, offset, len) in file order, excluding the terminator.
    pub chunks: Vec<([u8; 4], usize, usize)>,
    pub trailer: usize,
    pub num_commits: usize,
    /// Oids in sorted (file) order.
    pub oids: Vec<Vec<u8>>,
    /// Maps sorted position -> original spec index.
    pub order: Vec<usize>,
}

fn oid_for(algo: HashAlgo, tag: &str, i: usize) -> Vec<u8> {
    let msg = format!("{tag}-{i}");
    let d = Hasher::digest(algo, msg.as_bytes());
    d[..algo.digest_len()].to_vec()
}

/// Builds the chunk bodies for a graph of `commits`. Parents are remapped
/// to positions in oid-sorted order, mirroring how Git writes the file.
#[allow(clippy::type_complexity)]
pub fn chunk_parts(
    algo: HashAlgo,
    commits: &[CommitSpec],
    bloom: bool,
) -> (Vec<([u8; 4], Vec<u8>)>, Vec<Vec<u8>>, Vec<usize>) {
    let hash_len = algo.digest_len();
    let n = commits.len();
    let oids: Vec<Vec<u8>> = (0..n).map(|i| oid_for(algo, "oid", i)).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| oids[a].cmp(&oids[b]));
    let mut pos_of = vec![0usize; n];
    for (pos, &orig) in order.iter().enumerate() {
        pos_of[orig] = pos;
    }

    let mut fanout = [0u32; 256];
    for &orig in &order {
        fanout[oids[orig][0] as usize] += 1;
    }
    let mut oidf = Vec::with_capacity(1024);
    let mut cumulative = 0u32;
    for count in fanout {
        cumulative += count;
        oidf.extend_from_slice(&cumulative.to_be_bytes());
    }

    let mut oidl = Vec::with_capacity(n * hash_len);
    for &orig in &order {
        oidl.extend_from_slice(&oids[orig]);
    }

    let mut cdat = Vec::with_capacity(n * (hash_len + 16));
    let mut edge = Vec::new();
    for &orig in &order {
        let spec = &commits[orig];
        cdat.extend_from_slice(&oid_for(algo, "tree", orig));
        let parents: Vec<u32> = spec.parents.iter().map(|&p| pos_of[p] as u32).collect();
        let p1 = parents.first().copied().unwrap_or(NO_PARENT);
        let p2 = match parents.len() {
            0 | 1 => NO_PARENT,
            2 => parents[1],
            _ => {
                let offset = edge.len() as u32;
                for &p in &parents[1..] {
                    edge.extend_from_slice(&p.to_be_bytes());
                }
                edge.extend_from_slice(&NO_PARENT.to_be_bytes());
                OCTOPUS_FLAG | offset
            }
        };
        cdat.extend_from_slice(&p1.to_be_bytes());
        cdat.extend_from_slice(&p2.to_be_bytes());
        let gen_word = (spec.generation << 2) | ((spec.commit_time >> 32) as u32 & 0x3);
        cdat.extend_from_slice(&gen_word.to_be_bytes());
        cdat.extend_from_slice(&(spec.commit_time as u32).to_be_bytes());
    }

    let mut parts: Vec<([u8; 4], Vec<u8>)> =
        vec![(*b"OIDF", oidf), (*b"OIDL", oidl), (*b"CDAT", cdat)];
    if !edge.is_empty() {
        parts.push((*b"EDGE", edge));
    }
    if bloom {
        let mut bidx = Vec::with_capacity(n * 4);
        for i in 0..n as u32 {
            bidx.extend_from_slice(&(i * 8).to_be_bytes());
        }
        parts.push((*b"BIDX", bidx));
        parts.push((*b"BDAT", vec![0xAB; 64]));
    }
    let sorted_oids: Vec<Vec<u8>> = order.iter().map(|&orig| oids[orig].clone()).collect();
    (parts, sorted_oids, order)
}

/// Assembles header, TOC, chunk bodies and the trailer checksum.
pub fn assemble(algo: HashAlgo, parts: &[([u8; 4], Vec<u8>)]) -> (Vec<u8>, Layout) {
    let hash_len = algo.digest_len();
    let num_chunks = parts.len();
    let toc_len = (num_chunks + 1) * 12;
    let mut offset = 8 + toc_len;
    let mut chunks = Vec::new();
    let mut entries = Vec::new();
    for (id, body) in parts {
        entries.push((*id, offset as u64));
        chunks.push((*id, offset, body.len()));
        offset += body.len();
    }
    entries.push(([0; 4], offset as u64));

    let mut out = Vec::with_capacity(offset + hash_len);
    out.extend_from_slice(b"CGPH");
    out.push(1);
    out.push(algo.id());
    out.push(num_chunks as u8);
    out.push(0);
    for (id, off) in &entries {
        out.extend_from_slice(id);
        out.extend_from_slice(&off.to_be_bytes());
    }
    for (_, body) in parts {
        out.extend_from_slice(body);
    }
    let trailer = out.len();
    let digest = Hasher::digest(algo, &out);
    out.extend_from_slice(&digest[..hash_len]);

    let num_commits = parts
        .iter()
        .find(|(id, _)| id == b"OIDF")
        .map(|(_, body)| u32::from_be_bytes(body[1020..1024].try_into().unwrap()) as usize)
        .unwrap_or(0);
    (
        out,
        Layout {
            hash_len,
            chunks,
            trailer,
            num_commits,
            oids: Vec::new(),
            order: Vec::new(),
        },
    )
}

/// Full valid graph plus layout metadata including sorted oids.
pub fn build_graph(algo: HashAlgo, commits: &[CommitSpec], bloom: bool) -> (Vec<u8>, Layout) {
    let (parts, oids, order) = chunk_parts(algo, commits, bloom);
    let (bytes, mut layout) = assemble(algo, &parts);
    layout.oids = oids;
    layout.order = order;
    (bytes, layout)
}

/// A deterministic commit history: `n` commits, commit `i` parents back to
/// `i-1` and (for merges) `i/2`; every `octopus_every`-th commit gains a
/// third and fourth parent.
pub fn history(n: usize, octopus_every: usize) -> Vec<CommitSpec> {
    (0..n)
        .map(|i| {
            let mut parents = Vec::new();
            if i > 0 {
                parents.push(i - 1);
            }
            if i >= 4 && i % 3 == 0 {
                parents.push(i / 2);
            }
            if octopus_every > 0 && i >= 8 && i % octopus_every == 0 {
                parents.push(i / 3);
                parents.push(i / 4);
            }
            CommitSpec {
                parents,
                generation: (i as u32 % 1000) + 1,
                commit_time: 1_700_000_000 + i as u64,
            }
        })
        .collect()
}
