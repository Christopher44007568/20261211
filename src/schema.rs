use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

use smallvec::SmallVec;

use crate::{ErrorKind, ParseError, PathSegment};

#[derive(Clone, Debug)]
pub(crate) struct Key<'a> {
    pub text: KeyText<'a>,
    pub offset: u64,
}

#[derive(Clone, Debug)]
pub(crate) enum KeyText<'a> {
    Borrowed(&'a str),
    Owned(String),
}

impl KeyText<'_> {
    pub(crate) fn as_str(&self) -> &str {
        match self {
            Self::Borrowed(text) => text,
            Self::Owned(text) => text,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Origin {
    Root,
    ImplicitHeader,
    ExplicitHeader,
    Dotted,
}

#[derive(Debug)]
struct Table {
    origin: Origin,
    // Boxed so tables with no sub-tables pay one pointer instead of HashMap's inline state.
    #[allow(clippy::box_collection)]
    tables: Option<Box<HashMap<Arc<str>, Node, FastBuild>>>,
    values: Values,
}

impl Table {
    fn new(origin: Origin) -> Self {
        Self {
            origin,
            tables: None,
            values: Values::default(),
        }
    }

    fn approx_bytes(&self) -> usize {
        let mut total = std::mem::size_of::<Table>();
        if let Some(tables) = &self.tables {
            total = total.saturating_add(std::mem::size_of::<HashMap<Arc<str>, Node, FastBuild>>());
            total = total.saturating_add(
                tables
                    .capacity()
                    .saturating_mul(std::mem::size_of::<(Arc<str>, Node)>()),
            );
            for (key, node) in tables.iter() {
                total = total.saturating_add(key.len());
                total = total.saturating_add(node.approx_bytes());
            }
        }
        total = total.saturating_add(self.values.heap_bytes());
        total
    }

    fn tables_mut(&mut self) -> &mut HashMap<Arc<str>, Node, FastBuild> {
        self.tables
            .get_or_insert_with(|| Box::new(HashMap::default()))
            .as_mut()
    }
}

#[derive(Debug, Default)]
struct Values {
    inline: [u128; 6],
    len: usize,
    #[allow(clippy::box_collection)]
    overflow: Option<Box<HashSet<u128, FastBuild>>>,
}

impl Values {
    fn contains(&self, value: &u128) -> bool {
        let inline_len = self.len.min(self.inline.len());
        self.inline[..inline_len].contains(value)
            || self
                .overflow
                .as_ref()
                .is_some_and(|overflow| overflow.contains(value))
    }

    fn insert(&mut self, value: u128) {
        if self.len < self.inline.len() {
            self.inline[self.len] = value;
            self.len += 1;
        } else {
            self.overflow
                .get_or_insert_with(|| Box::new(HashSet::default()))
                .insert(value);
            self.len += 1;
        }
    }

    fn heap_bytes(&self) -> usize {
        self.overflow
            .as_ref()
            .map(|overflow| {
                std::mem::size_of::<HashSet<u128, FastBuild>>()
                    + overflow.capacity() * std::mem::size_of::<u128>()
            })
            .unwrap_or(0)
    }
}

#[derive(Debug)]
enum Node {
    Table(Table),
    ArrayTable(ArrayNamespace),
}

impl Node {
    fn approx_bytes(&self) -> usize {
        match self {
            Self::Table(table) => table.approx_bytes(),
            Self::ArrayTable(namespace) => namespace.approx_bytes(),
        }
    }
}

/// Compact array-table namespace.
///
/// TOML headers resolve an array-table key to its most recently appended
/// element.  Earlier elements are still represented by `count` for path
/// indices, but their field namespaces are no longer reachable from a later
/// header or assignment and can be replaced when the next element is opened.
#[derive(Debug)]
struct ArrayNamespace {
    count: usize,
    latest: Table,
}

impl ArrayNamespace {
    fn first() -> Self {
        Self {
            count: 1,
            latest: Table::new(Origin::ExplicitHeader),
        }
    }

    fn append_explicit(&mut self) -> usize {
        let index = self.count;
        self.count += 1;
        self.latest = Table::new(Origin::ExplicitHeader);
        index
    }

    fn latest_index(&self) -> usize {
        self.count.saturating_sub(1)
    }

    fn approx_bytes(&self) -> usize {
        std::mem::size_of::<ArrayNamespace>() + self.latest.approx_bytes()
    }
}

pub(crate) struct Schema {
    root: Table,
    current: SmallVec<[PathSegment; 3]>,
}

impl Schema {
    pub(crate) fn new() -> Self {
        Self {
            root: Table::new(Origin::Root),
            current: SmallVec::new(),
        }
    }

    pub(crate) fn approx_bytes(&self) -> usize {
        self.root.approx_bytes()
    }

    pub(crate) fn enter_header(&mut self, keys: &[Key<'_>], array: bool) -> Result<(), ParseError> {
        let (last, parents) = keys.split_last().expect("header key path is never empty");
        let mut path = SmallVec::with_capacity(keys.len() * 2);
        let table = walk_parent(&mut self.root, parents, &mut path)?;
        let last_text = last.text.as_str();
        let fingerprint = fingerprint(last_text);
        if table.values.contains(&fingerprint) {
            return Err(conflict(
                last.offset,
                format!("table `{last_text}` conflicts with an existing value"),
            ));
        }

        if array {
            let existing_key = table
                .tables
                .as_ref()
                .and_then(|tables| tables.get_key_value(last_text))
                .map(|(key, _)| key.clone());
            match table.tables_mut().get_mut(last_text) {
                None => {
                    let key = Arc::<str>::from(last_text);
                    table
                        .tables_mut()
                        .insert(key.clone(), Node::ArrayTable(ArrayNamespace::first()));
                    path.push(PathSegment::Key(key));
                    path.push(PathSegment::Index(0));
                }
                Some(Node::ArrayTable(namespace)) => {
                    let key = existing_key.expect("array table key exists");
                    let index = namespace.append_explicit();
                    path.push(PathSegment::Key(key));
                    path.push(PathSegment::Index(index));
                }
                Some(_) => {
                    return Err(conflict(
                        last.offset,
                        format!("array table `{last_text}` conflicts with an existing key"),
                    ));
                }
            }
        } else {
            let existing_key = table
                .tables
                .as_ref()
                .and_then(|tables| tables.get_key_value(last_text))
                .map(|(key, _)| key.clone());
            match table.tables_mut().get_mut(last_text) {
                None => {
                    let key = Arc::<str>::from(last_text);
                    table
                        .tables_mut()
                        .insert(key.clone(), Node::Table(Table::new(Origin::ExplicitHeader)));
                    path.push(PathSegment::Key(key));
                }
                Some(Node::Table(existing)) if existing.origin == Origin::ImplicitHeader => {
                    existing.origin = Origin::ExplicitHeader;
                    let key = existing_key.expect("table key exists");
                    path.push(PathSegment::Key(key));
                }
                Some(Node::Table(existing)) => {
                    let detail = match existing.origin {
                        Origin::Dotted => "created by a dotted key",
                        Origin::ExplicitHeader => "already defined",
                        Origin::Root | Origin::ImplicitHeader => "conflicts",
                    };
                    return Err(conflict(
                        last.offset,
                        format!("table `{last_text}` {detail}"),
                    ));
                }
                Some(_) => {
                    return Err(conflict(
                        last.offset,
                        format!("table `{last_text}` conflicts with an existing value"),
                    ));
                }
            }
        }

        self.current = path;
        Ok(())
    }

    /// Resolve a (possibly dotted) assignment and return its absolute path.
    pub(crate) fn assign(
        &mut self,
        keys: &[Key<'_>],
    ) -> Result<SmallVec<[PathSegment; 3]>, ParseError> {
        let (last, parents) = keys
            .split_last()
            .expect("assignment key path is never empty");
        let mut path = self.current.clone();
        let table = walk_dotted(self.current_table_mut(), parents, &mut path)?;

        let last_text = last.text.as_str();
        let fingerprint = fingerprint(last_text);
        if table.values.contains(&fingerprint)
            || table
                .tables
                .as_ref()
                .is_some_and(|tables| tables.contains_key(last_text))
        {
            return Err(ParseError::new(
                ErrorKind::DuplicateKey,
                last.offset,
                format!("duplicate key `{last_text}`"),
            ));
        }
        table.values.insert(fingerprint);
        path.push(PathSegment::Key(Arc::from(last_text)));
        Ok(path)
    }

    fn current_table_mut(&mut self) -> &mut Table {
        let mut table = &mut self.root;
        let mut index = 0;
        while index < self.current.len() {
            let PathSegment::Key(key) = &self.current[index] else {
                unreachable!("array indices immediately follow their key");
            };
            match table
                .tables
                .as_mut()
                .and_then(|tables| tables.get_mut(key))
                .expect("current path names an existing key")
            {
                Node::Table(child) => {
                    table = child;
                    index += 1;
                }
                Node::ArrayTable(namespace) => {
                    let Some(PathSegment::Index(element)) = self.current.get(index + 1) else {
                        unreachable!("array table path has an element index");
                    };
                    let _ = element;
                    table = &mut namespace.latest;
                    index += 2;
                }
            }
        }
        table
    }
}

fn conflict(offset: u64, message: impl Into<String>) -> ParseError {
    ParseError::new(ErrorKind::TableConflict, offset, message)
}

fn walk_parent<'a>(
    table: &'a mut Table,
    parents: &[Key<'_>],
    path: &mut SmallVec<[PathSegment; 3]>,
) -> Result<&'a mut Table, ParseError> {
    let Some((key, rest)) = parents.split_first() else {
        return Ok(table);
    };
    let key_text = key.text.as_str();
    if table.values.contains(&fingerprint(key_text)) {
        return Err(conflict(
            key.offset,
            format!("key `{key_text}` is already a value"),
        ));
    }
    let path_key = if let Some(stored) = table
        .tables
        .as_ref()
        .and_then(|tables| tables.get_key_value(key_text))
    {
        stored.0.clone()
    } else {
        let stored = Arc::<str>::from(key_text);
        table.tables_mut().insert(
            stored.clone(),
            Node::Table(Table::new(Origin::ImplicitHeader)),
        );
        stored
    };
    path.push(PathSegment::Key(path_key.clone()));
    match table.tables_mut().get_mut(&path_key).expect("table exists") {
        Node::Table(child) => walk_parent(child, rest, path),
        Node::ArrayTable(namespace) => {
            let index = namespace.latest_index();
            path.push(PathSegment::Index(index));
            walk_parent(&mut namespace.latest, rest, path)
        }
    }
}

fn walk_dotted<'a>(
    table: &'a mut Table,
    parents: &[Key<'_>],
    path: &mut SmallVec<[PathSegment; 3]>,
) -> Result<&'a mut Table, ParseError> {
    let Some((key, rest)) = parents.split_first() else {
        return Ok(table);
    };
    let key_text = key.text.as_str();
    if table.values.contains(&fingerprint(key_text)) {
        return Err(conflict(
            key.offset,
            format!("key `{key_text}` is already a value"),
        ));
    }
    let path_key = if let Some(stored) = table
        .tables
        .as_ref()
        .and_then(|tables| tables.get_key_value(key_text))
    {
        stored.0.clone()
    } else {
        let stored = Arc::<str>::from(key_text);
        table
            .tables_mut()
            .insert(stored.clone(), Node::Table(Table::new(Origin::Dotted)));
        stored
    };
    path.push(PathSegment::Key(path_key.clone()));
    match table.tables_mut().get_mut(&path_key).expect("table exists") {
        Node::Table(child) => walk_dotted(child, rest, path),
        Node::ArrayTable(namespace) => {
            let index = namespace.latest_index();
            path.push(PathSegment::Index(index));
            walk_dotted(&mut namespace.latest, rest, path)
        }
    }
}

#[derive(Default)]
struct FastHasher(u64);

impl Hasher for FastHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut hash = self.0 ^ 0x9e37_79b9_7f4a_7c15;
        let mut index = 0;
        while index + 8 <= bytes.len() {
            let word = u64::from_le_bytes(
                bytes[index..index + 8]
                    .try_into()
                    .expect("eight-byte slice"),
            );
            hash = (hash.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
            index += 8;
        }
        for byte in &bytes[index..] {
            hash = (hash.rotate_left(5) ^ u64::from(*byte)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        self.0 = hash;
    }

    fn write_u128(&mut self, value: u128) {
        self.0 = (value as u64) ^ ((value >> 64) as u64).rotate_left(29);
    }
}

type FastBuild = BuildHasherDefault<FastHasher>;

fn fingerprint(text: &str) -> u128 {
    let mut first = 0xcbf2_9ce4_8422_2325u64;
    let mut second = 0x8422_2325_cbf2_9ce4u64;
    for byte in text.bytes() {
        first ^= u64::from(byte);
        first = first.wrapping_mul(0x100_0000_01b3);
        second = (second.rotate_left(7) ^ u64::from(byte)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    (u128::from(first) << 64) | u128::from(second)
}
