use std::cmp::Ordering;
use std::ops::{Deref, DerefMut};

type PageId = u32;

const PAGE_SIZE: usize = 128;
const NULL_PAGE_ID: u32 = u32::MAX;
const PAGE_HEADER_SIZE: usize = 24;
const SLOT_SIZE: usize = 8;

#[derive(Debug, Clone, Copy)]
#[repr(align(64))]
struct RawPage([u8; PAGE_SIZE]);

impl RawPage {
    fn new() -> Self {
        Self([0u8; PAGE_SIZE])
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(u8)]
enum PageType {
    Invalid = 0,
    Internal = 1,
    Leaf = 2,
    Free = 3,
}

impl From<u8> for PageType {
    fn from(value: u8) -> Self {
        match value {
            0 => PageType::Invalid,
            1 => PageType::Internal,
            2 => PageType::Leaf,
            3 => PageType::Free,
            _ => PageType::Invalid,
        }
    }
}

#[derive(Debug, thiserror::Error)]
enum PageHeaderError {
    #[error("failed to read header")]
    FailedToReadHeader,
    #[error("magic number is invalid")]
    InvalidMagicNumber,
    #[error("page is invalid")]
    InvalidPageType,
}

struct PageHeader {
    magic: [u8; 3],         // 3bytes
    page_type: PageType,    // 1bytes
    next_page: PageId,      // 4bytes
    previous_page: PageId,  // 4bytes
    slot_count: u16,        // 2bytes
    free_start: u16,        // 2bytes
    free_end: u16,          // 2bytes
    leftmost_child: PageId, // 4bytes
    _reserved: [u8; 2],     // 2bytes reserved
}

impl PageHeader {
    fn new(page_type: PageType) -> Self {
        Self {
            magic: *b"BTP",
            page_type,
            next_page: NULL_PAGE_ID,
            previous_page: NULL_PAGE_ID,
            slot_count: 0,
            free_start: PAGE_HEADER_SIZE as u16,
            free_end: PAGE_SIZE as u16,
            leftmost_child: NULL_PAGE_ID,
            _reserved: [0u8; 2],
        }
    }

    fn write(&self, buf: &mut RawPage) {
        buf.0[0..3].copy_from_slice(&self.magic);
        buf.0[3] = self.page_type as u8;
        buf.0[4..8].copy_from_slice(&self.next_page.to_le_bytes());
        buf.0[8..12].copy_from_slice(&self.previous_page.to_le_bytes());
        buf.0[12..14].copy_from_slice(&self.slot_count.to_le_bytes());
        buf.0[14..16].copy_from_slice(&self.free_start.to_le_bytes());
        buf.0[16..18].copy_from_slice(&self.free_end.to_le_bytes());
        buf.0[18..22].copy_from_slice(&self.leftmost_child.to_le_bytes());
        buf.0[22..24].copy_from_slice(&self._reserved);
    }

    fn read(buf: &RawPage) -> Result<Self, PageHeaderError> {
        let magic: [u8; 3] = buf.0[0..3]
            .try_into()
            .map_err(|_| PageHeaderError::FailedToReadHeader)?;

        if magic != *b"BTP" {
            return Err(PageHeaderError::InvalidMagicNumber);
        }

        let page_type = PageType::from(buf.0[3]);

        if page_type == PageType::Invalid {
            return Err(PageHeaderError::InvalidPageType);
        }

        Ok(Self {
            magic,
            page_type,
            next_page: u32::from_le_bytes(
                buf.0[4..8]
                    .try_into()
                    .map_err(|_| PageHeaderError::FailedToReadHeader)?,
            ),
            previous_page: u32::from_le_bytes(
                buf.0[8..12]
                    .try_into()
                    .map_err(|_| PageHeaderError::FailedToReadHeader)?,
            ),
            slot_count: u16::from_le_bytes(
                buf.0[12..14]
                    .try_into()
                    .map_err(|_| PageHeaderError::FailedToReadHeader)?,
            ),
            free_start: u16::from_le_bytes(
                buf.0[14..16]
                    .try_into()
                    .map_err(|_| PageHeaderError::FailedToReadHeader)?,
            ),
            free_end: u16::from_le_bytes(
                buf.0[16..18]
                    .try_into()
                    .map_err(|_| PageHeaderError::FailedToReadHeader)?,
            ),
            leftmost_child: PageId::from_le_bytes(
                buf.0[18..22]
                    .try_into()
                    .map_err(|_| PageHeaderError::FailedToReadHeader)?,
            ),
            _reserved: buf.0[22..24]
                .try_into()
                .map_err(|_| PageHeaderError::FailedToReadHeader)?,
        })
    }

    fn set_page_type(buf: &mut RawPage, page_type: PageType) {
        buf.0[3] = page_type as u8;
    }
}

struct PageArena {
    pages: Vec<RawPage>,
    freelist: Vec<PageId>,
}

impl PageArena {
    fn new() -> Self {
        Self {
            pages: Vec::new(),
            freelist: Vec::new(),
        }
    }

    fn alloc(&mut self, page_type: PageType) -> PageId {
        assert!(
            page_type == PageType::Leaf || page_type == PageType::Internal,
            "can only allocate Leaf or Internal pages"
        );

        let header = PageHeader::new(page_type);

        if let Some(id) = self.freelist.pop() {
            let page = self.get_mut(id);

            assert_eq!(
                PageType::from(page.0[3]),
                PageType::Free,
                "corrupt freelist entry {id}"
            );

            assert_ne!(
                header.page_type,
                PageType::Free,
                "double free on page id {id}"
            );

            #[cfg(debug_assertions)]
            page.0.fill(0);
            header.write(page);
            return id;
        }

        let page_id = self.pages.len() as PageId;
        assert_ne!(page_id, NULL_PAGE_ID, "page_id collided with NULL_PAGE_ID");

        let mut page = RawPage::new();
        header.write(&mut page);
        self.pages.push(page);

        page_id
    }

    fn get(&self, id: PageId) -> &RawPage {
        &self.pages[id as usize]
    }

    fn get_mut(&mut self, id: PageId) -> &mut RawPage {
        &mut self.pages[id as usize]
    }

    fn get_two_mut(&mut self, a: PageId, b: PageId) -> (&mut RawPage, &mut RawPage) {
        assert_ne!(a, b, "page id must be different");

        let a = a as usize;
        let b = b as usize;

        if a < b {
            let (left, right) = self.pages.split_at_mut(b);
            (&mut left[a], &mut right[0])
        } else {
            let (left, right) = self.pages.split_at_mut(a);
            (&mut right[0], &mut left[b])
        }
    }

    fn free(&mut self, id: PageId) {
        assert_ne!(id, NULL_PAGE_ID, "cannot free NULL_PAGE_ID");

        let page = self.get_mut(id);
        let header = PageHeader::read(page).unwrap();
        assert_ne!(header.page_type, PageType::Free, "double free on page {id}");

        PageHeader::set_page_type(page, PageType::Free);

        self.freelist.push(id);
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
struct LeafSlot {
    offset: u16,   // 2bytes
    key_len: u16,  // 2bytes
    val_len: u16,  // 2bytes
    flags: u8,     // 1byte
    _reserved: u8, // 1byte
}

impl LeafSlot {
    fn read(buf: &[u8]) -> Self {
        Self {
            offset: u16::from_le_bytes(buf[0..2].try_into().unwrap()),
            key_len: u16::from_le_bytes(buf[2..4].try_into().unwrap()),
            val_len: u16::from_le_bytes(buf[4..6].try_into().unwrap()),
            flags: buf[6],
            _reserved: buf[7],
        }
    }

    fn write(&self, buf: &mut [u8]) {
        buf[0..2].copy_from_slice(&self.offset.to_le_bytes());
        buf[2..4].copy_from_slice(&self.key_len.to_le_bytes());
        buf[4..6].copy_from_slice(&self.val_len.to_le_bytes());
        buf[6] = self.flags;
        buf[7] = self._reserved;
    }
}

struct LeafPage<P>(P);

impl<'a> LeafPage<&'a RawPage> {
    fn into_val(self, key: &[u8]) -> Option<&'a [u8]> {
        let idx = self.binary_search(key).ok()?;
        let slot = self.read_slot(idx);
        let start = slot.offset as usize + slot.key_len as usize;
        let end = start + slot.val_len as usize;
        Some(&(self.0).0[start..end])
    }
}

impl<P: Deref<Target = RawPage>> LeafPage<P> {
    fn open(raw: P) -> Result<Self, PageHeaderError> {
        let header = PageHeader::read(&*raw)?;
        if header.page_type != PageType::Leaf {
            return Err(PageHeaderError::InvalidPageType);
        }

        Ok(Self(raw))
    }

    #[inline]
    fn raw(&self) -> &RawPage {
        &self.0
    }

    fn bytes(&self) -> &[u8; PAGE_SIZE] {
        &self.0.0
    }

    fn header(&self) -> PageHeader {
        PageHeader::read(self.raw()).expect("already validated on open")
    }

    fn slot_count(&self) -> usize {
        self.header().slot_count as usize
    }

    fn free_space(&self) -> usize {
        let header = self.header();
        (header.free_end - header.free_start) as usize
    }

    fn read_slot(&self, idx: usize) -> LeafSlot {
        debug_assert!(idx < self.slot_count());
        let start = PAGE_HEADER_SIZE + idx * SLOT_SIZE;
        LeafSlot::read(&self.bytes()[start..start + SLOT_SIZE])
    }

    fn key_at(&self, idx: usize) -> &[u8] {
        let slot = self.read_slot(idx);
        let start = slot.offset as usize;
        let end = start + slot.key_len as usize;
        &self.bytes()[start..end]
    }

    fn val_at(&self, idx: usize) -> &[u8] {
        let slot = self.read_slot(idx);
        let start = slot.offset as usize + slot.key_len as usize;
        let end = start + slot.val_len as usize;
        &self.bytes()[start..end]
    }

    fn binary_search(&self, key: &[u8]) -> Result<usize, usize> {
        let mut lo = 0;
        let mut hi = self.slot_count();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.key_at(mid).cmp(key) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Ok(mid),
            }
        }
        Err(lo)
    }

    fn get(&self, key: &[u8]) -> Option<&[u8]> {
        self.binary_search(key).ok().map(|idx| self.val_at(idx))
    }
}

impl<P: DerefMut<Target = RawPage>> LeafPage<P> {
    #[inline]
    fn raw_mut(&mut self) -> &mut RawPage {
        &mut self.0
    }

    #[inline]
    fn bytes_mut(&mut self) -> &mut [u8; PAGE_SIZE] {
        &mut self.0.0
    }

    fn write_slot(&mut self, idx: usize, slot: LeafSlot) {
        let start = PAGE_HEADER_SIZE + idx * SLOT_SIZE;
        slot.write(&mut self.bytes_mut()[start..start + SLOT_SIZE]);
    }

    fn insert(&mut self, key: &[u8], val: &[u8]) -> Result<(), PageError> {
        let payload_len = key.len() + val.len();

        match self.binary_search(key) {
            Ok(idx) => {
                let mut slot = self.read_slot(idx);
                let old_val_len = slot.val_len as usize;

                if val.len() <= old_val_len {
                    let val_start = (slot.offset + slot.key_len) as usize;
                    self.bytes_mut()[val_start..val_start + val.len()].copy_from_slice(val);
                    slot.val_len = val.len() as u16;
                    self.write_slot(idx, slot);
                    return Ok(());
                }

                if self.free_space() < payload_len {
                    self.compact();
                    if self.free_space() < payload_len {
                        return Err(PageError::PageFull);
                    }

                    slot = self.read_slot(idx);
                }

                let mut header = self.header();
                let old_free_end = header.free_end as usize;
                let new_free_end = old_free_end - payload_len;

                self.bytes_mut()[new_free_end..new_free_end + key.len()].copy_from_slice(key);
                self.bytes_mut()[new_free_end + key.len()..old_free_end].copy_from_slice(val);

                header.free_end = new_free_end as u16;
                header.write(self.raw_mut());

                slot.offset = new_free_end as u16;
                slot.val_len = val.len() as u16;
                self.write_slot(idx, slot);

                Ok(())
            }
            Err(idx) => {
                let needed = SLOT_SIZE + payload_len;

                if self.free_space() < needed {
                    self.compact();
                    if self.free_space() < needed {
                        return Err(PageError::PageFull);
                    }
                }

                let mut header = self.header();
                let old_free_end = header.free_end as usize;
                let new_free_end = old_free_end - payload_len;

                self.bytes_mut()[new_free_end..new_free_end + key.len()].copy_from_slice(key);
                self.bytes_mut()[new_free_end + key.len()..old_free_end].copy_from_slice(val);

                let old_slot_count = header.slot_count as usize;
                if idx < old_slot_count {
                    let src_start = PAGE_HEADER_SIZE + idx * SLOT_SIZE;
                    let src_end = PAGE_HEADER_SIZE + old_slot_count * SLOT_SIZE;

                    self.bytes_mut()
                        .copy_within(src_start..src_end, src_start + SLOT_SIZE);
                }

                header.slot_count += 1;
                header.free_start += SLOT_SIZE as u16;
                header.free_end = new_free_end as u16;
                header.write(self.raw_mut());

                let slot = LeafSlot {
                    offset: new_free_end as u16,
                    key_len: key.len() as u16,
                    val_len: val.len() as u16,
                    flags: 0,
                    _reserved: 0,
                };

                self.write_slot(idx, slot);

                Ok(())
            }
        }
    }

    fn delete(&mut self, key: &[u8]) -> bool {
        let idx = match self.binary_search(key) {
            Ok(idx) => idx,
            Err(_) => return false,
        };

        let mut header = self.header();
        let slot_count = header.slot_count as usize;

        if idx + 1 < slot_count {
            let src_start = PAGE_HEADER_SIZE + (idx + 1) * SLOT_SIZE;
            let src_end = PAGE_HEADER_SIZE + slot_count * SLOT_SIZE;
            self.bytes_mut()
                .copy_within(src_start..src_end, src_start - SLOT_SIZE);
        }

        #[cfg(debug_assertions)]
        {
            let tail = PAGE_HEADER_SIZE + (slot_count - 1) * SLOT_SIZE;
            self.bytes_mut()[tail..tail + SLOT_SIZE].fill(0);
        }

        header.slot_count -= 1;
        header.free_start -= SLOT_SIZE as u16;

        header.write(self.raw_mut());

        true
    }

    fn compact(&mut self) {
        let mut header = self.header();
        let slot_count = header.slot_count as usize;
        let old_bytes = self.bytes();

        let mut scratch = RawPage::new();
        let mut write_end = PAGE_SIZE;

        for i in 0..slot_count {
            let old_slot = self.read_slot(i);
            let payload_len = old_slot.key_len as usize + old_slot.val_len as usize;
            let src_start = old_slot.offset as usize;
            let src_end = src_start + payload_len;

            scratch.0[write_end - payload_len..write_end]
                .copy_from_slice(&old_bytes[src_start..src_end]);

            write_end -= payload_len;

            let new_slot = LeafSlot {
                offset: write_end as u16,
                ..old_slot
            };

            let slot_start = PAGE_HEADER_SIZE + i * SLOT_SIZE;
            new_slot.write(&mut scratch.0[slot_start..slot_start + SLOT_SIZE]);
        }

        header.free_end = write_end as u16;
        header.write(&mut scratch);

        self.bytes_mut().copy_from_slice(&scratch.0)
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
struct InternalSlot {
    offset: u16,   // 2bytes
    key_len: u16,  // 2bytes
    child: PageId, // 4bytes
}

impl InternalSlot {
    fn read(buf: &[u8]) -> Self {
        Self {
            offset: u16::from_le_bytes(buf[0..2].try_into().unwrap()),
            key_len: u16::from_le_bytes(buf[2..4].try_into().unwrap()),
            child: PageId::from_le_bytes(buf[4..8].try_into().unwrap()),
        }
    }

    fn write(&self, buf: &mut [u8]) {
        buf[0..2].copy_from_slice(&self.offset.to_le_bytes());
        buf[2..4].copy_from_slice(&self.key_len.to_le_bytes());
        buf[4..8].copy_from_slice(&self.child.to_le_bytes());
    }
}

struct InternalPage<P>(P);

impl<P: Deref<Target = RawPage>> InternalPage<P> {
    fn open(raw: P) -> Result<Self, PageHeaderError> {
        let header = PageHeader::read(&*raw)?;
        if header.page_type != PageType::Internal {
            return Err(PageHeaderError::InvalidPageType);
        }

        Ok(Self(raw))
    }

    #[inline]
    fn raw(&self) -> &RawPage {
        &self.0
    }

    fn bytes(&self) -> &[u8; PAGE_SIZE] {
        &self.0.0
    }

    fn header(&self) -> PageHeader {
        PageHeader::read(self.raw()).expect("already validated on open")
    }

    fn slot_count(&self) -> usize {
        self.header().slot_count as usize
    }

    fn free_space(&self) -> usize {
        let header = self.header();
        (header.free_end - header.free_start) as usize
    }

    fn read_slot(&self, idx: usize) -> InternalSlot {
        debug_assert!(idx < self.slot_count());
        let start = PAGE_HEADER_SIZE + idx * SLOT_SIZE;
        InternalSlot::read(&self.bytes()[start..start + SLOT_SIZE])
    }

    fn key_at(&self, idx: usize) -> &[u8] {
        let slot = self.read_slot(idx);
        let start = slot.offset as usize;
        let end = start + slot.key_len as usize;
        &self.bytes()[start..end]
    }

    fn binary_search(&self, key: &[u8]) -> Result<usize, usize> {
        let mut lo = 0;
        let mut hi = self.slot_count();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.key_at(mid).cmp(key) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Ok(mid),
            }
        }
        Err(lo)
    }

    fn leftmost_child(&self) -> PageId {
        self.header().leftmost_child
    }

    fn child_at(&self, idx: usize) -> PageId {
        self.read_slot(idx).child
    }

    fn lookup_child(&self, key: &[u8]) -> PageId {
        match self.binary_search(key) {
            Ok(idx) => self.child_at(idx),
            Err(0) => self.leftmost_child(),
            Err(idx) => self.child_at(idx - 1),
        }
    }
}

impl<P: DerefMut<Target = RawPage>> InternalPage<P> {
    #[inline]
    fn raw_mut(&mut self) -> &mut RawPage {
        &mut self.0
    }

    #[inline]
    fn bytes_mut(&mut self) -> &mut [u8; PAGE_SIZE] {
        &mut self.0.0
    }

    fn write_slot(&mut self, idx: usize, slot: InternalSlot) {
        let start = PAGE_HEADER_SIZE + idx * SLOT_SIZE;
        slot.write(&mut self.bytes_mut()[start..start + SLOT_SIZE]);
    }

    fn set_leftmost_child(&mut self, child: PageId) {
        let mut header = self.header();
        header.leftmost_child = child;
        header.write(self.raw_mut());
    }

    fn insert(&mut self, key: &[u8], right_child: PageId) -> Result<(), PageError> {
        let mut header = self.header();

        let needed = SLOT_SIZE + key.len();
        let free = self.free_space();
        if needed < free {
            return Err(PageError::PageFull);
        }

        let insert_idx = match self.binary_search(key) {
            Ok(_) => panic!("duplicate separator key in internal page"),
            Err(idx) => idx,
        };

        let key_len = key.len() as u16;
        let new_free_end = header.free_end - key_len;
        self.bytes_mut()[new_free_end as usize..header.free_end as usize].copy_from_slice(key);

        let old_slot_count = header.slot_count as usize;
        if insert_idx < old_slot_count {
            let src_start = PAGE_HEADER_SIZE + insert_idx * SLOT_SIZE;
            let src_end = PAGE_HEADER_SIZE + old_slot_count * SLOT_SIZE;
            self.bytes_mut()
                .copy_within(src_start..src_end, src_start + SLOT_SIZE);
        }

        header.slot_count += 1;
        header.free_start += SLOT_SIZE as u16;
        header.free_end = new_free_end;
        header.write(self.raw_mut());

        let slot = InternalSlot {
            offset: new_free_end,
            key_len,
            child: right_child,
        };
        self.write_slot(insert_idx, slot);

        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
enum PageError {
    #[error("page is full")]
    PageFull,
}

enum Page<P> {
    Leaf(LeafPage<P>),
    Internal(InternalPage<P>),
}

impl<P: Deref<Target = RawPage>> Page<P> {
    fn open(raw: P) -> Result<Self, PageHeaderError> {
        let header = PageHeader::read(&*raw)?;
        match header.page_type {
            PageType::Leaf => Ok(Page::Leaf(LeafPage(raw))),
            PageType::Internal => Ok(Page::Internal(InternalPage(raw))),
            PageType::Invalid | PageType::Free => Err(PageHeaderError::InvalidPageType),
        }
    }
}

struct BTree {
    arena: PageArena,
    root: PageId,
}

impl BTree {
    fn new() -> Self {
        let mut arena = PageArena::new();
        let root = arena.alloc(PageType::Leaf);

        Self { arena, root }
    }

    fn get(&self, key: &[u8]) -> Option<&[u8]> {
        let mut curr = self.root;

        loop {
            match Page::open(self.arena.get(curr)).unwrap() {
                Page::Leaf(leaf) => return leaf.into_val(key),
                Page::Internal(internal) => {
                    curr = internal.lookup_child(key);
                }
            }
        }
    }
}

fn main() {
    let mut tree = BTree::new();
    let q1 = tree.get(b"hello");
    println!("Result {:#?}", q1);
}
