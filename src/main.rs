use std::cmp::Ordering;
use std::ops::{Deref, DerefMut};

type PageId = u32;

const PAGE_SIZE: usize = 128;

const NULL_PAGE_ID: u32 = u32::MAX;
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
    magic: [u8; 3],        // 3bytes
    page_type: PageType,   // 1bytes
    next_page: PageId,     // 4bytes
    previous_page: PageId, // 4bytes
    slot_count: u16,       // 2bytes
    free_start: u16,       // 2bytes
    free_end: u16,         // 2bytes
    _reserved: [u8; 6],    // 6bytes reserved
}

const PAGE_HEADER_SIZE: usize = size_of::<PageHeader>();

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
            _reserved: [0u8; 6],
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
        buf.0[18..24].copy_from_slice(&self._reserved);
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
            _reserved: buf.0[18..24]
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

const SLOT_SIZE: usize = size_of::<LeafSlot>();

struct LeafPage<P>(P);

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
        // 1. Call `self.binary_search(key)`
        // 2. If Ok(idx) -> update existing key (in-place if new val fits, or alloc new payload / compact)
        // 3. If Err(insert_idx) -> check `self.free_space()`, compact() if needed,
        //    write payload at `free_end - (key.len() + val.len())`,
        //    shift slots `[insert_idx..slot_count]` right with `copy_within`,
        //    write new slot, update `header.slot_count`, `free_start`, `free_end` via `header.write(self.raw_mut())`.
        todo!()
    }

    fn delete(&mut self, key: &[u8]) -> bool {
        todo!()
    }

    fn compact(&mut self) {
        todo!()
    }
}

struct InternalPage<P>(P);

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
            PageType::Internal => Ok(Page::Leaf(LeafPage(raw))),
            PageType::Invalid | PageType::Free => Err(PageHeaderError::InvalidPageType),
        }
    }
}

fn main() {
    let mut arena = PageArena::new();
    arena.alloc(PageType::Leaf);
    arena.alloc(PageType::Leaf);
    let id = arena.alloc(PageType::Leaf);
    arena.alloc(PageType::Leaf);
    arena.free(id);

    println!("{:?}", arena.pages);
    println!("{SLOT_SIZE}");
    println!("{PAGE_HEADER_SIZE}")
}
