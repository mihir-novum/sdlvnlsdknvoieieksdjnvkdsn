use std::cmp::Ordering;
use std::collections::{BTreeMap, Bound};
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut, RangeBounds};

type PageId = u32;

const PAGE_SIZE: usize = 128;
const NULL_PAGE_ID: u32 = u32::MAX;
const PAGE_HEADER_SIZE: usize = 24;
const SLOT_SIZE: usize = 8;
const SCRATCH_SIZE: usize = PAGE_SIZE * 2;

#[derive(Debug, Clone, Copy)]
#[repr(align(64))]
struct RawPage<const CAP: usize = PAGE_SIZE>([u8; CAP]);

impl<const CAP: usize> RawPage<CAP> {
    fn new() -> Self {
        Self([0u8; CAP])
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

#[repr(C)]
struct PageHeader {
    magic: [u8; 3],         // 3bytes
    page_type: PageType,    // 1bytes
    next_page: PageId,      // 4bytes
    previous_page: PageId,  // 4bytes
    leftmost_child: PageId, // 4bytes
    slot_count: u16,        // 2bytes
    free_start: u16,        // 2bytes
    free_end: u16,          // 2bytes
    tombstone_count: u16,   // 2bytes
}

impl PageHeader {
    fn new(page_type: PageType) -> Self {
        Self::with_capacity(page_type, PAGE_SIZE)
    }

    fn with_capacity(page_type: PageType, cap: usize) -> Self {
        Self {
            magic: *b"BTP",
            page_type,
            next_page: NULL_PAGE_ID,
            previous_page: NULL_PAGE_ID,
            slot_count: 0,
            free_start: PAGE_HEADER_SIZE as u16,
            free_end: cap as u16,
            leftmost_child: NULL_PAGE_ID,
            tombstone_count: 0,
        }
    }

    fn write<const CAP: usize>(&self, buf: &mut RawPage<CAP>) {
        buf.0[0..3].copy_from_slice(&self.magic);
        buf.0[3] = self.page_type as u8;
        buf.0[4..8].copy_from_slice(&self.next_page.to_le_bytes());
        buf.0[8..12].copy_from_slice(&self.previous_page.to_le_bytes());
        buf.0[12..14].copy_from_slice(&self.slot_count.to_le_bytes());
        buf.0[14..16].copy_from_slice(&self.free_start.to_le_bytes());
        buf.0[16..18].copy_from_slice(&self.free_end.to_le_bytes());
        buf.0[18..22].copy_from_slice(&self.leftmost_child.to_le_bytes());
        buf.0[22..24].copy_from_slice(&self.tombstone_count.to_le_bytes());
    }

    fn read<const CAP: usize>(buf: &RawPage<CAP>) -> Result<Self, PageHeaderError> {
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
            tombstone_count: u16::from_le_bytes(
                buf.0[22..24]
                    .try_into()
                    .map_err(|_| PageHeaderError::FailedToReadHeader)?,
            ),
        })
    }

    fn set_page_type<const CAP: usize>(buf: &mut RawPage<CAP>, page_type: PageType) {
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
    const FLAG_TOMBSTONE: u8 = 1 << 0;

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

struct LeafPage<P, const CAP: usize = PAGE_SIZE>(P);

impl<'a, const CAP: usize> LeafPage<&'a RawPage<CAP>, CAP> {
    fn into_val(self, key: &[u8]) -> Option<&'a [u8]> {
        let idx = self.binary_search(key).ok()?;
        let slot = self.read_slot(idx);

        if slot.flags & LeafSlot::FLAG_TOMBSTONE != 0 {
            return None;
        }

        let start = slot.offset as usize + slot.key_len as usize;
        let end = start + slot.val_len as usize;
        Some(&(self.0).0[start..end])
    }

    fn into_entry(self, idx: usize) -> (&'a [u8], &'a [u8]) {
        let slot = self.read_slot(idx);
        let k_start = slot.offset as usize;
        let k_end = k_start + slot.key_len as usize;
        let v_end = k_end + slot.val_len as usize;
        let bytes = &(self.0).0;
        (&bytes[k_start..k_end], &bytes[k_end..v_end])
    }
}

impl<P: Deref<Target = RawPage<CAP>>, const CAP: usize> LeafPage<P, CAP> {
    fn open(raw: P) -> Result<Self, PageHeaderError> {
        let header = PageHeader::read(&*raw)?;
        if header.page_type != PageType::Leaf {
            return Err(PageHeaderError::InvalidPageType);
        }

        Ok(Self(raw))
    }

    #[inline]
    fn raw(&self) -> &RawPage<CAP> {
        &self.0
    }

    fn bytes(&self) -> &[u8; CAP] {
        &self.0.0
    }

    fn header(&self) -> PageHeader {
        PageHeader::read(self.raw()).expect("already validated on open")
    }

    fn slot_count(&self) -> usize {
        self.header().slot_count as usize
    }

    fn live_slot_count(&self) -> usize {
        let header = self.header();
        header.slot_count as usize - header.tombstone_count as usize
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
        let idx = self.binary_search(key).ok()?;

        let slot = self.read_slot(idx);
        if slot.flags & LeafSlot::FLAG_TOMBSTONE != 0 {
            return None;
        }

        Some(self.val_at(idx))
    }
}

impl<P: DerefMut<Target = RawPage<CAP>>, const CAP: usize> LeafPage<P, CAP> {
    #[inline]
    fn raw_mut(&mut self) -> &mut RawPage<CAP> {
        &mut self.0
    }

    #[inline]
    fn bytes_mut(&mut self) -> &mut [u8; CAP] {
        &mut self.0.0
    }

    fn write_slot(&mut self, idx: usize, slot: LeafSlot) {
        let start = PAGE_HEADER_SIZE + idx * SLOT_SIZE;
        slot.write(&mut self.bytes_mut()[start..start + SLOT_SIZE]);
    }

    fn insert(&mut self, key: &[u8], val: &[u8]) -> Result<(), PageError> {
        let payload_len = key.len() + val.len();

        match self.binary_search(key) {
            Ok(mut idx) => {
                let mut slot = self.read_slot(idx);
                let old_val_len = slot.val_len as usize;
                let is_tombstone = slot.flags & LeafSlot::FLAG_TOMBSTONE != 0;

                if val.len() <= old_val_len {
                    let val_start = (slot.offset + slot.key_len) as usize;
                    self.bytes_mut()[val_start..val_start + val.len()].copy_from_slice(val);
                    slot.val_len = val.len() as u16;
                    slot.flags &= !LeafSlot::FLAG_TOMBSTONE;
                    self.write_slot(idx, slot);

                    if is_tombstone {
                        let mut header = self.header();
                        header.tombstone_count -= 1;
                        header.write(self.raw_mut());
                    }

                    return Ok(());
                }

                if self.free_space() < payload_len {
                    if is_tombstone {
                        self.remove_slot_raw(idx, true);
                        self.compact();
                        return self.insert(key, val);
                    }

                    self.compact();
                    if self.free_space() < payload_len {
                        return Err(PageError::PageFull);
                    }

                    idx = self
                        .binary_search(key)
                        .expect("live key must survive compact");
                    slot = self.read_slot(idx);
                }

                let mut header = self.header();
                let old_free_end = header.free_end as usize;
                let new_free_end = old_free_end - payload_len;

                self.bytes_mut()[new_free_end..new_free_end + key.len()].copy_from_slice(key);
                self.bytes_mut()[new_free_end + key.len()..old_free_end].copy_from_slice(val);

                header.free_end = new_free_end as u16;
                if is_tombstone {
                    header.tombstone_count -= 1;
                }
                header.write(self.raw_mut());

                slot.offset = new_free_end as u16;
                slot.val_len = val.len() as u16;
                slot.flags &= !LeafSlot::FLAG_TOMBSTONE;
                self.write_slot(idx, slot);

                Ok(())
            }
            Err(mut idx) => {
                let needed = SLOT_SIZE + payload_len;

                if self.free_space() < needed {
                    self.compact();
                    if self.free_space() < needed {
                        return Err(PageError::PageFull);
                    }

                    idx = self.binary_search(key).unwrap_err();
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

        let mut slot = self.read_slot(idx);

        if slot.flags & LeafSlot::FLAG_TOMBSTONE != 0 {
            return false;
        }

        slot.flags |= LeafSlot::FLAG_TOMBSTONE;
        self.write_slot(idx, slot);

        let mut header = self.header();
        header.tombstone_count += 1;

        if header.tombstone_count == header.slot_count {
            header.slot_count = 0;
            header.tombstone_count = 0;
            header.free_start = PAGE_HEADER_SIZE as u16;
            header.free_end = CAP as u16;
        }

        header.write(self.raw_mut());

        true
    }

    fn remove_slot_raw(&mut self, idx: usize, is_tombstone: bool) {
        let mut header = self.header();
        let slot_count = header.slot_count as usize;
        debug_assert!(idx < slot_count);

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
        if is_tombstone {
            header.tombstone_count -= 1;
        }
        header.write(self.raw_mut());
    }

    fn compact(&mut self) {
        let mut header = self.header();
        let slot_count = header.slot_count as usize;
        let old_bytes = self.bytes();

        let mut scratch: RawPage<CAP> = RawPage::new();
        let mut write_end = CAP;
        let mut write_slot_idx = 0usize;

        for i in 0..slot_count {
            let old_slot = self.read_slot(i);

            if old_slot.flags & LeafSlot::FLAG_TOMBSTONE != 0 {
                continue;
            }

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

            let slot_start = PAGE_HEADER_SIZE + write_slot_idx * SLOT_SIZE;
            new_slot.write(&mut scratch.0[slot_start..slot_start + SLOT_SIZE]);
            write_slot_idx += 1;
        }

        header.slot_count = write_slot_idx as u16;
        header.tombstone_count = 0;
        header.free_start = (PAGE_HEADER_SIZE + write_slot_idx * SLOT_SIZE) as u16;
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

struct InternalPage<P, const CAP: usize = PAGE_SIZE>(P);

impl<P: Deref<Target = RawPage<CAP>>, const CAP: usize> InternalPage<P, CAP> {
    fn open(raw: P) -> Result<Self, PageHeaderError> {
        let header = PageHeader::read(&*raw)?;
        if header.page_type != PageType::Internal {
            return Err(PageHeaderError::InvalidPageType);
        }

        Ok(Self(raw))
    }

    #[inline]
    fn raw(&self) -> &RawPage<CAP> {
        &self.0
    }

    fn bytes(&self) -> &[u8; CAP] {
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

impl<P: DerefMut<Target = RawPage<CAP>>, const CAP: usize> InternalPage<P, CAP> {
    #[inline]
    fn raw_mut(&mut self) -> &mut RawPage<CAP> {
        &mut self.0
    }

    #[inline]
    fn bytes_mut(&mut self) -> &mut [u8; CAP] {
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
        if self.free_space() < needed {
            self.compact();
            if self.free_space() < needed {
                return Err(PageError::PageFull);
            }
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

    fn delete_slot(&mut self, idx: usize) {
        let mut header = self.header();
        let slot_count = header.slot_count as usize;
        debug_assert!(idx < slot_count);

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
        if header.slot_count == 0 {
            header.free_end = CAP as u16;
        }
        header.write(self.raw_mut());
    }

    fn delete_child(&mut self, child: PageId) {
        if self.leftmost_child() == child {
            let first = self.read_slot(0);
            self.set_leftmost_child(first.child);
            self.delete_slot(0);
            return;
        }
        let idx = (0..self.slot_count())
            .find(|&i| self.child_at(i) == child)
            .expect("child must exist in parent");
        self.delete_slot(idx);
    }

    fn replace_child(&mut self, old_child: PageId, new_child: PageId) {
        if self.leftmost_child() == old_child {
            self.set_leftmost_child(new_child);
            return;
        }
        let idx = (0..self.slot_count())
            .find(|&i| self.child_at(i) == old_child)
            .expect("old_child must exist in grandparent");
        let mut slot = self.read_slot(idx);
        slot.child = new_child;
        self.write_slot(idx, slot);
    }

    fn compact(&mut self) {
        let mut header = self.header();
        let slot_count = header.slot_count as usize;
        let old_bytes = self.bytes();

        let mut scratch: RawPage<CAP> = RawPage::new();
        let mut write_end = CAP;

        for i in 0..slot_count {
            let old_slot = self.read_slot(i);
            let payload_len = old_slot.key_len as usize;
            let src_start = old_slot.offset as usize;
            let src_end = src_start + payload_len;

            scratch.0[write_end - payload_len..write_end]
                .copy_from_slice(&old_bytes[src_start..src_end]);

            write_end -= payload_len;

            let new_slot = InternalSlot {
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

#[derive(Debug, thiserror::Error)]
enum PageError {
    #[error("page is full")]
    PageFull,
}

enum Page<P, const CAP: usize = PAGE_SIZE> {
    Leaf(LeafPage<P, CAP>),
    Internal(InternalPage<P, CAP>),
}

impl<P: Deref<Target = RawPage<CAP>>, const CAP: usize> Page<P, CAP> {
    fn open(raw: P) -> Result<Self, PageHeaderError> {
        let header = PageHeader::read(&*raw)?;
        match header.page_type {
            PageType::Leaf => Ok(Page::Leaf(LeafPage(raw))),
            PageType::Internal => Ok(Page::Internal(InternalPage(raw))),
            PageType::Invalid | PageType::Free => Err(PageHeaderError::InvalidPageType),
        }
    }
}

struct StackKey {
    buf: [u8; PAGE_SIZE],
    len: u16,
}

impl StackKey {
    fn from_slice(key: &[u8]) -> Self {
        let mut buf = [0u8; PAGE_SIZE];
        buf[..key.len()].copy_from_slice(key);
        Self {
            buf,
            len: key.len() as u16,
        }
    }

    fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len as usize]
    }
}

impl Deref for StackKey {
    type Target = [u8];
    fn deref(&self) -> &Self::Target {
        &self.buf[..self.len as usize]
    }
}

#[derive(Copy, Clone)]
enum SplitBias {
    Balanced,   // 50 / 50
    RightHeavy, // ~90% Left, ~10% Right (sequential append)
    LeftHeavy,  // ~10% Left, ~90% Right (reverse prepend)
}

impl SplitBias {
    fn target_left_bytes(self, total_bytes: usize) -> usize {
        match self {
            SplitBias::Balanced => total_bytes / 2,
            SplitBias::RightHeavy => (total_bytes * 9) / 10,
            SplitBias::LeftHeavy => total_bytes / 10,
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

    fn insert(&mut self, key: &[u8], val: &[u8]) {
        let mut path = [NULL_PAGE_ID; 32];
        let mut depth = 0usize;
        let mut curr = self.root;

        loop {
            match Page::open(self.arena.get_mut(curr)).unwrap() {
                Page::Internal(internal) => {
                    path[depth] = curr;
                    depth += 1;
                    curr = internal.lookup_child(key);
                }
                Page::Leaf(mut leaf) => {
                    if leaf.insert(key, val).is_ok() {
                        return;
                    }

                    break;
                }
            }
        }

        let mut carry = Some(self.split_leaf(curr, key, val));

        while let Some((sep_key, right_id)) = carry.take() {
            let parent_id = if depth == 0 {
                None
            } else {
                depth -= 1;
                Some(path[depth])
            };

            match parent_id {
                None => {
                    let new_root = self.arena.alloc(PageType::Internal);
                    let mut root_page = InternalPage::open(self.arena.get_mut(new_root)).unwrap();
                    root_page.set_leftmost_child(self.root);
                    root_page
                        .insert(&sep_key, right_id)
                        .expect("fresh root always fits one key");
                    self.root = new_root;
                }
                Some(parent_id) => {
                    let mut parent = InternalPage::open(self.arena.get_mut(parent_id)).unwrap();
                    if parent.insert(&sep_key, right_id).is_err() {
                        carry = Some(self.split_internal(parent_id, &sep_key, right_id));
                    }
                }
            }
        }
    }

    fn delete(&mut self, key: &[u8]) -> bool {
        let mut path = [NULL_PAGE_ID; 32];
        let mut depth = 0usize;
        let mut curr = self.root;

        loop {
            match Page::open(self.arena.get_mut(curr)).unwrap() {
                Page::Internal(internal) => {
                    path[depth] = curr;
                    depth += 1;
                    curr = internal.lookup_child(key);
                }
                Page::Leaf(mut leaf) => {
                    if !leaf.delete(key) {
                        return false;
                    }
                    if leaf.live_slot_count() > 0 || curr == self.root {
                        return true;
                    }
                    break;
                }
            }
        }

        let (old_prev, old_next) = {
            let hdr = PageHeader::read(self.arena.get(curr)).unwrap();
            (hdr.previous_page, hdr.next_page)
        };
        if old_prev != NULL_PAGE_ID {
            let prev_raw = self.arena.get_mut(old_prev);
            let mut hdr = PageHeader::read(prev_raw).unwrap();
            hdr.next_page = old_next;
            hdr.write(prev_raw);
        }
        if old_next != NULL_PAGE_ID {
            let next_raw = self.arena.get_mut(old_next);
            let mut hdr = PageHeader::read(next_raw).unwrap();
            hdr.previous_page = old_prev;
            hdr.write(next_raw);
        }
        self.arena.free(curr);

        depth -= 1;
        let parent_id = path[depth];

        let survivor_to_collapse = {
            let mut parent = InternalPage::open(self.arena.get_mut(parent_id)).unwrap();
            parent.delete_child(curr);
            if parent.slot_count() == 0 {
                Some(parent.leftmost_child())
            } else {
                None
            }
        };

        if let Some(survivor) = survivor_to_collapse {
            if depth == 0 {
                self.root = survivor;
            } else {
                let grandparent_id = path[depth - 1];
                let mut grandparent =
                    InternalPage::open(self.arena.get_mut(grandparent_id)).unwrap();
                grandparent.replace_child(parent_id, survivor);
            }
            self.arena.free(parent_id);
        }

        true
    }

    fn scan<K, R>(&self, range: R) -> BTreeScanIter<'_, K, R>
    where
        K: AsRef<[u8]> + ?Sized,
        R: RangeBounds<K>,
    {
        let mut curr = self.root;
        let slot_idx = loop {
            match Page::open(self.arena.get(curr)).unwrap() {
                Page::Internal(internal) => {
                    curr = match range.start_bound() {
                        Bound::Included(k) | Bound::Excluded(k) => {
                            internal.lookup_child(k.as_ref())
                        }
                        Bound::Unbounded => internal.leftmost_child(),
                    };
                }
                Page::Leaf(leaf) => {
                    break match range.start_bound() {
                        Bound::Included(k) => match leaf.binary_search(k.as_ref()) {
                            Ok(idx) | Err(idx) => idx,
                        },
                        Bound::Excluded(k) => match leaf.binary_search(k.as_ref()) {
                            Ok(idx) => idx + 1,
                            Err(idx) => idx,
                        },
                        Bound::Unbounded => 0,
                    };
                }
            }
        };

        BTreeScanIter {
            arena: &self.arena,
            curr_page: curr,
            slot_idx,
            range,
            _marker: PhantomData,
        }
    }

    fn split_leaf(
        &mut self,
        left_id: PageId,
        new_key: &[u8],
        new_val: &[u8],
    ) -> (StackKey, PageId) {
        let mut scratch_raw = RawPage::<SCRATCH_SIZE>::new();
        PageHeader::with_capacity(PageType::Leaf, SCRATCH_SIZE).write(&mut scratch_raw);
        let mut scratch = LeafPage::open(&mut scratch_raw).unwrap();

        let (bias, old_prev, old_next) = {
            let left = LeafPage::open(self.arena.get(left_id)).unwrap();
            let hdr = left.header();

            let old_count = left.slot_count();
            let bias = if old_count > 0 && new_key > left.key_at(old_count - 1) {
                SplitBias::RightHeavy
            } else if old_count > 0 && new_key < left.key_at(0) {
                SplitBias::LeftHeavy
            } else {
                SplitBias::Balanced
            };

            for i in 0..left.slot_count() {
                if left.read_slot(i).flags & LeafSlot::FLAG_TOMBSTONE != 0 {
                    continue;
                }

                scratch
                    .insert(left.key_at(i), left.val_at(i))
                    .expect("scratch page always fits");
            }
            (bias, hdr.previous_page, hdr.next_page)
        };
        scratch
            .insert(new_key, new_val)
            .expect("scratch page always fits");

        let count = scratch.slot_count();
        let total_bytes: usize = (0..count)
            .map(|i| {
                let s = scratch.read_slot(i);
                SLOT_SIZE + s.key_len as usize + s.val_len as usize
            })
            .sum();
        let usable = PAGE_SIZE - PAGE_HEADER_SIZE;
        let target_left = bias.target_left_bytes(total_bytes);
        let mut left_bytes = 0;
        let mut mid = 1;
        for i in 0..count {
            let s = scratch.read_slot(i);
            let sz = SLOT_SIZE + s.key_len as usize + s.val_len as usize;
            let right_bytes = total_bytes - left_bytes;

            if i >= 1
                && (left_bytes + sz > usable
                    || (left_bytes + sz > target_left && right_bytes <= usable))
            {
                mid = i;
                break;
            }
            left_bytes += sz;
            mid = i + 1;
            if mid >= count - 1 {
                mid = count - 1;
                break;
            }
        }

        let sep_key = StackKey::from_slice(scratch.key_at(mid));

        let right_id = self.arena.alloc(PageType::Leaf);
        {
            let (left_raw, right_raw) = self.arena.get_two_mut(left_id, right_id);

            let mut left_hdr = PageHeader::new(PageType::Leaf);
            left_hdr.previous_page = old_prev;
            left_hdr.next_page = right_id;
            #[cfg(debug_assertions)]
            left_raw.0.fill(0);
            left_hdr.write(left_raw);

            let mut right_hdr = PageHeader::new(PageType::Leaf);
            right_hdr.previous_page = left_id;
            right_hdr.next_page = old_next;
            right_hdr.write(right_raw);

            let mut left = LeafPage::open(left_raw).unwrap();
            for i in 0..mid {
                left.insert(scratch.key_at(i), scratch.val_at(i))
                    .expect("left half must fit");
            }

            let mut right = LeafPage::open(right_raw).unwrap();
            for i in mid..count {
                right
                    .insert(scratch.key_at(i), scratch.val_at(i))
                    .expect("right half must fit");
            }
        }

        if old_next != NULL_PAGE_ID {
            let next_raw = self.arena.get_mut(old_next);
            let mut next_hdr = PageHeader::read(next_raw).unwrap();
            next_hdr.previous_page = right_id;
            next_hdr.write(next_raw);
        }

        (sep_key, right_id)
    }

    fn split_internal(
        &mut self,
        left_id: PageId,
        sep_key: &[u8],
        right_child: PageId,
    ) -> (StackKey, PageId) {
        let mut scratch_raw = RawPage::<SCRATCH_SIZE>::new();
        PageHeader::with_capacity(PageType::Internal, SCRATCH_SIZE).write(&mut scratch_raw);
        let mut scratch = InternalPage::open(&mut scratch_raw).unwrap();

        let (bias, old_leftmost) = {
            let left = InternalPage::open(self.arena.get(left_id)).unwrap();
            let old_count = left.slot_count();
            let bias = if old_count > 0 && sep_key > left.key_at(old_count - 1) {
                SplitBias::RightHeavy
            } else if old_count > 0 && sep_key < left.key_at(0) {
                SplitBias::LeftHeavy
            } else {
                SplitBias::Balanced
            };

            for i in 0..left.slot_count() {
                scratch
                    .insert(left.key_at(i), left.child_at(i))
                    .expect("scratch internal page always fits");
            }
            (bias, left.leftmost_child())
        };
        scratch
            .insert(sep_key, right_child)
            .expect("scratch internal page always fits");

        let count = scratch.slot_count();
        debug_assert!(count >= 2);

        let total_bytes: usize = (0..count)
            .map(|i| SLOT_SIZE + scratch.read_slot(i).key_len as usize)
            .sum();
        let target_left = bias.target_left_bytes(total_bytes);
        let max_mid = count.saturating_sub(2).max(1);
        let usable = PAGE_SIZE - PAGE_HEADER_SIZE;
        let mut left_bytes = 0;
        let mut mid = 1;
        for i in 0..count {
            let sz = SLOT_SIZE + scratch.read_slot(i).key_len as usize;
            let right_bytes = total_bytes - left_bytes - sz;
            if i >= 1
                && (left_bytes + sz > usable
                    || (left_bytes + sz > target_left && right_bytes <= usable))
            {
                mid = i;
                break;
            }
            left_bytes += sz;
            mid = i + 1;
            if mid >= max_mid {
                mid = max_mid;
                break;
            }
        }

        let promoted_key = StackKey::from_slice(scratch.key_at(mid));
        let right_leftmost = scratch.child_at(mid);

        let right_id = self.arena.alloc(PageType::Internal);
        {
            let (left_raw, right_raw) = self.arena.get_two_mut(left_id, right_id);

            let mut left_hdr = PageHeader::new(PageType::Internal);
            left_hdr.leftmost_child = old_leftmost;
            #[cfg(debug_assertions)]
            left_raw.0.fill(0);
            left_hdr.write(left_raw);

            let mut left = InternalPage::open(left_raw).unwrap();
            for i in 0..mid {
                left.insert(scratch.key_at(i), scratch.child_at(i))
                    .expect("left internal half must fit");
            }

            let mut right = InternalPage::open(right_raw).unwrap();
            right.set_leftmost_child(right_leftmost);
            for i in (mid + 1)..count {
                right
                    .insert(scratch.key_at(i), scratch.child_at(i))
                    .expect("right internal half must fit");
            }
        }

        (promoted_key, right_id)
    }
}

struct BTreeScanIter<'a, K: ?Sized, R> {
    arena: &'a PageArena,
    curr_page: PageId,
    slot_idx: usize,
    range: R,
    _marker: PhantomData<fn(&K)>,
}

impl<'a, K, R> Iterator for BTreeScanIter<'a, K, R>
where
    K: AsRef<[u8]> + ?Sized,
    R: RangeBounds<K>,
{
    type Item = (&'a [u8], &'a [u8]);

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.curr_page == NULL_PAGE_ID {
                return None;
            }

            let leaf = LeafPage::open(self.arena.get(self.curr_page)).unwrap();
            if self.slot_idx >= leaf.slot_count() {
                self.curr_page = leaf.header().next_page;
                self.slot_idx = 0;
                continue;
            }

            let is_tombstone = leaf.read_slot(self.slot_idx).flags & LeafSlot::FLAG_TOMBSTONE != 0;
            let (k, v) = leaf.into_entry(self.slot_idx);
            let in_bounds = match self.range.end_bound() {
                Bound::Included(end) => k <= end.as_ref(),
                Bound::Excluded(end) => k < end.as_ref(),
                Bound::Unbounded => true,
            };

            if !in_bounds {
                self.curr_page = NULL_PAGE_ID;
                return None;
            }

            self.slot_idx += 1;

            if is_tombstone {
                continue;
            }

            return Some((k, v));
        }
    }
}

fn main() {
    let mut tree = BTree::new();
    let mut btmap: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();

    for i in 0usize..20_000 {
        let key = i.to_be_bytes();
        let value = i.to_be_bytes();

        tree.insert(&key, &value);
        btmap.insert(key.to_vec(), value.to_vec());
    }

    tree.insert(b"hello", b"world");
    btmap.insert(b"hello".to_vec(), b"world".to_vec());

    for (key, expected) in &btmap {
        let actual = tree.get(key);

        assert_eq!(
            actual,
            Some(expected.as_slice()),
            "Mismatch for key: {:?}",
            key
        );
    }

    assert_eq!(tree.get(b"missing"), None);

    assert_eq!(tree.get(b"hello"), Some(b"world".as_slice()));

    for (k, v) in tree.scan(..233usize.to_be_bytes()) {
        println!("Key: {:?} | Value: {:?}", k, v);
    }

    assert_eq!(tree.delete(b"hello"), true);
    assert_eq!(tree.get(b"hello"), None);

    println!("All BTree tests passed!");
}
