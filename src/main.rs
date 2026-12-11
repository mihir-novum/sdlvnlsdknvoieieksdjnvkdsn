mod database;
mod disk;
mod pod;
mod pool;
mod atomics;

use crate::database::Database;
use crate::pod::{
    Pod, pod_from_bytes, pod_from_bytes_mut, pod_slice_from_bytes, pod_slice_from_bytes_mut,
};
use crate::pool::{BufferPool, PageReadGuard};
use std::cmp::Ordering;
use std::collections::{Bound, HashSet};
use std::ops::{Deref, DerefMut, RangeBounds};
use std::path::Path;

type PageId = u32;

const PAGE_SIZE: usize = 4096;
const NULL_PAGE_ID: u32 = u32::MAX;
const PAGE_HEADER_SIZE: usize = 24;
const SLOT_SIZE: usize = 12;
const SCRATCH_SIZE: usize = PAGE_SIZE * 2;
const OVERFLOW_CHUNK_SIZE: usize = PAGE_SIZE - PAGE_HEADER_SIZE;
const OVERFLOW_STUB_SIZE: usize = 8;
const MAX_KEY_SIZE: usize = (PAGE_SIZE - PAGE_HEADER_SIZE) / 4;
const MAX_INLINE_VAL_SIZE: usize = (PAGE_SIZE - PAGE_HEADER_SIZE) / 2 - SLOT_SIZE - MAX_KEY_SIZE;
const META_PAGE_ID: PageId = 0;

const _: () = assert!(
    SLOT_SIZE + MAX_KEY_SIZE + MAX_INLINE_VAL_SIZE <= (PAGE_SIZE - PAGE_HEADER_SIZE) / 2,
    "max leaf entry must be <= half a page, or 2-way splits can fail"
);

#[inline(always)]
fn make_key_head(key: &[u8]) -> u32 {
    let mut buf = [0u8; 4];
    let n = key.len().min(4);
    buf[..n].copy_from_slice(&key[..n]);
    u32::from_be_bytes(buf)
}

trait HasKeyHead {
    fn key_head(&self) -> u32;
    fn key_range(&self) -> std::ops::Range<usize>;
}

impl HasKeyHead for LeafSlot {
    #[inline(always)]
    fn key_head(&self) -> u32 {
        self.key_head
    }
    #[inline(always)]
    fn key_range(&self) -> std::ops::Range<usize> {
        let start = self.offset as usize;
        start..start + self.key_len as usize
    }
}

impl HasKeyHead for InternalSlot {
    #[inline(always)]
    fn key_head(&self) -> u32 {
        self.key_head
    }
    #[inline(always)]
    fn key_range(&self) -> std::ops::Range<usize> {
        let start = self.offset as usize;
        start..start + self.key_len as usize
    }
}

#[inline]
fn branchless_lower_bound_head<S: HasKeyHead>(slots: &[S], target_head: u32) -> usize {
    if slots.is_empty() {
        return 0;
    }
    let mut base = 0usize;
    let mut len = slots.len();
    while len > 1 {
        let half = len / 2;
        let mid = base + half;
        base = std::hint::select_unpredictable(slots[mid].key_head() < target_head, mid, base);
        len -= half;
    }
    base + usize::from(slots[base].key_head() < target_head)
}

#[inline]
fn branchless_binary_search<S: HasKeyHead>(
    slots: &[S],
    bytes: &[u8],
    key: &[u8],
) -> Result<usize, usize> {
    let target_head = make_key_head(key);
    let idx = branchless_lower_bound_head(slots, target_head);

    if idx >= slots.len() || slots[idx].key_head() != target_head {
        return Err(idx);
    }

    match bytes[slots[idx].key_range()].cmp(key) {
        Ordering::Equal => return Ok(idx),
        Ordering::Greater => return Err(idx),
        Ordering::Less => {}
    }

    let next = idx + 1;
    if next >= slots.len() || slots[next].key_head() != target_head {
        return Err(next);
    }

    match slots[next..].binary_search_by(|s| {
        s.key_head()
            .cmp(&target_head)
            .then_with(|| bytes[s.key_range()].cmp(key))
    }) {
        Ok(pos) => Ok(next + pos),
        Err(pos) => Err(next + pos),
    }
}

#[derive(Debug, Clone, Copy)]
#[repr(align(64))]
pub struct RawPage<const CAP: usize = PAGE_SIZE>([u8; CAP]);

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
    Overflow = 4,
}

impl From<u8> for PageType {
    fn from(value: u8) -> Self {
        match value {
            0 => PageType::Invalid,
            1 => PageType::Internal,
            2 => PageType::Leaf,
            3 => PageType::Free,
            4 => PageType::Overflow,
            _ => PageType::Invalid,
        }
    }
}

fn encode_overflow_stub(head: PageId, total_len: usize) -> [u8; OVERFLOW_STUB_SIZE] {
    let mut stub = [0u8; OVERFLOW_STUB_SIZE];
    stub[0..4].copy_from_slice(&head.to_le_bytes());
    stub[4..8].copy_from_slice(&(total_len as u32).to_le_bytes());
    stub
}

fn decode_overflow_stub(stub: &[u8]) -> (PageId, usize) {
    let head = PageId::from_le_bytes(stub[0..4].try_into().unwrap());
    let total_len = u32::from_le_bytes(stub[4..8].try_into().unwrap()) as usize;
    (head, total_len)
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

#[derive(Copy, Clone, Debug)]
#[repr(C)]
struct PageHeader {
    magic: [u8; 3],         // 3bytes
    page_type: u8,          // 1bytes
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
            page_type: page_type as u8,
            next_page: NULL_PAGE_ID,
            previous_page: NULL_PAGE_ID,
            leftmost_child: NULL_PAGE_ID,
            slot_count: 0,
            free_start: PAGE_HEADER_SIZE as u16,
            free_end: cap as u16,
            tombstone_count: 0,
        }
    }

    #[inline(always)]
    fn page_type(&self) -> PageType {
        PageType::from(self.page_type)
    }

    #[inline]
    fn read<const CAP: usize>(buf: &RawPage<CAP>) -> Result<&Self, PageHeaderError> {
        let hdr = pod_from_bytes::<Self>(&buf.0[..PAGE_HEADER_SIZE]);
        if hdr.magic != *b"BTP" {
            return Err(PageHeaderError::InvalidMagicNumber);
        }
        if hdr.page_type() == PageType::Invalid {
            return Err(PageHeaderError::InvalidPageType);
        }
        Ok(hdr)
    }

    #[inline]
    fn read_mut<const CAP: usize>(buf: &mut RawPage<CAP>) -> Result<&mut Self, PageHeaderError> {
        let hdr = pod_from_bytes_mut::<Self>(&mut buf.0[..PAGE_HEADER_SIZE]);
        if hdr.magic != *b"BTP" {
            return Err(PageHeaderError::InvalidMagicNumber);
        }
        if hdr.page_type() == PageType::Invalid {
            return Err(PageHeaderError::InvalidPageType);
        }
        Ok(hdr)
    }

    #[inline]
    fn write<const CAP: usize>(&self, buf: &mut RawPage<CAP>) {
        *pod_from_bytes_mut::<Self>(&mut buf.0[..PAGE_HEADER_SIZE]) = *self;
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

    fn live_pages(&self) -> usize {
        self.pages.len() - self.freelist.len()
    }

    fn alloc(&mut self, page_type: PageType) -> PageId {
        assert!(
            page_type == PageType::Leaf
                || page_type == PageType::Internal
                || page_type == PageType::Overflow,
            "can only allocate Leaf, Internal or Overflow pages"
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
                header.page_type(),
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

    fn alloc_overflow_chain(&mut self, val: &[u8]) -> PageId {
        let mut next_id = NULL_PAGE_ID;

        for chunk in val.chunks(OVERFLOW_CHUNK_SIZE).rev() {
            let id = self.alloc(PageType::Overflow);
            let raw = self.get_mut(id);
            raw.0[PAGE_HEADER_SIZE..PAGE_HEADER_SIZE + chunk.len()].copy_from_slice(chunk);

            let mut hdr = PageHeader::new(PageType::Overflow);
            hdr.slot_count = chunk.len() as u16;
            hdr.next_page = next_id;
            hdr.write(raw);

            next_id = id;
        }

        next_id
    }

    fn read_overflow_chain(&self, mut curr: PageId, total_len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(total_len);
        while curr != NULL_PAGE_ID {
            let raw = self.get(curr);
            let hdr = PageHeader::read(raw).unwrap();
            debug_assert_eq!(hdr.page_type(), PageType::Overflow);
            let len = hdr.slot_count as usize;
            out.extend_from_slice(&raw.0[PAGE_HEADER_SIZE..PAGE_HEADER_SIZE + len]);
            curr = hdr.next_page;
        }
        debug_assert_eq!(out.len(), total_len);
        out
    }

    fn free_overflow_chain(&mut self, mut curr: PageId) {
        while curr != NULL_PAGE_ID {
            let next = {
                let hdr = PageHeader::read(self.get(curr)).unwrap();
                debug_assert_eq!(hdr.page_type(), PageType::Overflow);
                hdr.next_page
            };
            self.free(curr);
            curr = next;
        }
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
        assert_ne!(
            header.page_type(),
            PageType::Free,
            "double free on page {id}"
        );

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
    key_head: u32, // 4bytes
}

impl LeafSlot {
    const FLAG_TOMBSTONE: u8 = 1 << 0;
    const FLAG_OVERFLOW: u8 = 1 << 1;

    fn read(buf: &[u8]) -> Self {
        Self {
            offset: u16::from_le_bytes(buf[0..2].try_into().unwrap()),
            key_len: u16::from_le_bytes(buf[2..4].try_into().unwrap()),
            val_len: u16::from_le_bytes(buf[4..6].try_into().unwrap()),
            flags: buf[6],
            _reserved: buf[7],
            key_head: u32::from_le_bytes(buf[8..12].try_into().unwrap()),
        }
    }

    fn write(&self, buf: &mut [u8]) {
        buf[0..2].copy_from_slice(&self.offset.to_le_bytes());
        buf[2..4].copy_from_slice(&self.key_len.to_le_bytes());
        buf[4..6].copy_from_slice(&self.val_len.to_le_bytes());
        buf[6] = self.flags;
        buf[7] = self._reserved;
        buf[8..12].copy_from_slice(&self.key_head.to_le_bytes());
    }
}

struct LeafPage<P, const CAP: usize = PAGE_SIZE>(P);

enum LeafVal<'a> {
    Inline(&'a [u8]),
    Overflow { head: PageId, total_len: usize },
}

impl<P: Deref<Target = RawPage<CAP>>, const CAP: usize> LeafPage<P, CAP> {
    fn get_val_ref(&self, key: &[u8]) -> Option<LeafVal<'_>> {
        let idx = self.binary_search(key).ok()?;
        let slot = self.read_slot(idx);
        if slot.flags & LeafSlot::FLAG_TOMBSTONE != 0 {
            return None;
        }
        let slice = self.val_at(idx);
        if slot.flags & LeafSlot::FLAG_OVERFLOW != 0 {
            let (head, total_len) = decode_overflow_stub(slice);
            Some(LeafVal::Overflow { head, total_len })
        } else {
            Some(LeafVal::Inline(slice))
        }
    }

    fn entry_ref(&self, idx: usize) -> (&[u8], LeafVal<'_>) {
        let slot = self.read_slot(idx);
        let key = self.key_at(idx);
        let val_slice = self.val_at(idx);
        let val = if slot.flags & LeafSlot::FLAG_OVERFLOW != 0 {
            let (head, total_len) = decode_overflow_stub(val_slice);
            LeafVal::Overflow { head, total_len }
        } else {
            LeafVal::Inline(val_slice)
        };
        (key, val)
    }
}

impl<P: Deref<Target = RawPage<CAP>>, const CAP: usize> LeafPage<P, CAP> {
    fn open(raw: P) -> Result<Self, PageHeaderError> {
        if PageHeader::read(&*raw)?.page_type() != PageType::Leaf {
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

    #[inline(always)]
    fn header(&self) -> &PageHeader {
        pod_from_bytes(&self.bytes()[..PAGE_HEADER_SIZE])
    }

    #[inline(always)]
    fn slot_count(&self) -> usize {
        self.header().slot_count as usize
    }

    #[inline(always)]
    fn slots(&self) -> &[LeafSlot] {
        let end = PAGE_HEADER_SIZE + self.slot_count() * SLOT_SIZE;
        pod_slice_from_bytes(&self.bytes()[PAGE_HEADER_SIZE..end])
    }

    #[inline(always)]
    fn live_slot_count(&self) -> usize {
        let header = self.header();
        header.slot_count as usize - header.tombstone_count as usize
    }

    #[inline(always)]
    fn free_space(&self) -> usize {
        let hdr = self.header();
        debug_assert!(hdr.free_end >= hdr.free_start, "corrupt header");
        (hdr.free_end - hdr.free_start) as usize
    }

    #[inline(always)]
    fn read_slot(&self, idx: usize) -> &LeafSlot {
        &self.slots()[idx]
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
        branchless_binary_search(self.slots(), self.bytes(), key)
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

    #[inline(always)]
    fn header_mut(&mut self) -> &mut PageHeader {
        pod_from_bytes_mut(&mut self.bytes_mut()[..PAGE_HEADER_SIZE])
    }

    #[inline(always)]
    fn slots_mut(&mut self) -> &mut [LeafSlot] {
        let end = PAGE_HEADER_SIZE + self.slot_count() * SLOT_SIZE;
        pod_slice_from_bytes_mut(&mut self.bytes_mut()[PAGE_HEADER_SIZE..end])
    }

    #[inline(always)]
    fn write_slot(&mut self, idx: usize, slot: LeafSlot) {
        self.slots_mut()[idx] = slot;
    }

    fn insert(&mut self, key: &[u8], val: &[u8]) -> Result<(), PageError> {
        self.insert_with_flags(key, val, 0).map(|_| ())
    }

    fn insert_with_flags(
        &mut self,
        key: &[u8],
        val: &[u8],
        new_flags: u8,
    ) -> Result<Option<PageId>, PageError> {
        let payload_len = key.len() + val.len();

        match self.binary_search(key) {
            Ok(mut idx) => {
                let mut slot = *self.read_slot(idx);
                let is_tombstone = slot.flags & LeafSlot::FLAG_TOMBSTONE != 0;
                let old_overflow = if !is_tombstone && (slot.flags & LeafSlot::FLAG_OVERFLOW != 0) {
                    Some(decode_overflow_stub(self.val_at(idx)).0)
                } else {
                    None
                };

                if val.len() <= slot.val_len as usize {
                    let val_start = slot.offset as usize + slot.key_len as usize;
                    self.bytes_mut()[val_start..val_start + val.len()].copy_from_slice(val);
                    slot.val_len = val.len() as u16;
                    slot.flags = new_flags;
                    self.write_slot(idx, slot);

                    if is_tombstone {
                        self.header_mut().tombstone_count -= 1;
                    }

                    return Ok(old_overflow);
                }

                if self.free_space() < payload_len {
                    if is_tombstone {
                        self.remove_slot_raw(idx, true);
                        self.compact();
                        return self.insert_with_flags(key, val, new_flags);
                    }

                    if self.live_slot_count() == 1
                        && SLOT_SIZE + payload_len <= CAP - PAGE_HEADER_SIZE
                    {
                        let (prev, next) = {
                            let hdr = self.header();
                            (hdr.previous_page, hdr.next_page)
                        };
                        let mut fresh = PageHeader::with_capacity(PageType::Leaf, CAP);
                        fresh.previous_page = prev;
                        fresh.next_page = next;
                        #[cfg(debug_assertions)]
                        self.bytes_mut().fill(0);
                        fresh.write(self.raw_mut());
                        self.insert_with_flags(key, val, new_flags)?;
                        return Ok(old_overflow);
                    }

                    self.compact();
                    if self.free_space() < payload_len {
                        return Err(PageError::PageFull);
                    }
                    idx = self
                        .binary_search(key)
                        .expect("live key must survive compact");
                    slot = *self.read_slot(idx);
                }

                let old_free_end = self.header().free_end as usize;
                let new_free_end = old_free_end - payload_len;

                self.bytes_mut()[new_free_end..new_free_end + key.len()].copy_from_slice(key);
                self.bytes_mut()[new_free_end + key.len()..old_free_end].copy_from_slice(val);

                {
                    let hdr = self.header_mut();
                    hdr.free_end = new_free_end as u16;
                    if is_tombstone {
                        hdr.tombstone_count -= 1;
                    }
                }

                slot.offset = new_free_end as u16;
                slot.val_len = val.len() as u16;
                slot.flags = new_flags;
                self.write_slot(idx, slot);

                Ok(old_overflow)
            }

            Err(mut insert_idx) => {
                let needed = SLOT_SIZE + payload_len;
                if self.free_space() < needed {
                    self.compact();
                    if self.free_space() < needed {
                        return Err(PageError::PageFull);
                    }
                    insert_idx = self.binary_search(key).unwrap_err();
                }

                let (old_free_end, old_slot_count) = {
                    let hdr = self.header();
                    (hdr.free_end as usize, hdr.slot_count as usize)
                };
                let new_free_end = old_free_end - payload_len;

                self.bytes_mut()[new_free_end..new_free_end + key.len()].copy_from_slice(key);
                self.bytes_mut()[new_free_end + key.len()..old_free_end].copy_from_slice(val);

                {
                    let hdr = self.header_mut();
                    hdr.slot_count += 1;
                    hdr.free_start += SLOT_SIZE as u16;
                    hdr.free_end = new_free_end as u16;
                }

                let slots = self.slots_mut();
                if insert_idx < old_slot_count {
                    slots.copy_within(insert_idx..old_slot_count, insert_idx + 1);
                }
                slots[insert_idx] = LeafSlot {
                    offset: new_free_end as u16,
                    key_len: key.len() as u16,
                    val_len: val.len() as u16,
                    flags: new_flags,
                    _reserved: 0,
                    key_head: make_key_head(key),
                };

                Ok(None)
            }
        }
    }

    fn delete(&mut self, key: &[u8]) -> (bool, Option<PageId>) {
        let idx = match self.binary_search(key) {
            Ok(idx) => idx,
            Err(_) => return (false, None),
        };

        let flags = self.read_slot(idx).flags;
        if flags & LeafSlot::FLAG_TOMBSTONE != 0 {
            return (false, None);
        }

        let overflow_head = if flags & LeafSlot::FLAG_OVERFLOW != 0 {
            Some(decode_overflow_stub(self.val_at(idx)).0)
        } else {
            None
        };

        self.slots_mut()[idx].flags = (flags & !LeafSlot::FLAG_OVERFLOW) | LeafSlot::FLAG_TOMBSTONE;

        let header = self.header_mut();
        header.tombstone_count += 1;
        if header.tombstone_count == header.slot_count {
            header.slot_count = 0;
            header.tombstone_count = 0;
            header.free_start = PAGE_HEADER_SIZE as u16;
            header.free_end = CAP as u16;
        }

        (true, overflow_head)
    }

    fn remove_slot_raw(&mut self, idx: usize, is_tombstone: bool) {
        let slot_count = self.slot_count();
        debug_assert!(idx < slot_count);

        if idx + 1 < slot_count {
            self.slots_mut().copy_within(idx + 1..slot_count, idx);
        }

        #[cfg(debug_assertions)]
        {
            let tail = PAGE_HEADER_SIZE + (slot_count - 1) * SLOT_SIZE;
            self.bytes_mut()[tail..tail + SLOT_SIZE].fill(0);
        }

        let header = self.header_mut();
        header.slot_count -= 1;
        header.free_start -= SLOT_SIZE as u16;
        if is_tombstone {
            header.tombstone_count -= 1;
        }
    }

    fn compact(&mut self) {
        let mut header = *self.header_mut();
        let slot_count = header.slot_count as usize;
        let old_bytes = self.bytes();

        let mut scratch: RawPage<CAP> = RawPage::new();
        let mut write_end = CAP;
        let mut write_slot_idx = 0usize;

        for i in 0..slot_count {
            let old_slot = *self.read_slot(i);

            if old_slot.flags & LeafSlot::FLAG_TOMBSTONE != 0 {
                continue;
            }

            let payload_len = old_slot.key_len as usize + old_slot.val_len as usize;
            let src_start = old_slot.offset as usize;
            let src_end = src_start + payload_len;

            write_end -= payload_len;
            scratch.0[write_end..write_end + payload_len]
                .copy_from_slice(&old_bytes[src_start..src_end]);

            let new_slot = LeafSlot {
                offset: write_end as u16,
                ..old_slot
            };

            let slot_start = PAGE_HEADER_SIZE + write_slot_idx * SLOT_SIZE;
            *pod_from_bytes_mut::<LeafSlot>(&mut scratch.0[slot_start..slot_start + SLOT_SIZE]) =
                new_slot;
            write_slot_idx += 1;
        }

        header.slot_count = write_slot_idx as u16;
        header.tombstone_count = 0;
        header.free_start = (PAGE_HEADER_SIZE + write_slot_idx * SLOT_SIZE) as u16;
        header.free_end = write_end as u16;
        header.write(&mut scratch);

        self.bytes_mut().copy_from_slice(&scratch.0);
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
struct InternalSlot {
    offset: u16,   // 2bytes
    key_len: u16,  // 2bytes
    child: PageId, // 4bytes
    key_head: u32, // 4bytes
}

impl InternalSlot {
    fn read(buf: &[u8]) -> Self {
        Self {
            offset: u16::from_le_bytes(buf[0..2].try_into().unwrap()),
            key_len: u16::from_le_bytes(buf[2..4].try_into().unwrap()),
            child: PageId::from_le_bytes(buf[4..8].try_into().unwrap()),
            key_head: u32::from_le_bytes(buf[8..12].try_into().unwrap()),
        }
    }

    fn write(&self, buf: &mut [u8]) {
        buf[0..2].copy_from_slice(&self.offset.to_le_bytes());
        buf[2..4].copy_from_slice(&self.key_len.to_le_bytes());
        buf[4..8].copy_from_slice(&self.child.to_le_bytes());
        buf[8..12].copy_from_slice(&self.key_head.to_le_bytes());
    }
}

struct InternalPage<P, const CAP: usize = PAGE_SIZE>(P);

impl<P: Deref<Target = RawPage<CAP>>, const CAP: usize> InternalPage<P, CAP> {
    fn open(raw: P) -> Result<Self, PageHeaderError> {
        if PageHeader::read(&*raw)?.page_type() != PageType::Internal {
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

    #[inline(always)]
    fn header(&self) -> &PageHeader {
        pod_from_bytes(&self.bytes()[..PAGE_HEADER_SIZE])
    }

    #[inline(always)]
    fn slot_count(&self) -> usize {
        self.header().slot_count as usize
    }

    #[inline(always)]
    fn slots(&self) -> &[InternalSlot] {
        let end = PAGE_HEADER_SIZE + self.slot_count() * SLOT_SIZE;
        pod_slice_from_bytes(&self.bytes()[PAGE_HEADER_SIZE..end])
    }

    #[inline(always)]
    fn free_space(&self) -> usize {
        let hdr = self.header();
        debug_assert!(hdr.free_end >= hdr.free_start, "corrupt header");
        (hdr.free_end - hdr.free_start) as usize
    }

    #[inline(always)]
    fn read_slot(&self, idx: usize) -> &InternalSlot {
        &self.slots()[idx]
    }

    fn key_at(&self, idx: usize) -> &[u8] {
        let slot = self.read_slot(idx);
        let start = slot.offset as usize;
        let end = start + slot.key_len as usize;
        &self.bytes()[start..end]
    }

    fn binary_search(&self, key: &[u8]) -> Result<usize, usize> {
        branchless_binary_search(self.slots(), self.bytes(), key)
    }

    #[inline(always)]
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

    #[inline(always)]
    fn header_mut(&mut self) -> &mut PageHeader {
        pod_from_bytes_mut(&mut self.bytes_mut()[..PAGE_HEADER_SIZE])
    }

    #[inline(always)]
    fn slots_mut(&mut self) -> &mut [InternalSlot] {
        let end = PAGE_HEADER_SIZE + self.slot_count() * SLOT_SIZE;
        pod_slice_from_bytes_mut(&mut self.bytes_mut()[PAGE_HEADER_SIZE..end])
    }

    #[inline(always)]
    fn write_slot(&mut self, idx: usize, slot: InternalSlot) {
        self.slots_mut()[idx] = slot;
    }

    fn set_leftmost_child(&mut self, child: PageId) {
        let header = self.header_mut();
        header.leftmost_child = child;
    }

    fn insert(&mut self, key: &[u8], right_child: PageId) -> Result<(), PageError> {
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

        let (old_free_end, old_slot_count) = {
            let hdr = self.header();
            (hdr.free_end as usize, hdr.slot_count as usize)
        };
        let key_len = key.len();
        let new_free_end = old_free_end - key_len;

        self.bytes_mut()[new_free_end..old_free_end].copy_from_slice(key);

        {
            let header = self.header_mut();
            header.slot_count += 1;
            header.free_start += SLOT_SIZE as u16;
            header.free_end = new_free_end as u16;
        }

        let slots = self.slots_mut();
        if insert_idx < old_slot_count {
            slots.copy_within(insert_idx..old_slot_count, insert_idx + 1);
        }
        slots[insert_idx] = InternalSlot {
            offset: new_free_end as u16,
            key_len: key_len as u16,
            child: right_child,
            key_head: make_key_head(key),
        };

        Ok(())
    }

    fn delete_slot(&mut self, idx: usize) {
        let slot_count = self.slot_count();
        debug_assert!(idx < slot_count);

        if idx + 1 < slot_count {
            self.slots_mut().copy_within(idx + 1..slot_count, idx);
        }

        #[cfg(debug_assertions)]
        {
            let tail = PAGE_HEADER_SIZE + (slot_count - 1) * SLOT_SIZE;
            self.bytes_mut()[tail..tail + SLOT_SIZE].fill(0);
        }

        let header = self.header_mut();
        header.slot_count -= 1;
        header.free_start -= SLOT_SIZE as u16;
        if header.slot_count == 0 {
            header.free_end = CAP as u16;
        }
    }

    fn delete_child(&mut self, child: PageId) {
        if self.leftmost_child() == child {
            let first_child = self.read_slot(0).child;
            self.set_leftmost_child(first_child);
            self.delete_slot(0);
            return;
        }
        let idx = (0..self.slot_count())
            .find(|&i| self.child_at(i) == child)
            .expect("child must exist in parent");
        self.delete_slot(idx);
    }

    fn compact(&mut self) {
        let mut header = *self.header();
        let slot_count = header.slot_count as usize;
        let old_bytes = self.bytes();

        let mut scratch: RawPage<CAP> = RawPage::new();
        let mut write_end = CAP;

        for i in 0..slot_count {
            let old_slot = *self.read_slot(i);
            let payload_len = old_slot.key_len as usize;
            let src_start = old_slot.offset as usize;
            let src_end = src_start + payload_len;

            write_end -= payload_len;
            scratch.0[write_end..write_end + payload_len]
                .copy_from_slice(&old_bytes[src_start..src_end]);

            let new_slot = InternalSlot {
                offset: write_end as u16,
                ..old_slot
            };

            let slot_start = PAGE_HEADER_SIZE + i * SLOT_SIZE;
            *pod_from_bytes_mut::<InternalSlot>(
                &mut scratch.0[slot_start..slot_start + SLOT_SIZE],
            ) = new_slot;
        }

        header.free_end = write_end as u16;
        header.write(&mut scratch);

        self.bytes_mut().copy_from_slice(&scratch.0);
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
        match PageHeader::read(&*raw)?.page_type() {
            PageType::Leaf => Ok(Page::Leaf(LeafPage(raw))),
            PageType::Internal => Ok(Page::Internal(InternalPage(raw))),
            PageType::Invalid | PageType::Free | PageType::Overflow => {
                Err(PageHeaderError::InvalidPageType)
            }
        }
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
struct MetaPage {
    magic: [u8; 4],    // *b"BTDB"
    version: u32,      // 1
    page_size: u32,    // PAGE_SIZE as u32 (guards against opening with wrong PAGE_SIZE!)
    root_page: PageId, // starts at 1
    page_count: u32,   // starts at 2 (Page 0 = Meta, Page 1 = initial root Leaf)
    free_head: PageId, // head of persistent freelist (NULL_PAGE_ID if empty)
}

unsafe impl Pod for MetaPage {}
unsafe impl Pod for PageHeader {}
unsafe impl Pod for LeafSlot {}
unsafe impl Pod for InternalSlot {}

const _: () = assert!(size_of::<PageHeader>() == 24);
const _: () = assert!(size_of::<LeafSlot>() == 12);
const _: () = assert!(size_of::<InternalSlot>() == 12);
const _: () = assert!(align_of::<RawPage>() >= align_of::<PageHeader>());
const _: () = assert!(PAGE_HEADER_SIZE % align_of::<LeafSlot>() == 0);
const _: () = assert!(PAGE_HEADER_SIZE % align_of::<InternalSlot>() == 0);
const _: () = assert!(size_of::<MetaPage>() == 24);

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

pub struct RawBTree;

impl RawBTree {
    pub fn get(pool: &BufferPool, root: PageId, key: &[u8]) -> Option<Vec<u8>> {
        let mut curr = root;
        loop {
            match Page::open(pool.fetch_read(curr)).unwrap() {
                Page::Internal(internal) => curr = internal.lookup_child(key),
                Page::Leaf(leaf) => {
                    enum Extracted {
                        Inline(Vec<u8>),
                        Overflow { head: PageId, total_len: usize },
                    }
                    let extracted = leaf.get_val_ref(key).map(|v| match v {
                        LeafVal::Inline(slice) => Extracted::Inline(slice.to_vec()),
                        LeafVal::Overflow { head, total_len } => {
                            Extracted::Overflow { head, total_len }
                        }
                    });
                    // Guard drops here before reading overflow chain!
                    return extracted.map(|e| match e {
                        Extracted::Inline(v) => v,
                        Extracted::Overflow { head, total_len } => {
                            pool.read_overflow_chain(head, total_len)
                        }
                    });
                }
            }
        }
    }

    pub fn insert(pool: &BufferPool, root: &mut PageId, key: &[u8], val: &[u8]) {
        assert!(
            key.len() <= MAX_KEY_SIZE,
            "key len should be <= {MAX_KEY_SIZE}"
        );

        let mut stub_buf = [0u8; OVERFLOW_STUB_SIZE];
        let (val_slice, flags): (&[u8], u8) = if val.len() > MAX_INLINE_VAL_SIZE {
            let head = pool.alloc_overflow_chain(val);
            stub_buf = encode_overflow_stub(head, val.len());
            (&stub_buf, LeafSlot::FLAG_OVERFLOW)
        } else {
            (val, 0)
        };

        let mut path = [NULL_PAGE_ID; 32];
        let mut depth = 0usize;
        let mut curr = *root;

        loop {
            match Page::open(pool.fetch_read(curr)).unwrap() {
                Page::Internal(internal) => {
                    path[depth] = curr;
                    depth += 1;
                    curr = internal.lookup_child(key);
                }
                Page::Leaf(_) => break,
            }
        }

        // Now upgrade ONLY the target leaf to a write guard!
        let inserted = {
            let mut leaf = LeafPage::open(pool.fetch_write(curr)).unwrap();
            leaf.insert_with_flags(key, val_slice, flags)
        }; // write guard drops immediately!

        match inserted {
            Ok(old_overflow) => {
                if let Some(old_head) = old_overflow {
                    pool.free_overflow_chain(old_head);
                }
                return;
            }
            Err(_) => {}
        }

        let mut carry = Some(Self::split_leaf(pool, curr, key, val_slice, flags));

        while let Some((sep_key, right_id)) = carry.take() {
            let parent_id = if depth == 0 {
                None
            } else {
                depth -= 1;
                Some(path[depth])
            };

            match parent_id {
                None => {
                    let mut root_guard = pool.new_page(PageType::Internal);
                    let new_root = root_guard.page_id();
                    {
                        let mut root_page = InternalPage::open(&mut *root_guard).unwrap();
                        root_page.set_leftmost_child(*root);
                        root_page
                            .insert(&sep_key, right_id)
                            .expect("fresh root always fits one key");
                    }
                    drop(root_guard);
                    *root = new_root;
                }
                Some(parent_id) => {
                    let res = {
                        let mut parent = InternalPage::open(pool.fetch_write(parent_id)).unwrap();
                        parent.insert(&sep_key, right_id)
                    };
                    if res.is_err() {
                        carry = Some(Self::split_internal(pool, parent_id, &sep_key, right_id));
                    }
                }
            }
        }
    }

    pub fn delete(pool: &BufferPool, root: &mut PageId, key: &[u8]) -> bool {
        let mut path = [NULL_PAGE_ID; 32];
        let mut depth = 0usize;
        let original_root = *root;
        let mut curr = original_root;

        loop {
            match Page::open(pool.fetch_read(curr)).unwrap() {
                Page::Internal(internal) => {
                    path[depth] = curr;
                    depth += 1;
                    curr = internal.lookup_child(key);
                }
                Page::Leaf(_) => break,
            }
        }

        let (deleted, overflow_head, keep_leaf) = {
            let mut leaf = LeafPage::open(pool.fetch_write(curr)).unwrap();
            let (deleted, overflow_head) = leaf.delete(key);
            let keep_leaf = !deleted || leaf.live_slot_count() > 0 || curr == original_root;
            (deleted, overflow_head, keep_leaf)
        }; // write guard drops here -> pin_count == 0!

        if !deleted {
            return false;
        }
        if let Some(head) = overflow_head {
            pool.free_overflow_chain(head);
        }
        if keep_leaf {
            return true;
        }

        let (old_prev, old_next) = {
            let guard = pool.fetch_read(curr);
            let hdr = PageHeader::read(&guard).unwrap();
            (hdr.previous_page, hdr.next_page)
        };
        if old_prev != NULL_PAGE_ID {
            let mut prev_guard = pool.fetch_write(old_prev);
            PageHeader::read_mut(&mut prev_guard).unwrap().next_page = old_next;
        }
        if old_next != NULL_PAGE_ID {
            let mut next_guard = pool.fetch_write(old_next);
            PageHeader::read_mut(&mut next_guard).unwrap().previous_page = old_prev;
        }
        pool.free_page(curr);

        let mut child = curr;
        loop {
            if depth == 0 {
                *root = pool.new_page(PageType::Leaf).page_id();
                return true;
            }
            depth -= 1;
            let parent_id = path[depth];

            let parent_had_only_this_child = {
                let parent = InternalPage::open(pool.fetch_read(parent_id)).unwrap();
                parent.slot_count() == 0
            }; // read guard drops before free_page!
            if parent_had_only_this_child {
                pool.free_page(parent_id);
                child = parent_id;
                continue;
            }

            {
                let mut parent = InternalPage::open(pool.fetch_write(parent_id)).unwrap();
                parent.delete_child(child);
            }
            break;
        }

        loop {
            let only_child = match Page::open(pool.fetch_read(*root)).unwrap() {
                Page::Internal(p) if p.slot_count() == 0 => Some(p.leftmost_child()),
                _ => None,
            };
            let Some(c) = only_child else { break };
            let old_root = *root;
            *root = c;
            pool.free_page(old_root);
        }

        true
    }
}

impl RawBTree {
    fn split_leaf(
        pool: &BufferPool,
        left_id: PageId,
        new_key: &[u8],
        new_val: &[u8],
        new_flags: u8,
    ) -> (StackKey, PageId) {
        let mut scratch_raw = RawPage::<SCRATCH_SIZE>::new();
        PageHeader::with_capacity(PageType::Leaf, SCRATCH_SIZE).write(&mut scratch_raw);
        let mut scratch = LeafPage::open(&mut scratch_raw).unwrap();

        let (bias, old_prev, old_next) = {
            let left = LeafPage::open(pool.fetch_read(left_id)).unwrap();
            let hdr = left.header();

            let old_count = left.slot_count();
            let bias = if old_count > 0 && new_key > left.key_at(old_count - 1) {
                SplitBias::RightHeavy
            } else if old_count > 0 && new_key < left.key_at(0) {
                SplitBias::LeftHeavy
            } else {
                SplitBias::Balanced
            };

            for i in 0..old_count {
                let slot = left.read_slot(i);
                if slot.flags & LeafSlot::FLAG_TOMBSTONE != 0 {
                    continue;
                }
                scratch
                    .insert_with_flags(left.key_at(i), left.val_at(i), slot.flags)
                    .expect("scratch page always fits");
            }
            (bias, hdr.previous_page, hdr.next_page)
        };

        let replaced_overflow = scratch
            .insert_with_flags(new_key, new_val, new_flags)
            .expect("scratch page always fits");

        let count = scratch.slot_count();
        debug_assert!(count >= 2, "cannot split a leaf with < 2 live entries");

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

        let mut right_guard = pool.new_page(PageType::Leaf);
        let right_id = right_guard.page_id();
        {
            let mut left_guard = pool.fetch_write(left_id);

            let mut left_hdr = PageHeader::new(PageType::Leaf);
            left_hdr.previous_page = old_prev;
            left_hdr.next_page = right_id;
            #[cfg(debug_assertions)]
            left_guard.0.fill(0);
            left_hdr.write(&mut left_guard);

            let mut right_hdr = PageHeader::new(PageType::Leaf);
            right_hdr.previous_page = left_id;
            right_hdr.next_page = old_next;
            right_hdr.write(&mut right_guard);

            let mut left = LeafPage::open(&mut *left_guard).unwrap();
            for i in 0..mid {
                let slot = scratch.read_slot(i);
                left.insert_with_flags(scratch.key_at(i), scratch.val_at(i), slot.flags)
                    .expect("left half must fit");
            }

            let mut right = LeafPage::open(&mut *right_guard).unwrap();
            for i in mid..count {
                let slot = scratch.read_slot(i);
                right
                    .insert_with_flags(scratch.key_at(i), scratch.val_at(i), slot.flags)
                    .expect("right half must fit");
            }
        } // both guards drop here before touching old_next or overflow chain!
        drop(right_guard);

        if old_next != NULL_PAGE_ID {
            let mut next_guard = pool.fetch_write(old_next);
            PageHeader::read_mut(&mut next_guard).unwrap().previous_page = right_id;
        }

        if let Some(old_head) = replaced_overflow {
            pool.free_overflow_chain(old_head);
        }

        (sep_key, right_id)
    }

    fn split_internal(
        pool: &BufferPool,
        left_id: PageId,
        sep_key: &[u8],
        right_child: PageId,
    ) -> (StackKey, PageId) {
        let mut scratch_raw = RawPage::<SCRATCH_SIZE>::new();
        PageHeader::with_capacity(PageType::Internal, SCRATCH_SIZE).write(&mut scratch_raw);
        let mut scratch = InternalPage::open(&mut scratch_raw).unwrap();

        let (bias, old_leftmost) = {
            let left = InternalPage::open(pool.fetch_read(left_id)).unwrap();
            let old_count = left.slot_count();
            let bias = if old_count > 0 && sep_key > left.key_at(old_count - 1) {
                SplitBias::RightHeavy
            } else if old_count > 0 && sep_key < left.key_at(0) {
                SplitBias::LeftHeavy
            } else {
                SplitBias::Balanced
            };

            for i in 0..old_count {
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

        let mut right_guard = pool.new_page(PageType::Internal);
        let right_id = right_guard.page_id();
        {
            let mut left_guard = pool.fetch_write(left_id);

            let mut left_hdr = PageHeader::new(PageType::Internal);
            left_hdr.leftmost_child = old_leftmost;
            #[cfg(debug_assertions)]
            left_guard.0.fill(0);
            left_hdr.write(&mut left_guard);

            let mut left = InternalPage::open(&mut *left_guard).unwrap();
            for i in 0..mid {
                left.insert(scratch.key_at(i), scratch.child_at(i))
                    .expect("left internal half must fit");
            }

            let mut right = InternalPage::open(&mut *right_guard).unwrap();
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

impl RawBTree {
    fn free_all(pool: &BufferPool, id: PageId) {
        enum Work {
            Leaf(Vec<PageId>),
            Internal(Vec<PageId>),
        }

        let work = {
            match Page::open(pool.fetch_read(id)).unwrap() {
                Page::Leaf(leaf) => {
                    let mut overflows = Vec::new();
                    for i in 0..leaf.slot_count() {
                        let slot = leaf.read_slot(i);
                        if slot.flags & LeafSlot::FLAG_TOMBSTONE == 0
                            && slot.flags & LeafSlot::FLAG_OVERFLOW != 0
                        {
                            overflows.push(decode_overflow_stub(leaf.val_at(i)).0);
                        }
                    }
                    Work::Leaf(overflows)
                }
                Page::Internal(internal) => {
                    let mut children = Vec::with_capacity(internal.slot_count() + 1);
                    children.push(internal.leftmost_child());
                    for i in 0..internal.slot_count() {
                        children.push(internal.child_at(i));
                    }
                    Work::Internal(children)
                }
            }
        }; // guard drops here -> pin_count == 0!

        match work {
            Work::Leaf(overflows) => {
                for head in overflows {
                    pool.free_overflow_chain(head);
                }
            }
            Work::Internal(children) => {
                for child_id in children {
                    Self::free_all(pool, child_id);
                }
            }
        }
        pool.free_page(id);
    }
}

impl RawBTree {
    fn scan<K, R>(pool: &BufferPool, root: PageId, range: R) -> BTreeScanIter<'_>
    where
        K: AsRef<[u8]> + ?Sized,
        R: RangeBounds<K>,
    {
        let start = bounds_as_bytes(range.start_bound());
        let end = bounds_as_bytes(range.end_bound());

        if range_is_empty(start, end) {
            return BTreeScanIter {
                pool,
                front_page: NULL_PAGE_ID,
                front_idx: 0,
                back_page: NULL_PAGE_ID,
                back_idx: 0,
                done: true,
            };
        }

        let (front_page, front_idx) = Self::seek_start(pool, root, start);
        let (back_page, back_idx) = Self::seek_end(pool, root, end);

        BTreeScanIter {
            pool,
            front_page,
            front_idx,
            back_page,
            back_idx,
            done: false,
        }
    }

    fn seek_start(pool: &BufferPool, root: PageId, bound: Bound<&[u8]>) -> (PageId, usize) {
        let mut curr = root;

        loop {
            match Page::open(pool.fetch_read(curr)).unwrap() {
                Page::Internal(internal) => {
                    curr = match bound {
                        Bound::Included(k) | Bound::Excluded(k) => internal.lookup_child(k),
                        Bound::Unbounded => internal.leftmost_child(),
                    };
                }
                Page::Leaf(leaf) => {
                    let idx = match bound {
                        Bound::Included(k) => match leaf.binary_search(k) {
                            Ok(i) | Err(i) => i,
                        },
                        Bound::Excluded(k) => match leaf.binary_search(k) {
                            Ok(i) => i + 1,
                            Err(i) => i,
                        },
                        Bound::Unbounded => 0,
                    };
                    return (curr, idx);
                }
            }
        }
    }

    fn seek_end(pool: &BufferPool, root: PageId, bound: Bound<&[u8]>) -> (PageId, usize) {
        let mut curr = root;
        loop {
            match Page::open(pool.fetch_read(curr)).unwrap() {
                Page::Internal(internal) => {
                    curr = match bound {
                        Bound::Included(k) | Bound::Excluded(k) => internal.lookup_child(k),
                        Bound::Unbounded => {
                            let n = internal.slot_count();
                            if n == 0 {
                                internal.leftmost_child()
                            } else {
                                internal.child_at(n - 1)
                            }
                        }
                    };
                }
                Page::Leaf(leaf) => {
                    let idx = match bound {
                        Bound::Included(k) => match leaf.binary_search(k) {
                            Ok(i) => i + 1,
                            Err(i) => i,
                        },
                        Bound::Excluded(k) => match leaf.binary_search(k) {
                            Ok(i) | Err(i) => i,
                        },
                        Bound::Unbounded => leaf.slot_count(),
                    };
                    return (curr, idx);
                }
            }
        }
    }
}

struct BTree {
    pool: BufferPool,
}

impl BTree {
    fn open(path: impl AsRef<Path>, pool_size: usize) -> std::io::Result<Self> {
        Ok(Self {
            pool: BufferPool::open(path, pool_size)?,
        })
    }

    fn flush(&self) -> std::io::Result<()> {
        self.pool.flush_all()
    }

    fn get(&self, key: &[u8]) -> Option<Vec<u8>> {
        RawBTree::get(&self.pool, self.pool.root_page(), key)
    }

    fn insert(&mut self, key: &[u8], val: &[u8]) {
        let old_root = self.pool.root_page();
        let mut root = old_root;
        RawBTree::insert(&self.pool, &mut root, key, val);
        if root != old_root {
            self.pool.set_root_page(root);
        }
    }
    fn delete(&mut self, key: &[u8]) -> bool {
        let old_root = self.pool.root_page();
        let mut root = old_root;
        let deleted = RawBTree::delete(&self.pool, &mut root, key);
        if root != old_root {
            self.pool.set_root_page(root);
        }
        deleted
    }

    fn scan<K, R>(&self, range: R) -> BTreeScanIter<'_>
    where
        K: AsRef<[u8]> + ?Sized,
        R: RangeBounds<K>,
    {
        RawBTree::scan(&self.pool, self.pool.root_page(), range)
    }
}

fn bounds_as_bytes<K: AsRef<[u8]> + ?Sized>(b: Bound<&K>) -> Bound<&[u8]> {
    match b {
        Bound::Included(k) => Bound::Included(k.as_ref()),
        Bound::Excluded(k) => Bound::Excluded(k.as_ref()),
        Bound::Unbounded => Bound::Unbounded,
    }
}

fn range_is_empty(start: Bound<&[u8]>, end: Bound<&[u8]>) -> bool {
    match (start, end) {
        (Bound::Included(s), Bound::Included(e)) => s > e,
        (Bound::Included(s), Bound::Excluded(e))
        | (Bound::Excluded(s), Bound::Included(e))
        | (Bound::Excluded(s), Bound::Excluded(e)) => s >= e,
        _ => false,
    }
}

impl BTree {
    fn verify_invariants(&self) {
        let mut visited = HashSet::new();
        let mut dfs_leaves = Vec::new();
        let mut leaf_depth = None;
        let root = self.pool.root_page();

        Self::verify_node(
            &self.pool,
            root,
            root,
            0,
            None,
            None,
            &mut leaf_depth,
            &mut dfs_leaves,
            &mut visited,
        );

        // 1. Verify doubly-linked leaf chain matches DFS leaf order
        assert!(!dfs_leaves.is_empty(), "tree must have at least one leaf");
        let mut chain = Vec::with_capacity(dfs_leaves.len());
        let mut curr = dfs_leaves[0];
        let mut prev = NULL_PAGE_ID;
        while curr != NULL_PAGE_ID {
            assert!(
                chain.len() < dfs_leaves.len(),
                "cycle in leaf next_page chain"
            );
            let (hdr_prev, hdr_next) = {
                let leaf = LeafPage::open(self.pool.fetch_read(curr)).unwrap();
                let hdr = leaf.header();
                (hdr.previous_page, hdr.next_page)
            };
            assert_eq!(hdr_prev, prev, "broken previous_page on leaf {curr}");
            chain.push(curr);
            prev = curr;
            curr = hdr_next;
        }
        assert_eq!(chain, dfs_leaves, "leaf chain does not match tree leaves");

        // 2. Walk persistent disk freelist
        let (free_head, page_count) = {
            let st = self.pool.state.borrow();
            (st.meta.free_head, st.meta.page_count as usize)
        };
        let mut freelist_set = HashSet::new();
        let mut f_curr = free_head;
        while f_curr != NULL_PAGE_ID {
            assert!(
                freelist_set.insert(f_curr),
                "cycle in disk freelist at {f_curr}"
            );
            let next = {
                let guard = self.pool.fetch_read(f_curr);
                let hdr = PageHeader::read(&guard).unwrap();
                assert_eq!(
                    hdr.page_type(),
                    PageType::Free,
                    "non-Free page {f_curr} in freelist"
                );
                hdr.next_page
            };
            f_curr = next;
        }

        // 3. Ironclad accounting: Page 0 (MetaPage) + live tree/overflow + freelist == page_count
        assert!(
            visited.is_disjoint(&freelist_set),
            "page is both live in tree and in freelist"
        );
        assert_eq!(
            1 + visited.len() + freelist_set.len(),
            page_count,
            "page leak detected: meta=1 visited={} freelist={} total={}",
            visited.len(),
            freelist_set.len(),
            page_count
        );
    }

    fn verify_node(
        pool: &BufferPool,
        root_id: PageId,
        id: PageId,
        depth: usize,
        min_bound: Option<&[u8]>,
        max_bound: Option<&[u8]>,
        leaf_depth: &mut Option<usize>,
        dfs_leaves: &mut Vec<PageId>,
        visited: &mut HashSet<PageId>,
    ) {
        assert!(
            visited.insert(id),
            "cycle or shared child pointer at page {id}"
        );

        enum NextWork {
            Leaf(Vec<(PageId, usize)>),
            Internal(Vec<(Option<Vec<u8>>, Option<Vec<u8>>, PageId)>),
        }

        let work = {
            match Page::open(pool.fetch_read(id)).unwrap() {
                Page::Leaf(leaf) => {
                    match *leaf_depth {
                        None => *leaf_depth = Some(depth),
                        Some(d) => assert_eq!(depth, d, "unbalanced B+Tree leaf depth at {id}"),
                    }

                    let hdr = leaf.header();
                    let count = hdr.slot_count as usize;
                    assert_eq!(
                        hdr.free_start as usize,
                        PAGE_HEADER_SIZE + count * SLOT_SIZE
                    );
                    assert!(hdr.free_start <= hdr.free_end && hdr.free_end as usize <= PAGE_SIZE);

                    if id != root_id {
                        assert!(
                            leaf.live_slot_count() >= 1,
                            "empty non-root leaf leaked: {id}"
                        );
                    }

                    let mut tombstones = 0usize;
                    let mut overflows = Vec::new();
                    for i in 0..count {
                        let slot = leaf.read_slot(i);
                        let start = slot.offset as usize;
                        let end = start + slot.key_len as usize + slot.val_len as usize;
                        assert!(start >= hdr.free_end as usize && end <= PAGE_SIZE);

                        let k = leaf.key_at(i);
                        if i > 0 {
                            assert!(
                                leaf.key_at(i - 1) < k,
                                "unsorted/duplicate keys in leaf {id}"
                            );
                        }
                        if let Some(lo) = min_bound {
                            assert!(k >= lo, "leaf {id} key < min_bound");
                        }
                        if let Some(hi) = max_bound {
                            assert!(k < hi, "leaf {id} key >= max_bound");
                        }

                        if slot.flags & LeafSlot::FLAG_TOMBSTONE != 0 {
                            tombstones += 1;
                            assert_eq!(
                                slot.flags & LeafSlot::FLAG_OVERFLOW,
                                0,
                                "tombstoned slot still owns overflow chain on leaf {id}"
                            );
                        } else if slot.flags & LeafSlot::FLAG_OVERFLOW != 0 {
                            let (head, total_len) = decode_overflow_stub(leaf.val_at(i));
                            assert!(total_len > MAX_INLINE_VAL_SIZE);
                            overflows.push((head, total_len));
                        }
                    }
                    assert_eq!(tombstones, hdr.tombstone_count as usize);
                    dfs_leaves.push(id);
                    NextWork::Leaf(overflows)
                }

                Page::Internal(internal) => {
                    let hdr = internal.header();
                    let count = hdr.slot_count as usize;
                    assert!(
                        id != root_id || count >= 1,
                        "root internal page {id} has a single child and must be collapsed"
                    );
                    assert_eq!(
                        hdr.free_start as usize,
                        PAGE_HEADER_SIZE + count * SLOT_SIZE
                    );
                    assert!(hdr.free_start <= hdr.free_end && hdr.free_end as usize <= PAGE_SIZE);

                    for i in 0..count {
                        let slot = internal.read_slot(i);
                        let start = slot.offset as usize;
                        let end = start + slot.key_len as usize;
                        assert!(start >= hdr.free_end as usize && end <= PAGE_SIZE);

                        let k = internal.key_at(i);
                        if i > 0 {
                            assert!(internal.key_at(i - 1) < k, "unsorted keys in internal {id}");
                        }
                        if let Some(lo) = min_bound {
                            assert!(k >= lo, "internal {id} key < min_bound");
                        }
                        if let Some(hi) = max_bound {
                            assert!(k < hi, "internal {id} key >= max_bound");
                        }
                    }

                    let mut children = Vec::with_capacity(count + 1);
                    let leftmost_hi = if count > 0 {
                        Some(internal.key_at(0).to_vec())
                    } else {
                        max_bound.map(|b| b.to_vec())
                    };
                    children.push((
                        min_bound.map(|b| b.to_vec()),
                        leftmost_hi,
                        internal.leftmost_child(),
                    ));

                    for i in 0..count {
                        let hi = if i + 1 < count {
                            Some(internal.key_at(i + 1).to_vec())
                        } else {
                            max_bound.map(|b| b.to_vec())
                        };
                        children.push((
                            Some(internal.key_at(i).to_vec()),
                            hi,
                            internal.child_at(i),
                        ));
                    }
                    NextWork::Internal(children)
                }
            }
        }; // guard ALWAYS drops here!

        match work {
            NextWork::Leaf(overflows) => {
                for (mut ov_curr, total_len) in overflows {
                    let mut seen_len = 0usize;
                    while ov_curr != NULL_PAGE_ID {
                        assert!(
                            visited.insert(ov_curr),
                            "cycle/shared overflow page {ov_curr}"
                        );
                        let (chunk_len, next_ov) = {
                            let ov_raw = pool.fetch_read(ov_curr);
                            let ov_hdr = PageHeader::read(&ov_raw).unwrap();
                            assert_eq!(ov_hdr.page_type(), PageType::Overflow);
                            (ov_hdr.slot_count as usize, ov_hdr.next_page)
                        };
                        seen_len += chunk_len;
                        ov_curr = next_ov;
                    }
                    assert_eq!(seen_len, total_len, "overflow chain length mismatch");
                }
            }
            NextWork::Internal(children) => {
                for (lo, hi, child_id) in children {
                    Self::verify_node(
                        pool,
                        root_id,
                        child_id,
                        depth + 1,
                        lo.as_deref(),
                        hi.as_deref(),
                        leaf_depth,
                        dfs_leaves,
                        visited,
                    );
                }
            }
        }
    }
}

struct BTreeScanIter<'a> {
    pool: &'a BufferPool,
    front_page: PageId,
    front_idx: usize,
    back_page: PageId,
    back_idx: usize,
    done: bool,
}

impl<'a> BTreeScanIter<'a> {
    fn extract_entry(
        pool: &'a BufferPool,
        idx: usize,
        guard: PageReadGuard<'a>,
    ) -> Option<(Vec<u8>, Vec<u8>)> {
        let extracted = {
            let leaf = LeafPage::open(&*guard).unwrap();
            if leaf.read_slot(idx).flags & LeafSlot::FLAG_TOMBSTONE != 0 {
                return None;
            }
            let (k, v) = leaf.entry_ref(idx);
            match v {
                LeafVal::Inline(slice) => return Some((k.to_vec(), slice.to_vec())),
                LeafVal::Overflow { head, total_len } => (k.to_vec(), head, total_len),
            }
        };
        drop(guard); // release leaf frame before walking overflow chain
        Some((
            extracted.0,
            pool.read_overflow_chain(extracted.1, extracted.2),
        ))
    }
}

impl<'a> Iterator for BTreeScanIter<'a> {
    type Item = (Vec<u8>, Vec<u8>);

    fn next(&mut self) -> Option<Self::Item> {
        let pool = self.pool;
        while !self.done {
            if self.front_page == self.back_page && self.front_idx >= self.back_idx {
                self.done = true;
                break;
            }

            let guard = pool.fetch_read(self.front_page);
            let (slot_count, next_page) = {
                let leaf = LeafPage::open(&*guard).unwrap();
                (leaf.slot_count(), leaf.header().next_page)
            };

            if self.front_idx >= slot_count {
                drop(guard);
                if next_page == NULL_PAGE_ID {
                    self.done = true;
                    break;
                }
                self.front_page = next_page;
                self.front_idx = 0;
                continue;
            }

            let idx = self.front_idx;
            self.front_idx += 1;
            if let Some(item) = Self::extract_entry(pool, idx, guard) {
                return Some(item);
            }
        }
        None
    }
}

impl<'a> DoubleEndedIterator for BTreeScanIter<'a> {
    fn next_back(&mut self) -> Option<Self::Item> {
        let pool = self.pool;
        while !self.done {
            if self.front_page == self.back_page && self.front_idx >= self.back_idx {
                self.done = true;
                break;
            }

            let guard = pool.fetch_read(self.back_page);
            let prev_page = LeafPage::open(&*guard).unwrap().header().previous_page;

            if self.back_idx == 0 {
                drop(guard);
                if prev_page == NULL_PAGE_ID {
                    self.done = true;
                    break;
                }
                let prev_count = LeafPage::open(pool.fetch_read(prev_page))
                    .unwrap()
                    .slot_count();
                self.back_page = prev_page;
                self.back_idx = prev_count;
                continue;
            }

            self.back_idx -= 1;
            let idx = self.back_idx;
            if let Some(item) = Self::extract_entry(pool, idx, guard) {
                return Some(item);
            }
        }
        None
    }
}

impl<'a> std::iter::FusedIterator for BTreeScanIter<'a> {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::ops::{Deref, DerefMut};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
    use crate::atomics::LatchFrame;

    type Oracle = BTreeMap<Vec<u8>, Vec<u8>>;
    type Entry = (Vec<u8>, Vec<u8>);

    static NEXT_DB_ID: AtomicU64 = AtomicU64::new(0);

    struct TestTree {
        tree: Option<BTree>,
        path: PathBuf,
    }

    impl TestTree {
        fn open_with_pool(pool_size: usize) -> Self {
            let id = NEXT_DB_ID.fetch_add(1, AtomicOrdering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("btdb_test_{}_{id}.db", std::process::id()));
            let _ = std::fs::remove_file(&path);
            let tree = BTree::open(&path, pool_size).unwrap();
            Self {
                tree: Some(tree),
                path,
            }
        }

        fn reopen(&mut self, pool_size: usize) {
            drop(self.tree.take()); // flushes all dirty frames + MetaPage and closes file
            self.tree = Some(BTree::open(&self.path, pool_size).unwrap());
        }
    }

    impl Deref for TestTree {
        type Target = BTree;
        fn deref(&self) -> &BTree {
            self.tree.as_ref().unwrap()
        }
    }

    impl DerefMut for TestTree {
        fn deref_mut(&mut self) -> &mut BTree {
            self.tree.as_mut().unwrap()
        }
    }

    impl Drop for TestTree {
        fn drop(&mut self) {
            drop(self.tree.take());
            let _ = std::fs::remove_file(&self.path);
        }
    }

    struct XorShift(u64);

    impl XorShift {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u64(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn new_pair() -> (TestTree, Oracle) {
        // Small 16-frame pool forces constant Clock eviction in every test
        (TestTree::open_with_pool(16), BTreeMap::new())
    }

    fn assert_matches_oracle(tree: &BTree, btmap: &BTreeMap<Vec<u8>, Vec<u8>>) {
        let mut actual_count = 0usize;
        for ((ak, av), (ek, ev)) in tree.scan::<[u8], _>(..).zip(btmap.iter()) {
            assert_eq!(&ak, ek, "scan key mismatch");
            assert_eq!(&av, ev, "scan val mismatch for key {:?}", ek);
            actual_count += 1;
        }
        assert_eq!(actual_count, btmap.len(), "scan length mismatch");
    }

    fn populate_sequential(tree: &mut BTree, oracle: &mut Oracle) {
        for i in 0usize..5_000 {
            let key = i.to_be_bytes();
            let val = if i % 10 == 0 {
                vec![(i % 251) as u8; 300 + (i % 200)]
            } else {
                key.to_vec()
            };
            tree.insert(&key, &val);
            oracle.insert(key.to_vec(), val);
        }
    }

    fn run_chaos(tree: &mut BTree, oracle: &mut Oracle, rng: &mut XorShift, steps: usize) {
        for step in 0..steps {
            let key_num = rng.next_u64() % 3_000;
            let key_len = 4 + (rng.next_u64() as usize % (MAX_KEY_SIZE - 3));
            let mut key = vec![0u8; key_len];
            key[..4].copy_from_slice(&(key_num as u32).to_be_bytes());
            for b in &mut key[4..] {
                *b = (rng.next_u64() & 0xFF) as u8;
            }

            let op = rng.next_u64() % 10;
            if op < 5 {
                let val_len = match rng.next_u64() % 5 {
                    0 => 0,
                    1 => (rng.next_u64() as usize) % (MAX_INLINE_VAL_SIZE + 1),
                    2 => MAX_INLINE_VAL_SIZE + 1 + (rng.next_u64() as usize % 400),
                    _ => 8 + (rng.next_u64() as usize % 24),
                };
                let fill = (rng.next_u64() & 0xFF) as u8;
                let val = vec![fill; val_len];
                tree.insert(&key, &val);
                oracle.insert(key, val);
            } else if op < 8 {
                let d1 = tree.delete(&key);
                let d2 = oracle.remove(&key).is_some();
                assert_eq!(d1, d2, "delete mismatch at step {step}");
            } else {
                assert_eq!(
                    tree.get(&key).as_deref(),
                    oracle.get(&key).map(Vec::as_slice),
                    "get mismatch at step {step}"
                );
            }

            if step % 5_000 == 4_999 {
                tree.verify_invariants();
                assert_matches_oracle(tree, oracle);
            }
        }
    }

    fn exercise_max_key_transitions(tree: &mut BTree, oracle: &mut Oracle) {
        let max_k = vec![b'z'; MAX_KEY_SIZE];
        let v_empty = vec![];
        let v_inline_mid = vec![1u8; 20];
        let v_inline_max = vec![2u8; MAX_INLINE_VAL_SIZE];
        let v_overflow_min = vec![3u8; MAX_INLINE_VAL_SIZE + 1];
        let v_overflow_big = vec![4u8; 750];
        let v_tiny = b"ok".to_vec();

        for val in [
            &v_empty,
            &v_inline_mid,
            &v_inline_max,
            &v_overflow_min,
            &v_tiny,
            &v_overflow_big,
            &v_inline_mid,
        ] {
            tree.insert(&max_k, val);
            oracle.insert(max_k.clone(), val.clone());
            assert_eq!(tree.get(&max_k).as_deref(), Some(val.as_slice()));
            tree.verify_invariants();
        }
        assert!(tree.delete(&max_k));
        oracle.remove(&max_k);
    }

    #[test]
    fn sequential_insert_and_get_matches_oracle() {
        let (mut tree, mut oracle) = new_pair();
        populate_sequential(&mut tree, &mut oracle);

        tree.insert(b"hello", b"world");
        oracle.insert(b"hello".to_vec(), b"world".to_vec());

        for (key, expected) in &oracle {
            assert_eq!(
                tree.get(key).as_deref(),
                Some(expected.as_slice()),
                "Mismatch for key: {:?}",
                key
            );
        }
        assert_eq!(tree.get(b"missing").as_deref(), None);
        assert_eq!(tree.get(b"hello").as_deref(), Some(b"world".as_slice()));

        tree.verify_invariants();
        assert_matches_oracle(&tree, &oracle);
    }

    #[test]
    fn scan_range_to_exclusive() {
        let (mut tree, mut oracle) = new_pair();
        populate_sequential(&mut tree, &mut oracle);

        let end = 233usize.to_be_bytes();
        let got: Vec<_> = tree.scan(..end).collect();
        let expected: Vec<_> = oracle
            .range(..end.to_vec())
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn scan_range_inclusive() {
        let (mut tree, mut oracle) = new_pair();
        populate_sequential(&mut tree, &mut oracle);

        let r1 = 100usize.to_be_bytes();
        let r2 = 250usize.to_be_bytes();
        let got: Vec<_> = tree.scan(r1..=r2).collect();
        let expected: Vec<_> = oracle
            .range(r1.to_vec()..=r2.to_vec())
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn scan_range_full_and_from() {
        let (mut tree, mut oracle) = new_pair();
        populate_sequential(&mut tree, &mut oracle);

        let got_full: Vec<_> = tree.scan::<[u8], _>(..).collect();
        let expected_full: Vec<_> = oracle.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        assert_eq!(got_full, expected_full);

        let start = 4_900usize.to_be_bytes();
        let got_from: Vec<_> = tree.scan(start..).collect();
        let expected_from: Vec<_> = oracle
            .range(start.to_vec()..)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        assert_eq!(got_from, expected_from);
    }

    #[test]
    fn delete_existing_then_double_delete() {
        let (mut tree, mut oracle) = new_pair();
        populate_sequential(&mut tree, &mut oracle);

        tree.insert(b"hello", b"world");
        oracle.insert(b"hello".to_vec(), b"world".to_vec());

        assert!(tree.delete(b"hello"));
        oracle.remove(&b"hello".to_vec());
        assert!(!tree.delete(b"hello"), "double delete must return false");
        assert_eq!(tree.get(b"hello").as_deref(), None);

        tree.verify_invariants();
        assert_matches_oracle(&tree, &oracle);
    }

    #[test]
    fn max_key_value_transitions_on_single_entry_leaf() {
        let (mut tree, mut oracle) = new_pair();
        exercise_max_key_transitions(&mut tree, &mut oracle);
        assert_matches_oracle(&tree, &oracle);
    }

    #[test]
    fn max_key_value_transitions_on_populated_tree() {
        let (mut tree, mut oracle) = new_pair();
        populate_sequential(&mut tree, &mut oracle);
        exercise_max_key_transitions(&mut tree, &mut oracle);
        assert_matches_oracle(&tree, &oracle);
    }

    #[test]
    fn resurrect_deleted_key_with_overflow_value() {
        let (mut tree, mut oracle) = new_pair();
        populate_sequential(&mut tree, &mut oracle);

        let max_k = vec![b'z'; MAX_KEY_SIZE];
        let v_overflow_big = vec![4u8; 750];

        tree.insert(&max_k, b"seed");
        assert!(tree.delete(&max_k));

        tree.insert(&max_k, &v_overflow_big);
        assert_eq!(tree.get(&max_k).as_deref(), Some(v_overflow_big.as_slice()));

        assert!(tree.delete(&max_k));
        assert_eq!(tree.get(&max_k).as_deref(), None);

        tree.verify_invariants();
        assert_matches_oracle(&tree, &oracle);
    }

    #[test]
    fn chaos_mixed_ops_match_oracle() {
        let (mut tree, mut oracle) = new_pair();
        populate_sequential(&mut tree, &mut oracle);
        let mut rng = XorShift::new(0xDEAD_BEEF_CAFE_BABE);

        run_chaos(&mut tree, &mut oracle, &mut rng, 30_000);

        tree.verify_invariants();
        assert_matches_oracle(&tree, &oracle);
    }

    #[test]
    fn random_range_scans_match_oracle() {
        let (mut tree, mut oracle) = new_pair();
        let mut rng = XorShift::new(0xDEAD_BEEF_CAFE_BABE);
        run_chaos(&mut tree, &mut oracle, &mut rng, 30_000);

        for _ in 0..500 {
            let a = (rng.next_u64() as u32 % 3_200).to_be_bytes().to_vec();
            let b = (rng.next_u64() as u32 % 3_200).to_be_bytes().to_vec();
            let (a, b) = if a <= b { (a, b) } else { (b, a) };

            let got: Vec<_> = tree.scan(a.clone()..b.clone()).collect();
            let expected: Vec<_> = oracle
                .range(a.clone()..b.clone())
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            assert_eq!(got, expected);

            let mut expected_rev = expected;
            expected_rev.reverse();
            let got_rev: Vec<_> = tree.scan(a..b).rev().collect();
            assert_eq!(got_rev, expected_rev);
        }
        tree.verify_invariants();
    }

    fn delete_everything_in_random_order() -> (TestTree, Oracle, XorShift) {
        let (mut tree, mut oracle) = new_pair();
        populate_sequential(&mut tree, &mut oracle);
        let mut rng = XorShift::new(0xDEAD_BEEF_CAFE_BABE);
        run_chaos(&mut tree, &mut oracle, &mut rng, 30_000);

        let mut keys: Vec<Vec<u8>> = oracle.keys().cloned().collect();
        for i in (1..keys.len()).rev() {
            let j = rng.next_u64() as usize % (i + 1);
            keys.swap(i, j);
        }
        for k in &keys {
            assert!(tree.delete(k));
            oracle.remove(k);
        }
        (tree, oracle, rng)
    }

    #[test]
    fn delete_everything_leaves_no_leaked_pages() {
        let (tree, oracle, _) = delete_everything_in_random_order();

        assert!(oracle.is_empty());
        assert_eq!(tree.scan::<[u8], _>(..).count(), 0);
        assert_eq!(
            tree.pool.live_pages(),
            1,
            "leaked pages after deleting everything!"
        );
        tree.verify_invariants();
    }

    #[test]
    fn reinsert_after_delete_all_recycles_freelist_pages() {
        let (mut tree, mut oracle, _) = delete_everything_in_random_order();

        for i in 0usize..3_000 {
            let key = i.to_be_bytes();
            let val = if i % 4 == 0 {
                vec![0xAB; 250]
            } else {
                key.to_vec()
            };
            tree.insert(&key, &val);
            oracle.insert(key.to_vec(), val);
        }
        tree.verify_invariants();
        assert_matches_oracle(&tree, &oracle);
    }

    #[test]
    fn persistence_drop_and_reopen_with_4_frame_eviction() {
        let mut tree = TestTree::open_with_pool(4);
        let mut oracle = Oracle::new();
        let mut rng = XorShift::new(0xCAFE_BABE_1234_5678);

        // Phase 1: Populate + mixed chaos under 4-frame eviction
        populate_sequential(&mut tree, &mut oracle);
        run_recurring_chaos(&mut tree, &mut oracle, &mut rng, 10_000);
        tree.verify_invariants();

        // Phase 2: Flush, drop, reopen from disk with 4 frames
        tree.reopen(4);
        tree.verify_invariants();
        assert_matches_oracle(&tree, &oracle);

        // Phase 3: Mutate reopened DB further, then drop & reopen again
        run_recurring_chaos(&mut tree, &mut oracle, &mut rng, 10_000);
        tree.reopen(4);
        tree.verify_invariants();
        assert_matches_oracle(&tree, &oracle);

        // Phase 4: Delete everything, reopen, confirm 1 live leaf + zero leaks
        let keys: Vec<Vec<u8>> = oracle.keys().cloned().collect();
        for k in &keys {
            assert!(tree.delete(k));
            oracle.remove(k);
        }
        tree.reopen(4);
        assert_eq!(tree.scan::<[u8], _>(..).count(), 0);
        assert_eq!(tree.pool.live_pages(), 1);
        tree.verify_invariants();
    }

    fn is_empty_range(lo: &Bound<Vec<u8>>, hi: &Bound<Vec<u8>>) -> bool {
        use Bound::*;
        match (lo, hi) {
            (Included(s), Included(e)) => s > e,
            (Included(s), Excluded(e))
            | (Excluded(s), Included(e))
            | (Excluded(s), Excluded(e)) => s >= e,
            _ => false,
        }
    }

    fn tree_fwd(tree: &BTree, lo: &Bound<Vec<u8>>, hi: &Bound<Vec<u8>>) -> Vec<Entry> {
        tree.scan((lo.clone(), hi.clone())).collect()
    }

    fn tree_rev(tree: &BTree, lo: &Bound<Vec<u8>>, hi: &Bound<Vec<u8>>) -> Vec<Entry> {
        tree.scan((lo.clone(), hi.clone())).rev().collect()
    }

    fn oracle_range(oracle: &Oracle, lo: &Bound<Vec<u8>>, hi: &Bound<Vec<u8>>) -> Vec<Entry> {
        if is_empty_range(lo, hi) {
            return vec![];
        }
        oracle
            .range((lo.clone(), hi.clone()))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    fn assert_range_both_directions(
        tree: &BTree,
        oracle: &Oracle,
        lo: Bound<Vec<u8>>,
        hi: Bound<Vec<u8>>,
    ) {
        let mut expected = oracle_range(oracle, &lo, &hi);
        assert_eq!(
            tree_fwd(tree, &lo, &hi),
            expected,
            "forward mismatch for ({lo:?}, {hi:?})"
        );
        expected.reverse();
        assert_eq!(
            tree_rev(tree, &lo, &hi),
            expected,
            "reverse mismatch for ({lo:?}, {hi:?})"
        );
    }

    fn random_bound(rng: &mut XorShift) -> Bound<Vec<u8>> {
        let key = (rng.next_u64() as u32 % 3_200).to_be_bytes().to_vec();
        match rng.next_u64() % 3 {
            0 => Bound::Unbounded,
            1 => Bound::Included(key),
            _ => Bound::Excluded(key),
        }
    }

    #[test]
    fn reverse_scan_matches_oracle_for_all_bound_kinds() {
        use Bound::*;
        let (mut tree, mut oracle) = new_pair();
        populate_sequential(&mut tree, &mut oracle);

        let k = |n: usize| n.to_be_bytes().to_vec();
        let cases = [
            (Unbounded, Unbounded),
            (Unbounded, Excluded(k(233))),
            (Unbounded, Included(k(233))),
            (Included(k(100)), Included(k(250))),
            (Included(k(100)), Excluded(k(250))),
            (Excluded(k(100)), Included(k(250))),
            (Excluded(k(100)), Excluded(k(250))),
            (Included(k(4_900)), Unbounded),
            (Excluded(k(4_999)), Unbounded),
            (Included(k(9_999)), Unbounded),
            (Unbounded, Excluded(k(0))),
            (Included(k(0)), Included(k(0))),
            (Excluded(k(7)), Excluded(k(9))),
        ];
        for (lo, hi) in cases {
            assert_range_both_directions(&tree, &oracle, lo, hi);
        }
    }

    #[test]
    fn reverse_full_scan_is_exact_reverse_of_forward_with_tombstones() {
        let (mut tree, mut oracle) = new_pair();
        let mut rng = XorShift::new(0xDEAD_BEEF_CAFE_BABE);
        run_chaos(&mut tree, &mut oracle, &mut rng, 30_000);

        let mut fwd: Vec<Entry> = tree.scan::<[u8], _>(..).collect();
        let rev: Vec<Entry> = tree.scan::<[u8], _>(..).rev().collect();

        assert_eq!(fwd.len(), oracle.len());
        fwd.reverse();
        assert_eq!(rev, fwd);
    }

    #[test]
    fn reverse_scan_skips_tombstones() {
        let (mut tree, mut oracle) = new_pair();
        populate_sequential(&mut tree, &mut oracle);

        for i in (0..5_000usize).step_by(3) {
            let key = i.to_be_bytes();
            assert!(tree.delete(&key));
            oracle.remove(&key.to_vec());
        }
        tree.verify_invariants();

        let k = |n: usize| n.to_be_bytes().to_vec();
        assert_range_both_directions(&tree, &oracle, Bound::Unbounded, Bound::Unbounded);
        assert_range_both_directions(
            &tree,
            &oracle,
            Bound::Included(k(1_000)),
            Bound::Excluded(k(2_000)),
        );
    }

    #[test]
    fn double_ended_interleaved_next_and_next_back_match_oracle() {
        let (mut tree, mut oracle) = new_pair();
        let mut rng = XorShift::new(0xDEAD_BEEF_CAFE_BABE);
        run_chaos(&mut tree, &mut oracle, &mut rng, 30_000);

        for _ in 0..300 {
            let lo = random_bound(&mut rng);
            let hi = random_bound(&mut rng);

            if is_empty_range(&lo, &hi) {
                let mut it = tree.scan((lo.clone(), hi.clone()));
                assert!(it.next().is_none() && it.next_back().is_none());
                continue;
            }

            let mut t = tree.scan((lo.clone(), hi.clone()));
            let mut o = oracle.range((lo.clone(), hi.clone()));

            loop {
                let from_back = rng.next_u64() & 1 == 1;
                let (got, want) = if from_back {
                    (t.next_back(), o.next_back())
                } else {
                    (t.next(), o.next())
                };
                let want = want.map(|(k, v)| (k.clone(), v.clone()));
                assert_eq!(got, want, "interleaved mismatch for ({lo:?}, {hi:?})");
                if want.is_none() {
                    break;
                }
            }
            assert!(t.next().is_none() && t.next_back().is_none());
        }
    }

    #[test]
    fn reverse_scan_degenerate_cases() {
        let (tree, _) = new_pair();
        assert_eq!(tree.scan::<[u8], _>(..).rev().count(), 0);
        assert!(tree.scan::<[u8], _>(..).next_back().is_none());

        let (mut tree, _) = new_pair();
        for k in [b"a", b"b", b"c"] {
            tree.insert(k, k);
        }
        let keys: Vec<Vec<u8>> = tree.scan::<[u8], _>(..).rev().map(|(k, _)| k).collect();
        assert_eq!(keys, vec![b"c".to_vec(), b"b".to_vec(), b"a".to_vec()]);

        let (mut tree, mut oracle) = new_pair();
        populate_sequential(&mut tree, &mut oracle);
        let lo = 100usize.to_be_bytes();
        let hi = 200usize.to_be_bytes();
        assert_eq!(tree.scan(hi..lo).count(), 0);
        assert_eq!(tree.scan(hi..lo).rev().count(), 0);
        assert_eq!(tree.scan(lo..lo).rev().count(), 0);
        assert_eq!(tree.scan(lo..=lo).rev().count(), 1);
    }

    #[test]
    fn internal_insert_after_compaction_keeps_page_consistent() {
        let mut raw = RawPage::<PAGE_SIZE>::new();
        PageHeader::new(PageType::Internal).write(&mut raw);
        let mut page = InternalPage::open(&mut raw).unwrap();
        page.set_leftmost_child(100);

        page.insert(&[1u8; 20], 1).unwrap();
        page.insert(&[2u8; 20], 2).unwrap();
        page.insert(&[3u8; 20], 3).unwrap();
        page.delete_slot(1);
        page.insert(&[4u8; 25], 4).unwrap();

        let hdr = page.header();
        assert!(
            hdr.free_start <= hdr.free_end,
            "free_start {} > free_end {}",
            hdr.free_start,
            hdr.free_end
        );
        assert_eq!(page.slot_count(), 3);
        assert_eq!(page.key_at(0), &[1u8; 20][..]);
        assert_eq!(page.key_at(1), &[3u8; 20][..]);
        assert_eq!(page.key_at(2), &[4u8; 25][..]);
        assert_eq!(page.child_at(2), 4);
    }

    #[test]
    fn tree_stays_balanced_while_deleting_in_random_order() {
        let (mut tree, mut oracle) = new_pair();
        for i in 0usize..1_500 {
            let key = i.to_be_bytes();
            tree.insert(&key, &key);
            oracle.insert(key.to_vec(), key.to_vec());
        }
        tree.verify_invariants();

        let mut keys: Vec<Vec<u8>> = oracle.keys().cloned().collect();
        let mut rng = XorShift::new(7u64.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for i in (1..keys.len()).rev() {
            let j = rng.next_u64() as usize % (i + 1);
            keys.swap(i, j);
        }

        for (n, k) in keys.iter().enumerate() {
            assert!(tree.delete(k));
            oracle.remove(k);
            tree.verify_invariants();
            if n % 50 == 0 {
                assert_matches_oracle(&tree, &oracle);
            }
        }
        assert_eq!(tree.pool.live_pages(), 1);
    }

    fn recurring_key(rng: &mut XorShift) -> Vec<u8> {
        let key_num = (rng.next_u64() % 3_000) as u32;
        let variant = rng.next_u64() % 3;
        let key_len = 4 + ((key_num as u64 + variant * 7) as usize % (MAX_KEY_SIZE - 3));
        let mut key = vec![0u8; key_len];
        key[..4].copy_from_slice(&key_num.to_be_bytes());
        for (i, b) in key[4..].iter_mut().enumerate() {
            *b = (key_num as u8).wrapping_mul(31).wrapping_add(i as u8);
        }
        key
    }

    fn run_recurring_chaos(
        tree: &mut BTree,
        oracle: &mut Oracle,
        rng: &mut XorShift,
        steps: usize,
    ) {
        for step in 0..steps {
            let key = recurring_key(rng);
            let op = rng.next_u64() % 10;

            if op < 5 {
                let val_len = match rng.next_u64() % 5 {
                    0 => 0,
                    1 => (rng.next_u64() as usize) % (MAX_INLINE_VAL_SIZE + 1),
                    2 => MAX_INLINE_VAL_SIZE + 1 + (rng.next_u64() as usize % 400),
                    _ => 8 + (rng.next_u64() as usize % 24),
                };
                let val = vec![(rng.next_u64() & 0xFF) as u8; val_len];
                tree.insert(&key, &val);
                oracle.insert(key, val);
            } else if op < 8 {
                assert_eq!(
                    tree.delete(&key),
                    oracle.remove(&key).is_some(),
                    "delete mismatch at step {step}"
                );
            } else {
                assert_eq!(
                    tree.get(&key).as_deref(),
                    oracle.get(&key).map(Vec::as_slice),
                    "get mismatch at step {step}"
                );
            }

            if step % 500 == 499 {
                tree.verify_invariants();
            }
        }
        assert_matches_oracle(tree, oracle);
    }

    #[test]
    fn recurring_key_chaos_across_many_seeds() {
        for seed in 1u64..=16 {
            let mut tree = TestTree::open_with_pool(32);
            let mut oracle = Oracle::new();
            let mut rng = XorShift::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            run_recurring_chaos(&mut tree, &mut oracle, &mut rng, 20_000);

            let keys: Vec<Vec<u8>> = oracle.keys().cloned().collect();
            for k in &keys {
                assert!(tree.delete(k), "seed {seed}");
                oracle.remove(k);
            }
            tree.verify_invariants();
            assert_eq!(tree.pool.live_pages(), 1, "leak with seed {seed}");
        }
    }

    #[test]
    #[ignore]
    fn bench_point_lookups() {
        use std::hint::black_box;
        use std::time::Instant;

        const N: usize = 100_000;
        const LOOKUPS: usize = 2_000_000;

        let mut tree = TestTree::open_with_pool(2048);
        let mut keys: Vec<[u8; 8]> = Vec::with_capacity(N);
        for i in 0..N {
            let k = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes();
            tree.insert(&k, &k);
            keys.push(k);
        }

        let mut rng = XorShift::new(0x1234_5678_9ABC_DEF1);
        let order: Vec<usize> = (0..LOOKUPS).map(|_| rng.next_u64() as usize % N).collect();

        for &i in order.iter().take(100_000) {
            black_box(tree.get(black_box(&keys[i])));
        }

        let t = Instant::now();
        for &i in &order {
            black_box(tree.get(black_box(&keys[i])));
        }
        let elapsed = t.elapsed();
        println!(
            "point lookups: {:.1} ns/lookup ({} keys, {} pages)",
            elapsed.as_nanos() as f64 / LOOKUPS as f64,
            N,
            tree.pool.live_pages()
        );
    }

    #[test]
    #[ignore]
    fn bench_full_scan() {
        use std::hint::black_box;
        use std::time::Instant;

        const N: usize = 100_000;
        let mut tree = TestTree::open_with_pool(2048);
        for i in 0..N {
            let k = (i as u64).to_be_bytes();
            tree.insert(&k, &k);
        }

        let t = Instant::now();
        let mut total = 0usize;
        for _ in 0..20 {
            total += tree
                .scan::<[u8], _>(..)
                .map(|(k, v)| black_box(k.len() + v.len()))
                .sum::<usize>();
        }
        let elapsed = t.elapsed();
        println!(
            "full scan: {:.1} ns/entry (checksum {})",
            elapsed.as_nanos() as f64 / (20 * N) as f64,
            total
        );
    }

    struct TestDb {
        db: Option<Database>,
        path: PathBuf,
    }

    impl TestDb {
        fn open_with_pool(pool_size: usize) -> Self {
            let id = NEXT_DB_ID.fetch_add(1, AtomicOrdering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("btdb_multi_{}_{id}.db", std::process::id()));
            let _ = std::fs::remove_file(&path);
            let db = Database::open(&path, pool_size).unwrap();
            Self { db: Some(db), path }
        }

        fn reopen(&mut self, pool_size: usize) {
            drop(self.db.take());
            self.db = Some(Database::open(&self.path, pool_size).unwrap());
        }
    }

    impl Deref for TestDb {
        type Target = Database;
        fn deref(&self) -> &Database {
            self.db.as_ref().unwrap()
        }
    }

    impl Drop for TestDb {
        fn drop(&mut self) {
            drop(self.db.take());
            let _ = std::fs::remove_file(&self.path);
        }
    }

    #[test]
    fn multi_table_persistence_and_secondary_index() {
        let mut db = TestDb::open_with_pool(16);
        let cities = ["mumbai", "delhi", "blore"];
        let expected_mumbai: Vec<String> = (0..1_500usize)
            .filter(|i| cities[i % 3] == "mumbai")
            .map(|i| format!("u:{i:04}"))
            .collect();

        {
            let mut users = db.create_table("users").expect("create users");
            let mut users_city_idx = db.create_index("users", "city").expect("create index");
            let mut orders = db.create_table("orders").expect("create orders");

            assert!(
                db.create_table("users").is_none(),
                "duplicate table must fail"
            );

            for i in 0..1_500usize {
                let pk = format!("u:{i:04}");
                let city = cities[i % 3];
                let row = if i % 10 == 0 {
                    format!("{city}|user_{i:04}|{}", "x".repeat(250))
                } else {
                    format!("{city}|user_{i:04}")
                };
                users.insert(pk.as_bytes(), row.as_bytes());
                users_city_idx.insert(format!("{city}\0{pk}").as_bytes(), b"");

                orders.insert(
                    format!("o:{i:04}").as_bytes(),
                    format!("item_{i}_for_{pk}").as_bytes(),
                );
            }
            db.flush().unwrap();
        }

        db.reopen(16);

        let users = db.open_table("users").expect("open users");
        let users_city_idx = db.open_index("users", "city").expect("open index");
        let orders = db.open_table("orders").expect("open orders");

        for i in 0..1_500usize {
            let pk = format!("u:{i:04}");
            let city = cities[i % 3];
            let expected_row = if i % 10 == 0 {
                format!("{city}|user_{i:04}|{}", "x".repeat(250))
            } else {
                format!("{city}|user_{i:04}")
            };
            assert_eq!(
                users.get(pk.as_bytes()).as_deref(),
                Some(expected_row.as_bytes())
            );
            assert_eq!(
                orders.get(format!("o:{i:04}").as_bytes()).as_deref(),
                Some(format!("item_{i}_for_{pk}").as_bytes())
            );
        }

        let mumbai_pks: Vec<String> = users_city_idx
            .scan(b"mumbai\0".as_slice()..b"mumbai\x01".as_slice())
            .map(|(k, _)| {
                let sep = k.iter().position(|&b| b == 0).unwrap();
                let pk = &k[sep + 1..];
                let row = users.get(pk).expect("indexed pk must exist in users");
                assert!(row.starts_with(b"mumbai|"));
                String::from_utf8(pk.to_vec()).unwrap()
            })
            .collect();

        assert_eq!(mumbai_pks, expected_mumbai);
    }

    #[test]
    fn multi_table_drop_reclaims_and_recycles_pages() {
        let mut db = TestDb::open_with_pool(16);

        {
            let mut users = db.create_table("users").unwrap();
            let mut idx = db.create_index("users", "city").unwrap();
            let mut orders = db.create_table("orders").unwrap();

            for i in 0..1_000usize {
                let pk = format!("u:{i:04}");
                users.insert(pk.as_bytes(), vec![0xAA; 200].as_slice());
                idx.insert(format!("city\0{pk}").as_bytes(), b"");
                orders.insert(format!("o:{i:04}").as_bytes(), b"order_payload");
            }
        }

        let before = db.pool.live_pages();
        assert!(db.drop_table("orders"));
        assert!(!db.drop_table("orders"), "double drop must return false");
        assert!(db.drop_btree(&Database::index_key("users", "city")));
        assert!(db.open_table("orders").is_none());

        let after = db.pool.live_pages();
        assert!(
            after < before,
            "expected live_pages to shrink: {before} -> {after}"
        );

        // New table must recycle freed pages without extending the file
        let total_pages_before = db.pool.page_count();
        {
            let mut logs = db.create_table("logs").unwrap();
            for i in 0..200usize {
                logs.insert(format!("l:{i:04}").as_bytes(), b"log_entry");
            }
        }
        assert_eq!(db.pool.page_count(), total_pages_before);

        assert!(db.drop_table("users"));
        assert!(db.drop_table("logs"));
        db.flush().unwrap();

        db.reopen(16);
        assert_eq!(
            db.pool.live_pages(),
            1,
            "expected only empty catalog root leaf"
        );
    }

    #[test]
    fn multi_table_shared_handles_stay_synced_across_root_splits() {
        let db = TestDb::open_with_pool(16);
        let mut h1 = db.create_table("items").unwrap();
        let h2 = db.open_table("items").unwrap();

        for i in 0..1_000usize {
            let k = i.to_be_bytes();
            h1.insert(&k, &k);
        }

        // h2 must see all keys even after h1 triggered multiple root splits
        for i in 0..1_000usize {
            let k = i.to_be_bytes();
            assert_eq!(h2.get(&k).as_deref(), Some(k.as_slice()));
        }
    }

    #[test]
    fn latch_frame_no_torn_reads_under_contention() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        let frame = Arc::new(LatchFrame::new());
        {
            // Seed initial consistent pattern
            let mut g = frame.lock_write();
            g.0.fill(0);
        }

        let stop = Arc::new(AtomicBool::new(false));
        let mut handles = Vec::new();

        // 4 writer threads writing monotonically increasing full-page patterns
        for w_id in 0..4u64 {
            let frame = Arc::clone(&frame);
            handles.push(std::thread::spawn(move || {
                for step in 1..15_000u64 {
                    let mut g = frame.lock_write();
                    let stamp = (w_id << 48) | step;
                    for chunk in g.0.chunks_exact_mut(8) {
                        chunk.copy_from_slice(&stamp.to_ne_bytes());
                    }
                }
            }));
        }

        // 8 optimistic reader threads verifying every 8-byte word on the page matches!
        for _ in 0..8 {
            let frame = Arc::clone(&frame);
            let stop = Arc::clone(&stop);
            handles.push(std::thread::spawn(move || {
                let mut buf = RawPage::new();
                while !stop.load(AtomicOrdering::Relaxed) {
                    frame.read_optimistic(&mut buf);
                    let first = u64::from_ne_bytes(buf.0[0..8].try_into().unwrap());
                    for chunk in buf.0.chunks_exact(8) {
                        let word = u64::from_ne_bytes(chunk.try_into().unwrap());
                        assert_eq!(word, first, "TORN READ DETECTED!");
                    }
                }
            }));
        }

        // Wait for all 4 writers to finish, then stop readers
        for h in handles.drain(..4) {
            h.join().unwrap();
        }
        stop.store(true, AtomicOrdering::Relaxed);
        for h in handles {
            h.join().unwrap();
        }
    }
}

fn main() -> std::io::Result<()> {
    // Run 1: Open (or create) data.db and write to a "users" table
    {
        let db = Database::open("data.db", 1024)?;
        let mut users = db
            .open_table("users")
            .unwrap_or_else(|| db.create_table("users").unwrap());

        users.insert(b"u:1", b"Alice");
        users.insert(b"u:2", b"Bob");
        db.flush()?;
    }

    // Run 2: Reopen data.db and read back from disk
    {
        let db = Database::open("data.db", 1024)?;
        let users = db.open_table("users").expect("users table should exist");

        println!(
            "u:1 => {:?}",
            users
                .get(b"u:1")
                .map(|v| String::from_utf8_lossy(&v).into_owned())
        );
        for (k, v) in users.scan::<[u8], _>(..) {
            println!(
                "  {} => {}",
                String::from_utf8_lossy(&k),
                String::from_utf8_lossy(&v)
            );
        }
    }

    Ok(())
}
