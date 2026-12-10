use crate::disk::DiskManager;
use crate::pod::{pod_from_bytes, pod_from_bytes_mut};
use crate::{MetaPage, PageHeader, PageId, PageType, RawPage, META_PAGE_ID, NULL_PAGE_ID, PAGE_HEADER_SIZE, PAGE_SIZE, OVERFLOW_CHUNK_SIZE};
use std::cell::{Ref, RefCell, RefMut};
use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
use std::path::Path;

struct FrameMeta {
    page_id: PageId,
    pin_count: u32,
    is_dirty: bool,
    ref_bit: bool,
}

pub struct PoolState {
    pub(crate) meta: MetaPage,
    meta_dirty: bool,
    page_table: HashMap<PageId, usize>,
    frames_meta: Vec<FrameMeta>,
    free_frames: Vec<usize>,
    clock_hand: usize,
}

pub struct BufferPool {
    disk: DiskManager,
    frames: Vec<RefCell<RawPage>>,
    pub state: RefCell<PoolState>,
}

pub struct PageReadGuard<'a> {
    pool: &'a BufferPool,
    frame_idx: usize,
    page_id: PageId,
    data: Ref<'a, RawPage>,
}

impl Deref for PageReadGuard<'_> {
    type Target = RawPage;
    #[inline(always)]
    fn deref(&self) -> &RawPage {
        &self.data
    }
}

impl Drop for PageReadGuard<'_> {
    fn drop(&mut self) {
        self.pool.unpin(self.frame_idx, false);
    }
}

pub struct PageWriteGuard<'a> {
    pool: &'a BufferPool,
    frame_idx: usize,
    page_id: PageId,
    data: RefMut<'a, RawPage>,
}

impl PageWriteGuard<'_> {
    #[inline(always)]
    pub(crate) fn page_id(&self) -> PageId {
        self.page_id
    }
}

impl Deref for PageWriteGuard<'_> {
    type Target = RawPage;
    #[inline(always)]
    fn deref(&self) -> &RawPage {
        &self.data
    }
}

impl DerefMut for PageWriteGuard<'_> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut RawPage {
        &mut self.data
    }
}

impl Drop for PageWriteGuard<'_> {
    fn drop(&mut self) {
        self.pool.unpin(self.frame_idx, true);
    }
}

impl BufferPool {
    pub(crate) fn open(path: impl AsRef<Path>, pool_size: usize) -> std::io::Result<Self> {
        assert!(pool_size >= 4, "pool_size must be at least 4 frames");
        let disk = DiskManager::open(path)?;
        let file_len = disk.file_len()?;

        let meta = if file_len == 0 {
            // Fresh DB: initialize Page 1 (empty Leaf root) and Page 0 (MetaPage)
            let mut page1 = RawPage::new();
            PageHeader::new(PageType::Leaf).write(&mut page1);
            disk.write_page(1, &page1)?;

            let meta = MetaPage {
                magic: *b"BTDB",
                version: 1,
                page_size: PAGE_SIZE as u32,
                root_page: 1,
                page_count: 2,
                free_head: NULL_PAGE_ID,
            };
            let mut page0 = RawPage::new();
            *pod_from_bytes_mut::<MetaPage>(&mut page0.0[..size_of::<MetaPage>()]) = meta;
            disk.write_page(META_PAGE_ID, &page0)?;
            disk.sync()?;
            meta
        } else {
            assert!(
                file_len >= PAGE_SIZE as u64 && file_len % PAGE_SIZE as u64 == 0,
                "corrupt db file length: {file_len}"
            );
            let mut page0 = RawPage::new();
            disk.read_page(META_PAGE_ID, &mut page0)?;
            let meta = *pod_from_bytes::<MetaPage>(&page0.0[..size_of::<MetaPage>()]);
            assert_eq!(&meta.magic, b"BTDB", "invalid DB magic");
            assert_eq!(meta.version, 1, "unsupported DB version");
            assert_eq!(
                meta.page_size, PAGE_SIZE as u32,
                "DB was created with PAGE_SIZE={}, but compiled with {PAGE_SIZE}",
                meta.page_size
            );
            assert!(file_len >= meta.page_count as u64 * PAGE_SIZE as u64);
            meta
        };

        let frames = (0..pool_size)
            .map(|_| RefCell::new(RawPage::new()))
            .collect();
        let frames_meta = (0..pool_size)
            .map(|_| FrameMeta {
                page_id: NULL_PAGE_ID,
                pin_count: 0,
                is_dirty: false,
                ref_bit: false,
            })
            .collect();
        let free_frames = (0..pool_size).rev().collect();

        Ok(Self {
            disk,
            frames,
            state: RefCell::new(PoolState {
                meta,
                meta_dirty: false,
                page_table: HashMap::with_capacity(pool_size),
                frames_meta,
                free_frames,
                clock_hand: 0,
            }),
        })
    }

    pub(crate) fn root_page(&self) -> PageId {
        self.state.borrow().meta.root_page
    }

    pub(crate) fn set_root_page(&self, root: PageId) {
        let mut st = self.state.borrow_mut();
        st.meta.root_page = root;
        st.meta_dirty = true;
    }

    pub(crate) fn page_count(&self) -> u32 {
        self.state.borrow().meta.page_count
    }

    /// Pick a free frame or evict an unpinned frame using Clock replacement.
    fn claim_frame(&self, st: &mut PoolState) -> usize {
        if let Some(idx) = st.free_frames.pop() {
            return idx;
        }
        let n = st.frames_meta.len();
        for _ in 0..(n * 2) {
            let idx = st.clock_hand;
            st.clock_hand = (idx + 1) % n;

            let fm = &mut st.frames_meta[idx];
            if fm.pin_count > 0 {
                continue;
            }
            if fm.ref_bit {
                fm.ref_bit = false;
                continue;
            }

            let victim_page = fm.page_id;
            if fm.is_dirty {
                let raw = self.frames[idx].borrow();
                self.disk
                    .write_page(victim_page, &raw)
                    .expect("failed to flush victim page");
                fm.is_dirty = false;
            }
            st.page_table.remove(&victim_page);
            return idx;
        }
        panic!("BufferPool exhausted: all {n} frames are pinned!");
    }

    /// Ensure `page_id` is loaded in a frame, pin it, and return `frame_idx`.
    fn pin_page(&self, page_id: PageId) -> usize {
        assert_ne!(page_id, NULL_PAGE_ID, "cannot fetch NULL_PAGE_ID");
        assert_ne!(page_id, META_PAGE_ID, "cannot fetch MetaPage as data page");

        let mut st = self.state.borrow_mut();
        if let Some(&idx) = st.page_table.get(&page_id) {
            let fm = &mut st.frames_meta[idx];
            fm.pin_count += 1;
            fm.ref_bit = true;
            return idx;
        }

        assert!(
            page_id < st.meta.page_count,
            "page_id {page_id} out of range"
        );
        let idx = self.claim_frame(&mut st);
        {
            let mut raw = self.frames[idx].borrow_mut();
            self.disk
                .read_page(page_id, &mut raw)
                .expect("failed to read page from disk");
        }
        st.frames_meta[idx] = FrameMeta {
            page_id,
            pin_count: 1,
            is_dirty: false,
            ref_bit: true,
        };
        st.page_table.insert(page_id, idx);
        idx
    }

    fn unpin(&self, frame_idx: usize, dirty: bool) {
        let mut st = self.state.borrow_mut();
        let fm = &mut st.frames_meta[frame_idx];
        debug_assert!(fm.pin_count > 0);
        fm.pin_count -= 1;
        if dirty {
            fm.is_dirty = true;
        }
    }

    pub(crate) fn fetch_read(&self, page_id: PageId) -> PageReadGuard<'_> {
        let frame_idx = self.pin_page(page_id);
        PageReadGuard {
            pool: self,
            frame_idx,
            page_id,
            data: self.frames[frame_idx].borrow(),
        }
    }

    pub(crate) fn fetch_write(&self, page_id: PageId) -> PageWriteGuard<'_> {
        let frame_idx = self.pin_page(page_id);
        PageWriteGuard {
            pool: self,
            frame_idx,
            page_id,
            data: self.frames[frame_idx].borrow_mut(),
        }
    }

    pub(crate) fn new_page(&self, page_type: PageType) -> PageWriteGuard<'_> {
        assert!(
            page_type == PageType::Leaf
                || page_type == PageType::Internal
                || page_type == PageType::Overflow
        );

        let (frame_idx, page_id) = {
            let mut st = self.state.borrow_mut();
            if st.meta.free_head != NULL_PAGE_ID {
                let id = st.meta.free_head;
                // Load freed page (either from cache or disk) to pop `next_page`
                let idx = if let Some(&cached) = st.page_table.get(&id) {
                    assert_eq!(st.frames_meta[cached].pin_count, 0);
                    cached
                } else {
                    let idx = self.claim_frame(&mut st);
                    self.disk
                        .read_page(id, &mut self.frames[idx].borrow_mut())
                        .expect("failed to read free page");
                    st.page_table.insert(id, idx);
                    idx
                };

                let next_free = {
                    let mut raw = self.frames[idx].borrow_mut();
                    let old_hdr = PageHeader::read(&raw).expect("corrupt free page");
                    assert_eq!(old_hdr.page_type(), PageType::Free, "corrupt freelist {id}");
                    let next = old_hdr.next_page;
                    #[cfg(debug_assertions)]
                    raw.0.fill(0);
                    PageHeader::new(page_type).write(&mut raw);
                    next
                };

                st.meta.free_head = next_free;
                st.meta_dirty = true;
                st.frames_meta[idx] = FrameMeta {
                    page_id: id,
                    pin_count: 1,
                    is_dirty: true,
                    ref_bit: true,
                };
                (idx, id)
            } else {
                let id = st.meta.page_count;
                assert_ne!(id, NULL_PAGE_ID);
                st.meta.page_count += 1;
                st.meta_dirty = true;

                let idx = self.claim_frame(&mut st);
                {
                    let mut raw = self.frames[idx].borrow_mut();
                    #[cfg(debug_assertions)]
                    raw.0.fill(0);
                    PageHeader::new(page_type).write(&mut raw);
                }
                st.frames_meta[idx] = FrameMeta {
                    page_id: id,
                    pin_count: 1,
                    is_dirty: true,
                    ref_bit: true,
                };
                st.page_table.insert(id, idx);
                (idx, id)
            }
        };

        PageWriteGuard {
            pool: self,
            frame_idx,
            page_id,
            data: self.frames[frame_idx].borrow_mut(),
        }
    }

    pub(crate) fn free_page(&self, page_id: PageId) {
        assert_ne!(page_id, NULL_PAGE_ID);
        assert_ne!(page_id, META_PAGE_ID);

        let mut st = self.state.borrow_mut();
        let idx = if let Some(&cached) = st.page_table.get(&page_id) {
            assert_eq!(
                st.frames_meta[cached].pin_count, 0,
                "cannot free pinned page {page_id}"
            );
            cached
        } else {
            let idx = self.claim_frame(&mut st);
            self.disk
                .read_page(page_id, &mut self.frames[idx].borrow_mut())
                .expect("failed to read page to free");
            st.page_table.insert(page_id, idx);
            idx
        };

        let old_free_head = st.meta.free_head;
        {
            let mut raw = self.frames[idx].borrow_mut();
            let hdr = PageHeader::read_mut(&mut raw).expect("corrupt page on free");
            assert_ne!(hdr.page_type(), PageType::Free, "double free {page_id}");
            hdr.page_type = PageType::Free as u8;
            hdr.next_page = old_free_head;
        }
        st.meta.free_head = page_id;
        st.meta_dirty = true;
        st.frames_meta[idx] = FrameMeta {
            page_id,
            pin_count: 0,
            is_dirty: true,
            ref_bit: false,
        };
    }

    pub fn flush_all(&self) -> std::io::Result<()> {
        let mut st = self.state.borrow_mut();
        for (idx, fm) in st.frames_meta.iter_mut().enumerate() {
            if fm.page_id != NULL_PAGE_ID && fm.is_dirty {
                assert_eq!(
                    fm.pin_count, 0,
                    "flush_all while page {} pinned",
                    fm.page_id
                );
                let raw = self.frames[idx].borrow();
                self.disk.write_page(fm.page_id, &raw)?;
                fm.is_dirty = false;
            }
        }
        if st.meta_dirty {
            let mut page0 = RawPage::new();
            *pod_from_bytes_mut::<MetaPage>(&mut page0.0[..size_of::<MetaPage>()]) = st.meta;
            self.disk.write_page(META_PAGE_ID, &page0)?;
            st.meta_dirty = false;
        }
        self.disk.sync()
    }
}

impl BufferPool {
    pub(crate) fn alloc_overflow_chain(&self, val: &[u8]) -> PageId {
        let mut next_id = NULL_PAGE_ID;
        for chunk in val.chunks(OVERFLOW_CHUNK_SIZE).rev() {
            let mut guard = self.new_page(PageType::Overflow);
            let id = guard.page_id();
            guard.0[PAGE_HEADER_SIZE..PAGE_HEADER_SIZE + chunk.len()].copy_from_slice(chunk);
            let hdr = PageHeader::read_mut(&mut guard).unwrap();
            hdr.slot_count = chunk.len() as u16;
            hdr.next_page = next_id;
            next_id = id;
        }
        next_id
    }

    pub(crate) fn read_overflow_chain(&self, mut curr: PageId, total_len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(total_len);
        while curr != NULL_PAGE_ID {
            let guard = self.fetch_read(curr);
            let hdr = PageHeader::read(&guard).unwrap();
            debug_assert_eq!(hdr.page_type(), PageType::Overflow);
            let len = hdr.slot_count as usize;
            out.extend_from_slice(&guard.0[PAGE_HEADER_SIZE..PAGE_HEADER_SIZE + len]);
            curr = hdr.next_page;
        }
        debug_assert_eq!(out.len(), total_len);
        out
    }

    pub fn free_overflow_chain(&self, mut curr: PageId) {
        while curr != NULL_PAGE_ID {
            let next = {
                let guard = self.fetch_read(curr);
                let hdr = PageHeader::read(&guard).unwrap();
                debug_assert_eq!(hdr.page_type(), PageType::Overflow);
                hdr.next_page
            }; // guard drops here -> pin_count == 0!
            self.free_page(curr);
            curr = next;
        }
    }
}

impl BufferPool {
    fn freelist_len(&self) -> usize {
        let mut count = 0usize;
        let mut curr = self.state.borrow().meta.free_head;
        while curr != NULL_PAGE_ID {
            let guard = self.fetch_read(curr);
            curr = PageHeader::read(&guard).unwrap().next_page;
            count += 1;
        }
        count
    }

    /// Live tree + overflow pages (excludes MetaPage 0 and freed pages).
    pub(crate) fn live_pages(&self) -> usize {
        self.page_count() as usize - 1 - self.freelist_len()
    }
}

impl Drop for BufferPool {
    fn drop(&mut self) {
        let _ = self.flush_all();
    }
}
