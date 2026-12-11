use crate::{PAGE_SIZE, RawPage};
use parking_lot::{Mutex, MutexGuard};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering, fence};

const PAGE_WORDS: usize = PAGE_SIZE / 8;
const _: () = assert!(PAGE_SIZE % 8 == 0, "PAGE_SIZE must be a multiple of 8");

#[repr(align(64))]
struct AtomicRawPage {
    words: [AtomicU64; PAGE_WORDS],
}

impl AtomicRawPage {
    fn new() -> Self {
        Self {
            words: [const { AtomicU64::new(0) }; PAGE_WORDS],
        }
    }

    #[inline]
    fn load_relaxed_into(&self, dst: &mut RawPage) {
        for (dst_chunk, src_word) in dst.0.chunks_exact_mut(8).zip(self.words.iter()) {
            dst_chunk.copy_from_slice(&src_word.load(AtomicOrdering::Relaxed).to_ne_bytes());
        }
    }

    #[inline]
    fn store_relaxed_from(&self, src: &RawPage) {
        for (dst_word, src_chunk) in self.words.iter().zip(src.0.chunks_exact(8)) {
            let val = u64::from_ne_bytes(src_chunk.try_into().unwrap());
            dst_word.store(val, AtomicOrdering::Relaxed);
        }
    }
}

struct VersionLatch {
    version: AtomicU64,
    write_mutex: Mutex<()>,
}

impl VersionLatch {
    fn new() -> Self {
        Self {
            version: AtomicU64::new(0),
            write_mutex: Mutex::new(()),
        }
    }

    /// Wait until version is even (unlocked) and return it.
    #[inline]
    fn read_begin(&self) -> u64 {
        let mut spins = 0u32;
        loop {
            let v = self.version.load(AtomicOrdering::Acquire);
            if v & 1 == 0 {
                return v;
            }
            spins += 1;
            if spins < 64 {
                std::hint::spin_loop();
            } else {
                // Contended writer: park cleanly on parking_lot instead of burning CPU
                drop(self.write_mutex.lock());
                spins = 0;
            }
        }
    }

    /// Returns true iff no writer started after `read_begin()` returned `v1`.
    #[inline]
    fn read_validate(&self, v1: u64) -> bool {
        fence(AtomicOrdering::Acquire);
        self.version.load(AtomicOrdering::Relaxed) == v1
    }
}

/// Combines an `AtomicRawPage` with its `VersionLatch`.
pub struct LatchFrame {
    latch: VersionLatch,
    data: AtomicRawPage,
}

impl LatchFrame {
    pub(crate) fn new() -> Self {
        Self {
            latch: VersionLatch::new(),
            data: AtomicRawPage::new(),
        }
    }

    /// Lock-free optimistic read: loops until a consistent snapshot is copied into `dst`.
    /// Returns the validated even version (useful for OLC parent->child coupling).
    #[inline]
    pub(crate) fn read_optimistic(&self, dst: &mut RawPage) -> u64 {
        loop {
            let v1 = self.latch.read_begin();
            self.data.load_relaxed_into(dst);
            if self.latch.read_validate(v1) {
                return v1;
            }
        }
    }

    /// Acquire exclusive write access, returning an RAII `RawPage` buffer guard.
    pub fn lock_write(&self) -> LatchWriteGuard<'_> {
        let _guard = self.latch.write_mutex.lock();
        let v = self.latch.version.load(AtomicOrdering::Relaxed);
        debug_assert_eq!(v & 1, 0, "version must be even under write_mutex");

        let mut local = RawPage::new();
        self.data.load_relaxed_into(&mut local);

        LatchWriteGuard {
            frame: self,
            _guard,
            even_version: v,
            local,
            dirty: false,
        }
    }
}

pub struct LatchWriteGuard<'a> {
    frame: &'a LatchFrame,
    _guard: MutexGuard<'a, ()>,
    even_version: u64,
    local: RawPage,
    dirty: bool,
}

impl Deref for LatchWriteGuard<'_> {
    type Target = RawPage;
    #[inline(always)]
    fn deref(&self) -> &RawPage {
        &self.local
    }
}

impl DerefMut for LatchWriteGuard<'_> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut RawPage {
        self.dirty = true;
        &mut self.local
    }
}

impl Drop for LatchWriteGuard<'_> {
    fn drop(&mut self) {
        if self.dirty {
            // Publish odd version + Release fence BEFORE mutating AtomicRawPage words
            self.frame
                .latch
                .version
                .store(self.even_version + 1, AtomicOrdering::Relaxed);
            fence(AtomicOrdering::Release);

            self.frame.data.store_relaxed_from(&self.local);

            // Publish next even version so readers see the complete update atomically
            self.frame
                .latch
                .version
                .store(self.even_version + 2, AtomicOrdering::Release);
        }
    }
}
