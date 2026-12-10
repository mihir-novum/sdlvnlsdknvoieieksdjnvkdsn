use crate::{PAGE_SIZE, PageId, RawPage};
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::Path;

pub struct DiskManager {
    file: File,
}

impl DiskManager {
    pub fn open(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(path)?;
        Ok(Self { file })
    }

    pub fn file_len(&self) -> std::io::Result<u64> {
        Ok(self.file.metadata()?.len())
    }

    pub fn read_page(&self, id: PageId, buf: &mut RawPage) -> std::io::Result<()> {
        let offset = id as u64 * PAGE_SIZE as u64;
        self.file.read_exact_at(&mut buf.0, offset)
    }

    pub fn write_page(&self, id: PageId, buf: &RawPage) -> std::io::Result<()> {
        let offset = id as u64 * PAGE_SIZE as u64;
        self.file.write_all_at(&buf.0, offset)
    }

    pub fn sync(&self) -> std::io::Result<()> {
        self.file.sync_all()
    }
}
