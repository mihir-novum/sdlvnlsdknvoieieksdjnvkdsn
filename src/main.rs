type PageId = u32;

const PAGE_SIZE: usize = 128;
const PAGE_HEADER_SIZE: usize = 24;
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

fn main() {
    let mut arena = PageArena::new();
    arena.alloc(PageType::Leaf);
    arena.alloc(PageType::Leaf);
    let id = arena.alloc(PageType::Leaf);
    arena.alloc(PageType::Leaf);
    arena.free(id);

    println!("{:?}", arena.pages);
}
