use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ops::RangeBounds;
use std::path::Path;
use std::rc::Rc;
use crate::{BTreeScanIter, PageId, PageType, RawBTree};
use crate::pool::BufferPool;

pub struct Database {
    pub(crate) pool: Rc<BufferPool>,
    open_roots: RefCell<HashMap<Vec<u8>, Rc<Cell<PageId>>>>,
}

#[derive(Clone)]
pub struct TableHandle {
    pool: Rc<BufferPool>,
    catalog_key: Vec<u8>,
    root: Rc<Cell<PageId>>,
}

impl Database {
    pub(crate) fn open(path: impl AsRef<Path>, pool_size: usize) -> std::io::Result<Self> {
        Ok(Self {
            pool: Rc::new(BufferPool::open(path, pool_size)?),
            open_roots: RefCell::new(HashMap::new()),
        })
    }

    pub(crate) fn flush(&self) -> std::io::Result<()> {
        self.pool.flush_all()
    }

    fn table_key(name: &str) -> Vec<u8> {
        format!("t:{name}").into_bytes()
    }

    pub(crate) fn index_key(table: &str, index: &str) -> Vec<u8> {
        format!("i:{table}/{index}").into_bytes()
    }

    fn create_btree(&self, catalog_key: Vec<u8>) -> Option<TableHandle> {
        let cat_root = self.pool.root_page();
        if RawBTree::get(&self.pool, cat_root, &catalog_key).is_some() {
            return None; // Already exists!
        }

        let new_root = self.pool.new_page(PageType::Leaf).page_id();
        let mut cat_mut = cat_root;
        RawBTree::insert(&self.pool, &mut cat_mut, &catalog_key, &new_root.to_le_bytes());
        if cat_mut != cat_root {
            self.pool.set_root_page(cat_mut);
        }

        let root_cell = Rc::new(Cell::new(new_root));
        self.open_roots
            .borrow_mut()
            .insert(catalog_key.clone(), Rc::clone(&root_cell));

        Some(TableHandle {
            pool: Rc::clone(&self.pool),
            catalog_key,
            root: root_cell,
        })
    }

    fn open_btree(&self, catalog_key: Vec<u8>) -> Option<TableHandle> {
        if let Some(cell) = self.open_roots.borrow().get(&catalog_key) {
            return Some(TableHandle {
                pool: Rc::clone(&self.pool),
                catalog_key,
                root: Rc::clone(cell),
            });
        }

        let cat_root = self.pool.root_page();
        let bytes = RawBTree::get(&self.pool, cat_root, &catalog_key)?;
        let root_page = PageId::from_le_bytes(bytes.try_into().unwrap());

        let root_cell = Rc::new(Cell::new(root_page));
        self.open_roots
            .borrow_mut()
            .insert(catalog_key.clone(), Rc::clone(&root_cell));

        Some(TableHandle {
            pool: Rc::clone(&self.pool),
            catalog_key,
            root: root_cell,
        })
    }

    pub(crate) fn drop_btree(&self, catalog_key: &[u8]) -> bool {
        if let Some(cell) = self.open_roots.borrow().get(catalog_key) {
            assert_eq!(
                Rc::strong_count(cell),
                1,
                "cannot drop table/index while handles are still open"
            );
        }

        let mut cat_root = self.pool.root_page();
        let old_cat = cat_root;
        let Some(bytes) = RawBTree::get(&self.pool, cat_root, catalog_key) else {
            return false;
        };
        let target_root = PageId::from_le_bytes(bytes.try_into().unwrap());

        assert!(RawBTree::delete(&self.pool, &mut cat_root, catalog_key));
        if cat_root != old_cat {
            self.pool.set_root_page(cat_root);
        }
        self.open_roots.borrow_mut().remove(catalog_key);

        RawBTree::free_all(&self.pool, target_root);
        true
    }

    // Ergonomic wrappers:
    pub(crate) fn create_table(&self, name: &str) -> Option<TableHandle> {
        self.create_btree(Self::table_key(name))
    }
    pub(crate) fn open_table(&self, name: &str) -> Option<TableHandle> {
        self.open_btree(Self::table_key(name))
    }
    pub(crate) fn drop_table(&self, name: &str) -> bool {
        self.drop_btree(&Self::table_key(name))
    }
    pub(crate) fn create_index(&self, table: &str, index: &str) -> Option<TableHandle> {
        self.create_btree(Self::index_key(table, index))
    }
    pub(crate) fn open_index(&self, table: &str, index: &str) -> Option<TableHandle> {
        self.open_btree(Self::index_key(table, index))
    }
}

impl TableHandle {
    pub(crate) fn get(&self, key: &[u8]) -> Option<Vec<u8>> {
        RawBTree::get(&self.pool, self.root.get(), key)
    }

    pub(crate) fn insert(&mut self, key: &[u8], val: &[u8]) {
        let old_root = self.root.get();
        let mut new_root = old_root;
        RawBTree::insert(&self.pool, &mut new_root, key, val);
        if new_root != old_root {
            self.root.set(new_root);
            self.persist_root(new_root);
        }
    }

    pub(crate) fn delete(&mut self, key: &[u8]) -> bool {
        let old_root = self.root.get();
        let mut new_root = old_root;
        let deleted = RawBTree::delete(&self.pool, &mut new_root, key);
        if new_root != old_root {
            self.root.set(new_root);
            self.persist_root(new_root);
        }
        deleted
    }

    pub(crate) fn scan<K, R>(&self, range: R) -> BTreeScanIter<'_>
    where
        K: AsRef<[u8]> + ?Sized,
        R: RangeBounds<K>,
    {
        RawBTree::scan(&self.pool, self.root.get(), range)
    }

    fn persist_root(&self, new_root: PageId) {
        let mut cat_root = self.pool.root_page();
        let old_cat = cat_root;
        RawBTree::insert(&self.pool, &mut cat_root, &self.catalog_key, &new_root.to_le_bytes());
        if cat_root != old_cat {
            self.pool.set_root_page(cat_root);
        }
    }
}