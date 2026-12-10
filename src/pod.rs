/// SAFETY: Implementor MUST be `#[repr(C)]`, have ZERO padding bytes,
/// and accept all bit patterns (no enums, `bool`, `char`, or references).
pub unsafe trait Pod: Copy + 'static {}

#[inline]
pub fn pod_from_bytes<T: Pod>(bytes: &[u8]) -> &T {
    debug_assert_eq!(bytes.len(), size_of::<T>());
    let ptr = bytes.as_ptr().cast::<T>();
    debug_assert!(ptr.is_aligned(), "unaligned pod_from_bytes");
    unsafe { &*ptr }
}

#[inline]
pub fn pod_from_bytes_mut<T: Pod>(bytes: &mut [u8]) -> &mut T {
    debug_assert_eq!(bytes.len(), size_of::<T>());
    let ptr = bytes.as_mut_ptr().cast::<T>();
    debug_assert!(ptr.is_aligned(), "unaligned pod_from_bytes_mut");
    unsafe { &mut *ptr }
}

#[inline]
pub fn pod_slice_from_bytes<T: Pod>(bytes: &[u8]) -> &[T] {
    if bytes.is_empty() {
        return &[];
    }
    debug_assert_eq!(bytes.len() % size_of::<T>(), 0);
    let ptr = bytes.as_ptr().cast::<T>();
    debug_assert!(ptr.is_aligned(), "unaligned pod_slice_from_bytes");
    unsafe { std::slice::from_raw_parts(ptr, bytes.len() / size_of::<T>()) }
}

#[inline]
pub fn pod_slice_from_bytes_mut<T: Pod>(bytes: &mut [u8]) -> &mut [T] {
    if bytes.is_empty() {
        return &mut [];
    }
    debug_assert_eq!(bytes.len() % size_of::<T>(), 0);
    let ptr = bytes.as_mut_ptr().cast::<T>();
    debug_assert!(ptr.is_aligned(), "unaligned pod_slice_from_bytes_mut");
    unsafe { std::slice::from_raw_parts_mut(ptr, bytes.len() / size_of::<T>()) }
}