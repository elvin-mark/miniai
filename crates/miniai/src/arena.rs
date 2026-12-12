use crate::error::{Error, Result};
use crate::format::MINIAI_ALIGNMENT;
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ptr::NonNull;

pub struct AlignedBuffer {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: AlignedBuffer owns its allocation exclusively.
unsafe impl Send for AlignedBuffer {}
// SAFETY: AlignedBuffer has no interior mutability.
unsafe impl Sync for AlignedBuffer {}

impl AlignedBuffer {
    pub fn new_zeroed(size: usize, align: usize) -> Result<Self> {
        let align = if align.is_power_of_two() && align >= MINIAI_ALIGNMENT {
            align
        } else {
            MINIAI_ALIGNMENT
        };
        let size = size.max(align);
        let layout = Layout::from_size_align(size, align)
            .map_err(|_| Error::OutOfMemory("Invalid aligned layout".into()))?;
        // SAFETY: layout has non-zero size and power-of-two alignment.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw)
            .ok_or_else(|| Error::OutOfMemory(format!("Failed to allocate {size} bytes")))?;
        Ok(Self { ptr, layout })
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: ptr is valid for layout.size() bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr is valid for layout.size() bytes.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.layout.size()) }
    }

    pub fn len(&self) -> usize {
        self.layout.size()
    }

    pub fn is_empty(&self) -> bool {
        self.layout.size() == 0
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        // SAFETY: ptr was allocated with self.layout.
        unsafe {
            dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

pub fn alloc_aligned_f32(len: usize) -> Result<AlignedF32> {
    let bytes = len
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| Error::OutOfMemory("f32 buffer size overflow".into()))?;
    let buf = AlignedBuffer::new_zeroed(bytes.max(MINIAI_ALIGNMENT), MINIAI_ALIGNMENT)?;
    Ok(AlignedF32 { buf, len })
}

pub struct AlignedF32 {
    buf: AlignedBuffer,
    len: usize,
}

impl AlignedF32 {
    pub fn new(len: usize) -> Result<Self> {
        alloc_aligned_f32(len)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[f32] {
        let ptr = self.buf.as_slice().as_ptr().cast::<f32>();
        // SAFETY: AlignedBuffer is 64-byte aligned and sized for at least `self.len` f32s, zero-initialized.
        unsafe { std::slice::from_raw_parts(ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        let ptr = self.buf.as_mut_slice().as_mut_ptr().cast::<f32>();
        // SAFETY: AlignedBuffer is 64-byte aligned and sized for at least `self.len` f32s.
        unsafe { std::slice::from_raw_parts_mut(ptr, self.len) }
    }

    pub fn zero(&mut self) {
        self.as_mut_slice().fill(0.0);
    }
}

pub struct Arena {
    buf: AlignedBuffer,
    offset: usize,
    peak: usize,
}

impl Arena {
    pub fn new(capacity: usize) -> Result<Self> {
        let buf = AlignedBuffer::new_zeroed(capacity, MINIAI_ALIGNMENT)?;
        Ok(Self {
            buf,
            offset: 0,
            peak: 0,
        })
    }

    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    pub fn mark(&self) -> usize {
        self.offset
    }

    pub fn rewind(&mut self, mark: usize) {
        if mark <= self.buf.len() {
            self.offset = mark;
        }
    }

    pub fn reset(&mut self) {
        self.offset = 0;
    }

    pub fn peak(&self) -> usize {
        self.peak
    }

    pub fn alloc_bytes(&mut self, size: usize, alignment: usize) -> Result<&mut [u8]> {
        let align = if alignment.is_power_of_two() && alignment > 0 {
            alignment
        } else {
            MINIAI_ALIGNMENT
        };
        let base = self.buf.as_mut_slice().as_ptr() as usize;
        let cur = base + self.offset;
        let aligned = (cur + align - 1) & !(align - 1);
        let pad = aligned - cur;
        let needed = pad
            .checked_add(size)
            .ok_or_else(|| Error::OutOfMemory("Arena overflow".into()))?;
        if self.offset + needed > self.buf.len() {
            return Err(Error::OutOfMemory(format!(
                "Arena out of memory: capacity={}, requested={}, offset={}",
                self.buf.len(),
                size,
                self.offset
            )));
        }
        let start = self.offset + pad;
        self.offset += needed;
        if self.offset > self.peak {
            self.peak = self.offset;
        }
        Ok(&mut self.buf.as_mut_slice()[start..start + size])
    }

    pub fn alloc_f32(&mut self, len: usize) -> Result<&mut [f32]> {
        let bytes = len
            .checked_mul(4)
            .ok_or_else(|| Error::OutOfMemory("Arena f32 overflow".into()))?;
        let slice = self.alloc_bytes(bytes, MINIAI_ALIGNMENT)?;
        let ptr = slice.as_mut_ptr().cast::<f32>();
        // SAFETY: 64-byte aligned, zero-initialized or overwritten by caller, length = len.
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
    }
}
