use crate::error::{Error, Result};
use crate::format::{DType, MINIAI_BLOCK_SIZE};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ8_0 {
    pub d: f32,
    pub qs: [i8; MINIAI_BLOCK_SIZE],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BlockQ4_0 {
    pub d: f32,
    pub qs: [u8; MINIAI_BLOCK_SIZE / 2],
}

const _: () = assert!(std::mem::size_of::<BlockQ8_0>() == 36);
const _: () = assert!(std::mem::size_of::<BlockQ4_0>() == 20);

#[derive(Clone, Copy, Debug)]
pub struct Weight<'a> {
    pub dtype: DType,
    pub ndim: usize,
    pub shape: [i64; 4],
    pub data: &'a [u8],
}

impl<'a> Weight<'a> {
    pub fn numel(&self) -> usize {
        if self.ndim == 0 {
            return 0;
        }
        let mut n = 1usize;
        for d in 0..self.ndim {
            n = n.saturating_mul(self.shape[d].max(0) as usize);
        }
        n
    }

    pub fn as_f32(&self) -> Result<&'a [f32]> {
        if self.dtype != DType::F32 {
            return Err(Error::Format(format!(
                "Expected F32 weight, got {:?}",
                self.dtype
            )));
        }
        let count = self.numel();
        let bytes_needed = count * 4;
        if self.data.len() < bytes_needed {
            return Err(Error::Format("Truncated F32 weight".into()));
        }
        let ptr = self.data.as_ptr();
        if !ptr.cast::<f32>().is_aligned() {
            return Err(Error::Format("Unaligned F32 weight".into()));
        }
        // SAFETY: Alignment and length checked above; F32 bit patterns are valid f32.
        Ok(unsafe { std::slice::from_raw_parts(ptr.cast::<f32>(), count) })
    }

    pub fn as_q8_0(&self) -> Result<&'a [BlockQ8_0]> {
        if self.dtype != DType::Q8_0 {
            return Err(Error::Format(format!(
                "Expected Q8_0 weight, got {:?}",
                self.dtype
            )));
        }
        let blocks = self.numel().div_ceil(MINIAI_BLOCK_SIZE);
        let bytes_needed = blocks * std::mem::size_of::<BlockQ8_0>();
        if self.data.len() < bytes_needed {
            return Err(Error::Format("Truncated Q8_0 weight".into()));
        }
        let ptr = self.data.as_ptr();
        if !ptr.cast::<BlockQ8_0>().is_aligned() {
            return Err(Error::Format("Unaligned Q8_0 weight".into()));
        }
        // SAFETY: Alignment and length checked above.
        Ok(unsafe { std::slice::from_raw_parts(ptr.cast::<BlockQ8_0>(), blocks) })
    }

    pub fn as_q4_0(&self) -> Result<&'a [BlockQ4_0]> {
        if self.dtype != DType::Q4_0 {
            return Err(Error::Format(format!(
                "Expected Q4_0 weight, got {:?}",
                self.dtype
            )));
        }
        let blocks = self.numel().div_ceil(MINIAI_BLOCK_SIZE);
        let bytes_needed = blocks * std::mem::size_of::<BlockQ4_0>();
        if self.data.len() < bytes_needed {
            return Err(Error::Format("Truncated Q4_0 weight".into()));
        }
        let ptr = self.data.as_ptr();
        if !ptr.cast::<BlockQ4_0>().is_aligned() {
            return Err(Error::Format("Unaligned Q4_0 weight".into()));
        }
        // SAFETY: Alignment and length checked above.
        Ok(unsafe { std::slice::from_raw_parts(ptr.cast::<BlockQ4_0>(), blocks) })
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.data.as_ptr()
    }
}
