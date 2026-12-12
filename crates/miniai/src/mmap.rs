use crate::error::{Error, Result};
use std::fs::File;
use std::path::Path;

#[derive(Debug)]
pub enum Backing {
    #[cfg(unix)]
    Mmap {
        ptr: *mut u8,
        len: usize,
    },
    Owned(Vec<u8>),
}

// SAFETY: Backing is read-only after creation and only exposes `&[u8]`.
unsafe impl Send for Backing {}
// SAFETY: Backing is read-only after creation and only exposes `&[u8]`.
unsafe impl Sync for Backing {}

impl Backing {
    pub fn from_file(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let len = usize::try_from(file.metadata()?.len())
            .map_err(|_| Error::Format("File too large for address space".into()))?;
        if len == 0 {
            return Err(Error::Format("Empty file".into()));
        }

        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            const PROT_READ: i32 = 1;
            const MAP_SHARED: i32 = 1;
            const MAP_FAILED: *mut std::ffi::c_void = !0usize as *mut std::ffi::c_void;

            unsafe extern "C" {
                fn mmap(
                    addr: *mut std::ffi::c_void,
                    len: usize,
                    prot: i32,
                    flags: i32,
                    fd: i32,
                    offset: i64,
                ) -> *mut std::ffi::c_void;
            }

            // SAFETY: Valid open fd, non-zero len, read-only shared mapping.
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == MAP_FAILED {
                return Err(Error::Io(std::io::Error::last_os_error()));
            }
            Ok(Backing::Mmap {
                ptr: ptr.cast::<u8>(),
                len,
            })
        }

        #[cfg(not(unix))]
        {
            use std::io::Read;
            let mut file = file;
            let mut buf = Vec::with_capacity(len);
            file.read_to_end(&mut buf)?;
            Ok(Backing::Owned(buf))
        }
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Backing::Owned(bytes)
    }

    pub fn as_slice(&self) -> &[u8] {
        match self {
            #[cfg(unix)]
            Backing::Mmap { ptr, len } => {
                // SAFETY: `ptr` is valid for `len` bytes until Drop.
                unsafe { std::slice::from_raw_parts(*ptr, *len) }
            }
            Backing::Owned(v) => v.as_slice(),
        }
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Backing::Mmap { ptr, len } = self {
            unsafe extern "C" {
                fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
            }
            // SAFETY: `ptr` and `len` came from a successful `mmap` call.
            unsafe {
                munmap((*ptr).cast::<std::ffi::c_void>(), *len);
            }
        }
    }
}
