//! Zstandard frames of the compressed ELF sections.
//!
//! The toolchain uses the system's libzstd. A WebAssembly build has none to link, so it uses the Rust implementation in
//! [`portable`]. Both read each other's frames. The frames they write differ, which `assembly.md` allows: a file's bytes are fixed
//! per compressor, its identity is that of the decoded sections.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use native::{compress, decompress};
#[cfg(target_arch = "wasm32")]
pub(crate) use portable::{compress, decompress};

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::ffi::{c_int, c_uint, c_void};

    #[link(name = "zstd")]
    unsafe extern "C" {
        fn ZSTD_compressBound(size: usize) -> usize;
        fn ZSTD_compress(dst: *mut c_void, cap: usize, src: *const c_void, size: usize, level: c_int) -> usize;
        fn ZSTD_decompress(dst: *mut c_void, cap: usize, src: *const c_void, size: usize) -> usize;
        fn ZSTD_findFrameCompressedSize(src: *const c_void, size: usize) -> usize;
        fn ZSTD_isError(code: usize) -> c_uint;
    }

    /// `raw` as one frame.
    pub(crate) fn compress(raw: &[u8]) -> Vec<u8> {
        // libzstd receives exactly the source and allocated destination ranges.
        let bound = unsafe { ZSTD_compressBound(raw.len()) };
        let mut out = vec![0; bound];
        let written = unsafe { ZSTD_compress(out.as_mut_ptr().cast(), bound, raw.as_ptr().cast(), raw.len(), 3) };
        assert_eq!(unsafe { ZSTD_isError(written) }, 0, "encoding an in-memory Zstandard section");
        out.truncate(written);
        out
    }

    /// The content of `frame`, which must be one complete frame of `size` bytes.
    pub(crate) fn decompress(frame: &[u8], size: usize) -> Result<Vec<u8>, &'static str> {
        // libzstd receives exactly the source and allocated destination ranges.
        if unsafe { ZSTD_findFrameCompressedSize(frame.as_ptr().cast(), frame.len()) } != frame.len() {
            return Err("expected one complete ELF Zstandard frame");
        }
        let mut bytes = vec![0; size];
        let n = unsafe { ZSTD_decompress(bytes.as_mut_ptr().cast(), size, frame.as_ptr().cast(), frame.len()) };
        if n != size {
            return Err("ELF decompressed section length differs");
        }
        Ok(bytes)
    }
}

#[cfg(any(target_arch = "wasm32", test))]
mod portable {
    use ruzstd::decoding::{BlockDecodingStrategy, FrameDecoder};
    use ruzstd::encoding::{compress_to_vec, CompressionLevel};
    use std::io::Read;

    /// `raw` as one frame.
    pub(crate) fn compress(raw: &[u8]) -> Vec<u8> {
        compress_to_vec(raw, CompressionLevel::Fastest)
    }

    /// The content of `frame`, which must be one complete frame of `size` bytes.
    pub(crate) fn decompress(frame: &[u8], size: usize) -> Result<Vec<u8>, &'static str> {
        const FRAME: &str = "expected one complete ELF Zstandard frame";
        const LENGTH: &str = "ELF decompressed section length differs";
        let mut rest = frame;
        let mut decoder = FrameDecoder::new();
        decoder.init(&mut rest).map_err(|_| FRAME)?;
        let mut bytes = Vec::new();
        while !decoder.is_finished() {
            decoder.decode_blocks(&mut rest, BlockDecodingStrategy::UptoBytes(1 << 20)).map_err(|_| FRAME)?;
            // one byte more than fits shows a frame that is too long
            let room = (size + 1 - bytes.len()) as u64;
            (&mut decoder).take(room).read_to_end(&mut bytes).map_err(|_| FRAME)?;
            if bytes.len() > size {
                return Err(LENGTH);
            }
        }
        // the decoder reads the frame's checksum and leaves the comparison to its caller
        let sum = decoder.get_checksum_from_data();
        if !rest.is_empty() || sum.is_some_and(|s| Some(s) != decoder.get_calculated_checksum()) {
            return Err(FRAME);
        }
        if bytes.len() != size {
            return Err(LENGTH);
        }
        Ok(bytes)
    }
}

#[cfg(test)]
#[path = "../tests/private/zstd.rs"]
mod tests;
