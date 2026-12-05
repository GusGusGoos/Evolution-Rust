//! Little-endian binary reading/writing matching .NET's BinaryReader/BinaryWriter
//! for the layouts used by Evolution's save formats.

#[derive(Debug)]
pub struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Truncated;

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    pub fn seek(&mut self, pos: usize) {
        self.pos = pos.min(self.data.len());
    }

    pub fn skip(&mut self, count: usize) {
        self.pos = self.pos.saturating_add(count).min(self.data.len());
    }

    pub fn bytes(&mut self, count: usize) -> Result<&'a [u8], Truncated> {
        if self.pos + count > self.data.len() {
            self.pos = self.data.len();
            return Err(Truncated);
        }
        let s = &self.data[self.pos..self.pos + count];
        self.pos += count;
        Ok(s)
    }

    pub fn u8(&mut self) -> Result<u8, Truncated> {
        Ok(self.bytes(1)?[0])
    }

    pub fn i8(&mut self) -> Result<i8, Truncated> {
        Ok(self.u8()? as i8)
    }

    pub fn bool(&mut self) -> Result<bool, Truncated> {
        Ok(self.u8()? != 0)
    }

    pub fn u16(&mut self) -> Result<u16, Truncated> {
        let b = self.bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    pub fn i16(&mut self) -> Result<i16, Truncated> {
        Ok(self.u16()? as i16)
    }

    pub fn u32(&mut self) -> Result<u32, Truncated> {
        let b = self.bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn i32(&mut self) -> Result<i32, Truncated> {
        Ok(self.u32()? as i32)
    }

    pub fn f32(&mut self) -> Result<f32, Truncated> {
        Ok(f32::from_bits(self.u32()?))
    }

    /// Reads a .NET BinaryWriter UTF-8 string: 32-bit byte length followed by bytes.
    pub fn string(&mut self) -> Result<String, Truncated> {
        let n = self.u32()? as usize;
        let b = self.bytes(n)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }

    /// Reads a block length and returns the absolute end position of the block.
    pub fn block_end(&mut self) -> Result<usize, Truncated> {
        let n = self.u32()? as usize;
        Ok(self.pos + n)
    }

    /// Reads a 16-bit entry length and returns the absolute end position.
    pub fn entry_end(&mut self) -> Result<usize, Truncated> {
        let n = self.u16()? as usize;
        Ok(self.pos + n)
    }
}

#[derive(Debug, Default, Clone)]
pub struct Writer {
    data: Vec<u8>,
}

impl Writer {
    pub fn new() -> Self {
        Self { data: Vec::new() }
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.data
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn raw(&mut self, bytes: &[u8]) {
        self.data.extend_from_slice(bytes);
    }

    pub fn u8(&mut self, v: u8) {
        self.data.push(v);
    }

    pub fn i8(&mut self, v: i8) {
        self.data.push(v as u8);
    }

    pub fn bool(&mut self, v: bool) {
        self.data.push(v as u8);
    }

    pub fn u16(&mut self, v: u16) {
        self.data.extend_from_slice(&v.to_le_bytes());
    }

    pub fn i16(&mut self, v: i16) {
        self.data.extend_from_slice(&v.to_le_bytes());
    }

    pub fn u32(&mut self, v: u32) {
        self.data.extend_from_slice(&v.to_le_bytes());
    }

    pub fn i32(&mut self, v: i32) {
        self.data.extend_from_slice(&v.to_le_bytes());
    }

    pub fn f32(&mut self, v: f32) {
        self.data.extend_from_slice(&v.to_le_bytes());
    }

    pub fn string(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.raw(s.as_bytes());
    }

    /// Writes a placeholder block length and returns its offset for `end_block`.
    pub fn begin_block(&mut self) -> usize {
        let offset = self.data.len();
        self.u32(0);
        offset
    }

    /// Patches a block length written by `begin_block`.
    pub fn end_block(&mut self, offset: usize) {
        let payload = self.data.len() - (offset + 4);
        self.data[offset..offset + 4].copy_from_slice(&(payload as u32).to_le_bytes());
    }

    /// Patches a 16-bit value at an absolute offset (used for entry lengths).
    pub fn patch_u16(&mut self, offset: usize, value: u16) {
        self.data[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_primitives() {
        let mut w = Writer::new();
        w.u16(0x1234);
        w.i32(-7);
        w.f32(1.5);
        w.string("hello");
        let b = w.into_bytes();
        let mut r = Reader::new(&b);
        assert_eq!(r.u16().unwrap(), 0x1234);
        assert_eq!(r.i32().unwrap(), -7);
        assert_eq!(r.f32().unwrap(), 1.5);
        assert_eq!(r.string().unwrap(), "hello");
        assert_eq!(r.remaining(), 0);
    }
}
