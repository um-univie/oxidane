//! A reader for the safetensors files the AIMNet2 weights come in.
//!
//! The format (<https://github.com/huggingface/safetensors>) is an eight-byte
//! little-endian header length, a JSON header mapping each tensor name to
//! its dtype, shape and byte range, then the raw little-endian data. Only
//! the subset the export script writes is read: `F32` and `F64` tensors,
//! with an optional `__metadata__` entry of strings, which is skipped.

use super::Aimnet2Error;
use std::collections::HashMap;
use std::path::Path;

/// One tensor, widened to double precision.
#[derive(Clone, Debug)]
pub(super) struct TensorData {
    pub(super) shape: Vec<usize>,
    pub(super) data: Vec<f64>,
}

/// The largest header the reader accepts. The format itself caps it at
/// 100 MB; the AIMNet2 headers are a few kilobytes.
const MAX_HEADER_BYTES: u64 = 100_000_000;

/// Reads every tensor of a safetensors file.
pub(super) fn read(path: &Path) -> Result<HashMap<String, TensorData>, Aimnet2Error> {
    let bytes = std::fs::read(path).map_err(|source| Aimnet2Error::Io {
        path: path.to_path_buf(),
        source,
    })?;
    parse(&bytes).map_err(|message| Aimnet2Error::Format(format!("{}: {message}", path.display())))
}

/// Parses the bytes of a safetensors file.
pub(super) fn parse(bytes: &[u8]) -> Result<HashMap<String, TensorData>, String> {
    let length_bytes: [u8; 8] = bytes
        .get(..8)
        .ok_or("shorter than the eight-byte header length")?
        .try_into()
        .expect("eight bytes");
    let header_length = u64::from_le_bytes(length_bytes);
    if header_length > MAX_HEADER_BYTES || header_length > (bytes.len() - 8) as u64 {
        return Err(format!("header length {header_length} exceeds the file"));
    }
    let header_end = 8 + header_length as usize;
    let header = std::str::from_utf8(&bytes[8..header_end]).map_err(|_| "header is not UTF-8")?;
    let data = &bytes[header_end..];

    let mut parser = Parser {
        text: header.as_bytes(),
        at: 0,
    };
    let Json::Object(entries) = parser.value()? else {
        return Err("header is not a JSON object".into());
    };
    parser.skip_whitespace();
    if parser.at != parser.text.len() {
        return Err("trailing characters after the header".into());
    }

    let mut tensors = HashMap::with_capacity(entries.len());
    for (name, entry) in entries {
        if name == "__metadata__" {
            continue;
        }
        let tensor =
            tensor(&entry, data).map_err(|message| format!("tensor {name:?}: {message}"))?;
        tensors.insert(name, tensor);
    }
    Ok(tensors)
}

fn tensor(entry: &Json, data: &[u8]) -> Result<TensorData, String> {
    let Json::Object(fields) = entry else {
        return Err("entry is not an object".into());
    };
    let field = |key: &str| {
        fields
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
            .ok_or(format!("no {key:?}"))
    };
    let Json::String(dtype) = field("dtype")? else {
        return Err("dtype is not a string".into());
    };
    let shape = integers(field("shape")?)?;
    let offsets = integers(field("data_offsets")?)?;
    let [start, end] = offsets[..] else {
        return Err("data_offsets is not a pair".into());
    };
    if start > end || end > data.len() {
        return Err(format!(
            "byte range {start}..{end} outside the {} data bytes",
            data.len()
        ));
    }
    let count = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or("shape overflows")?;
    let raw = &data[start..end];
    let values: Vec<f64> = match dtype.as_str() {
        "F32" => {
            if raw.len() != count * 4 {
                return Err(format!("{} bytes for {count} F32 values", raw.len()));
            }
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c) as f64)
                .collect()
        }
        "F64" => {
            if raw.len() != count * 8 {
                return Err(format!("{} bytes for {count} F64 values", raw.len()));
            }
            raw.as_chunks::<8>()
                .0
                .iter()
                .map(|&c| f64::from_le_bytes(c))
                .collect()
        }
        other => {
            return Err(format!(
                "dtype {other} is not supported; the export writes F32"
            ));
        }
    };
    Ok(TensorData {
        shape,
        data: values,
    })
}

fn integers(value: &Json) -> Result<Vec<usize>, String> {
    let Json::Array(items) = value else {
        return Err("expected an array of integers".into());
    };
    items
        .iter()
        .map(|item| match item {
            Json::Number(v) if *v >= 0.0 && v.fract() == 0.0 && *v <= usize::MAX as f64 => {
                Ok(*v as usize)
            }
            _ => Err("expected a non-negative integer".to_string()),
        })
        .collect()
}

/// The JSON values a header holds. Objects keep their order.
#[derive(Debug, PartialEq)]
enum Json {
    Object(Vec<(String, Json)>),
    Array(Vec<Json>),
    String(String),
    Number(f64),
    Literal,
}

/// How deep the header may nest. A safetensors header is two levels deep.
const MAX_DEPTH: usize = 16;

/// A recursive-descent JSON parser (RFC 8259) over the header text.
struct Parser<'a> {
    text: &'a [u8],
    at: usize,
}

impl Parser<'_> {
    fn skip_whitespace(&mut self) {
        while matches!(self.text.get(self.at), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn expect(&mut self, byte: u8) -> Result<(), String> {
        self.skip_whitespace();
        if self.text.get(self.at) == Some(&byte) {
            self.at += 1;
            Ok(())
        } else {
            Err(format!("expected {:?} at byte {}", byte as char, self.at))
        }
    }

    fn value(&mut self) -> Result<Json, String> {
        self.value_at(0)
    }

    fn value_at(&mut self, depth: usize) -> Result<Json, String> {
        if depth > MAX_DEPTH {
            return Err("header nests too deeply".into());
        }
        self.skip_whitespace();
        match self.text.get(self.at) {
            Some(b'{') => {
                self.at += 1;
                let mut entries = Vec::new();
                self.skip_whitespace();
                if self.text.get(self.at) == Some(&b'}') {
                    self.at += 1;
                    return Ok(Json::Object(entries));
                }
                loop {
                    self.skip_whitespace();
                    let key = self.string()?;
                    self.expect(b':')?;
                    entries.push((key, self.value_at(depth + 1)?));
                    self.skip_whitespace();
                    match self.text.get(self.at) {
                        Some(b',') => self.at += 1,
                        Some(b'}') => {
                            self.at += 1;
                            return Ok(Json::Object(entries));
                        }
                        _ => return Err(format!("expected ',' or '}}' at byte {}", self.at)),
                    }
                }
            }
            Some(b'[') => {
                self.at += 1;
                let mut items = Vec::new();
                self.skip_whitespace();
                if self.text.get(self.at) == Some(&b']') {
                    self.at += 1;
                    return Ok(Json::Array(items));
                }
                loop {
                    items.push(self.value_at(depth + 1)?);
                    self.skip_whitespace();
                    match self.text.get(self.at) {
                        Some(b',') => self.at += 1,
                        Some(b']') => {
                            self.at += 1;
                            return Ok(Json::Array(items));
                        }
                        _ => return Err(format!("expected ',' or ']' at byte {}", self.at)),
                    }
                }
            }
            Some(b'"') => Ok(Json::String(self.string()?)),
            Some(b't') => self.literal("true"),
            Some(b'f') => self.literal("false"),
            Some(b'n') => self.literal("null"),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => Err(format!("unexpected character at byte {}", self.at)),
        }
    }

    fn literal(&mut self, word: &str) -> Result<Json, String> {
        if self.text[self.at..].starts_with(word.as_bytes()) {
            self.at += word.len();
            Ok(Json::Literal)
        } else {
            Err(format!("unexpected word at byte {}", self.at))
        }
    }

    fn number(&mut self) -> Result<Json, String> {
        let start = self.at;
        while matches!(
            self.text.get(self.at),
            Some(b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
        ) {
            self.at += 1;
        }
        let text = std::str::from_utf8(&self.text[start..self.at]).expect("ASCII digits");
        text.parse::<f64>()
            .map(Json::Number)
            .map_err(|_| format!("bad number {text:?} at byte {start}"))
    }

    fn string(&mut self) -> Result<String, String> {
        if self.text.get(self.at) != Some(&b'"') {
            return Err(format!("expected a string at byte {}", self.at));
        }
        self.at += 1;
        let mut out = Vec::new();
        loop {
            match self.text.get(self.at) {
                None => return Err("unterminated string".into()),
                Some(b'"') => {
                    self.at += 1;
                    return String::from_utf8(out).map_err(|_| "string is not UTF-8".into());
                }
                Some(b'\\') => {
                    let escape = self.text.get(self.at + 1).ok_or("unterminated escape")?;
                    self.at += 2;
                    match escape {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0c),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let code = self.hex4()?;
                            let code = if (0xD800..0xDC00).contains(&code) {
                                if self.text.get(self.at..self.at + 2) != Some(b"\\u") {
                                    return Err("lone high surrogate".into());
                                }
                                self.at += 2;
                                let low = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&low) {
                                    return Err("bad low surrogate".into());
                                }
                                0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                            } else {
                                code
                            };
                            let c = char::from_u32(code).ok_or("bad \\u escape")?;
                            let mut buffer = [0; 4];
                            out.extend_from_slice(c.encode_utf8(&mut buffer).as_bytes());
                        }
                        _ => return Err(format!("bad escape at byte {}", self.at - 1)),
                    }
                }
                Some(&b) => {
                    out.push(b);
                    self.at += 1;
                }
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let digits = self
            .text
            .get(self.at..self.at + 4)
            .ok_or("short \\u escape")?;
        let text = std::str::from_utf8(digits).map_err(|_| "bad \\u escape")?;
        self.at += 4;
        u32::from_str_radix(text, 16).map_err(|_| "bad \\u escape".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(header: &str, data: &[u8]) -> Vec<u8> {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(data);
        bytes
    }

    #[test]
    fn reads_f32_and_f64_tensors_and_skips_metadata() {
        let mut data = Vec::new();
        for v in [1.5f32, -2.0, 0.25] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        data.extend_from_slice(&std::f64::consts::PI.to_le_bytes());
        let header = r#"{"__metadata__": {"format": "pt"}, "w": {"dtype": "F32", "shape": [3], "data_offsets": [0, 12]},
            "s": {"dtype":"F64","shape":[],"data_offsets":[12,20]}}"#;
        let tensors = parse(&file(header, &data)).unwrap();
        assert_eq!(tensors.len(), 2);
        assert_eq!(tensors["w"].shape, vec![3]);
        assert_eq!(tensors["w"].data, vec![1.5, -2.0, 0.25]);
        assert!(tensors["s"].shape.is_empty());
        assert_eq!(tensors["s"].data, vec![std::f64::consts::PI]);
    }

    #[test]
    fn refuses_malformed_files() {
        let data = [0u8; 8];
        for header in [
            r#"{"w": {"dtype": "F32", "shape": [3], "data_offsets": [0, 12]}}"#,
            r#"{"w": {"dtype": "F32", "shape": [2], "data_offsets": [4, 0]}}"#,
            r#"{"w": {"dtype": "I8", "shape": [8], "data_offsets": [0, 8]}}"#,
            r#"{"w": {"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}}"#,
            r#"{"w": {"dtype": "F32", "shape": [-2], "data_offsets": [0, 8]}}"#,
            r#"{"w": {"dtype": "F32", "shape": [2]}}"#,
            r#"{"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}"#,
            r#"["w"]"#,
            r#"{"w": 1} x"#,
        ] {
            assert!(parse(&file(header, &data)).is_err(), "{header}");
        }
        assert!(parse(&[1, 2, 3]).is_err());
        assert!(parse(&u64::MAX.to_le_bytes()).is_err());
    }

    #[test]
    fn decodes_string_escapes() {
        let mut parser = Parser {
            text: br#""a\"b\\c\u00e9\ud83d\ude00""#,
            at: 0,
        };
        assert_eq!(
            parser.value().unwrap(),
            Json::String("a\"b\\c\u{e9}\u{1F600}".into())
        );
    }

    #[test]
    fn refuses_deep_nesting() {
        let text = "[".repeat(100) + &"]".repeat(100);
        let mut parser = Parser {
            text: text.as_bytes(),
            at: 0,
        };
        assert!(parser.value().is_err());
    }
}
