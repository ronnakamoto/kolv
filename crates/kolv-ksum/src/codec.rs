//! Canonical binary serialization and malformed-header rejection (`E0801`) for `.ksum` files.

use kolv_diag::{Diagnostic, codes};

use crate::summary::{KSUM_ABI_VERSION, KSUM_FORMAT_VERSION, KSUM_MAGIC, KsumFile, KsumHeader};

const HEADER_BYTES_LEN: usize = 56;

/// Serializes `ksum` into its versioned little-endian binary wire representation.
pub fn encode_ksum(ksum: &KsumFile) -> Result<Vec<u8>, Box<Diagnostic>> {
    let payload = bincode::serialize(ksum).map_err(|err| {
        Box::new(Diagnostic::error(
            codes::E0801_CORRUPT_KSUM,
            format!("failed to encode `.ksum` summary: {err}"),
        ))
    })?;

    let mut out = Vec::with_capacity(HEADER_BYTES_LEN + payload.len());
    out.extend_from_slice(&ksum.header.magic);
    out.extend_from_slice(&ksum.header.format_version.to_le_bytes());
    out.extend_from_slice(&ksum.header.abi_version.to_le_bytes());
    out.extend_from_slice(&ksum.header.source_digest);
    out.extend_from_slice(&ksum.header.interface_hash.to_le_bytes());
    out.extend_from_slice(&ksum.header.summary_hash.to_le_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Validates wire magic/version headers and decodes a `.ksum` summary buffer without panicking.
pub fn decode_ksum(bytes: &[u8]) -> Result<KsumFile, Box<Diagnostic>> {
    let header = decode_header(bytes)?;
    let decoded: KsumFile = bincode::deserialize(&bytes[HEADER_BYTES_LEN..]).map_err(|err| {
        Box::new(Diagnostic::error(
            codes::E0801_CORRUPT_KSUM,
            format!("corrupt `.ksum` payload: {err}"),
        ))
    })?;

    if decoded.header != header {
        return Err(Box::new(Diagnostic::error(
            codes::E0801_CORRUPT_KSUM,
            "`.ksum` header mismatch between envelope and payload",
        )));
    }
    Ok(decoded)
}

fn decode_header(bytes: &[u8]) -> Result<KsumHeader, Box<Diagnostic>> {
    if bytes.len() < HEADER_BYTES_LEN {
        return Err(Box::new(Diagnostic::error(
            codes::E0801_CORRUPT_KSUM,
            format!(
                "truncated `.ksum` file ({} bytes < {HEADER_BYTES_LEN} byte header)",
                bytes.len()
            ),
        )));
    }

    let magic: [u8; 4] = bytes[0..4].try_into().map_err(|_| {
        Box::new(Diagnostic::error(
            codes::E0801_CORRUPT_KSUM,
            "invalid `.ksum` magic header",
        ))
    })?;
    if magic != KSUM_MAGIC {
        return Err(Box::new(Diagnostic::error(
            codes::E0801_CORRUPT_KSUM,
            format!("invalid `.ksum` magic header: expected `KSUM`, found {magic:?}"),
        )));
    }

    let format_version = u16::from_le_bytes([bytes[4], bytes[5]]);
    let abi_version = u16::from_le_bytes([bytes[6], bytes[7]]);
    if format_version != KSUM_FORMAT_VERSION || abi_version != KSUM_ABI_VERSION {
        return Err(Box::new(Diagnostic::error(
            codes::E0801_CORRUPT_KSUM,
            format!(
                "incompatible `.ksum` version format={format_version} abi={abi_version} (expected {KSUM_FORMAT_VERSION}/{KSUM_ABI_VERSION})"
            ),
        )));
    }

    let mut source_digest = [0u8; 32];
    source_digest.copy_from_slice(&bytes[8..40]);
    let mut ih = [0u8; 8];
    ih.copy_from_slice(&bytes[40..48]);
    let mut sh = [0u8; 8];
    sh.copy_from_slice(&bytes[48..56]);

    Ok(KsumHeader {
        magic,
        format_version,
        abi_version,
        source_digest,
        interface_hash: u64::from_le_bytes(ih),
        summary_hash: u64::from_le_bytes(sh),
    })
}
