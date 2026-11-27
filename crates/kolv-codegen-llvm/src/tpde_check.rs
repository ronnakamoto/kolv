//! TPDE-LLVM legal IR subset verifier rejecting non-native vectors, exotic integers, and banned ops.

use std::fmt;

/// Single TPDE-LLVM legal subset violation found during pre-lowering verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TpdeViolation {
    pub line: usize,
    pub rule: &'static str,
    pub detail: String,
}

impl fmt::Display for TpdeViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {} [{}]: {}", self.line, self.rule, self.detail)
    }
}

/// Checks that every line in `llvm_ir` conforms to Kolv's TPDE-LLVM legal subset.
///
/// Enforced rules:
/// 1. Only fixed-width vectors up to 256 bits (`<= 256` total bits, power-of-two lanes); zero `vscale`.
/// 2. Only standard machine integer widths (`i1`, `i8`, `i16`, `i32`, `i64`, `i128`).
/// 3. Opaque pointers (`ptr`) only — no legacy typed pointer syntax (`i64*`, `double*`, `ptr*`).
/// 4. No banned IR constructs (`llvm.coro.*`, `llvm.experimental.gc*`, `indirectbr`, `landingpad`, `resume`, `unordered`).
pub fn tpde_subset_check(llvm_ir: &str) -> Result<(), Vec<TpdeViolation>> {
    let mut violations = Vec::new();
    for (idx, raw_line) in llvm_ir.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.split(';').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        check_banned_constructs(line_no, line, &mut violations);
        check_vector_types(line_no, line, &mut violations);
        check_integer_widths(line_no, line, &mut violations);
        check_legacy_typed_pointers(line_no, line, &mut violations);
    }

    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}

fn check_banned_constructs(line_no: usize, line: &str, out: &mut Vec<TpdeViolation>) {
    const BANNED: &[(&str, &str)] = &[
        ("vscale", "scalable vectors are unsupported in TPDE"),
        (
            "@llvm.coro.",
            "coroutine intrinsics are disallowed in TPDE IR",
        ),
        (
            "@llvm.experimental.gc",
            "GC statepoint intrinsics are disallowed",
        ),
        ("indirectbr ", "indirectbr is unsupported in TPDE"),
        (
            "landingpad ",
            "landingpad EH is disallowed; Kolv uses Result/?",
        ),
        ("resume ", "resume EH instruction is disallowed"),
        (" unordered", "unordered atomic ordering is unsupported"),
    ];
    for &(pat, msg) in BANNED {
        if line.contains(pat) {
            out.push(TpdeViolation {
                line: line_no,
                rule: "banned_construct",
                detail: msg.to_owned(),
            });
        }
    }
}

fn check_vector_types(line_no: usize, line: &str, out: &mut Vec<TpdeViolation>) {
    let mut rest = line;
    while let Some(start) = rest.find('<') {
        let after = &rest[start + 1..];
        let Some(end) = after.find('>') else {
            break;
        };
        let inner = after[..end].trim();
        if let Some((lanes_str, elem_str)) = inner.split_once(" x ") {
            validate_vector_shape(line_no, lanes_str.trim(), elem_str.trim(), out);
        }
        rest = &after[end + 1..];
    }
}

fn validate_vector_shape(
    line_no: usize,
    lanes_str: &str,
    elem_str: &str,
    out: &mut Vec<TpdeViolation>,
) {
    let Ok(lanes) = lanes_str.parse::<u32>() else {
        out.push(TpdeViolation {
            line: line_no,
            rule: "illegal_vector_lanes",
            detail: format!("non-constant vector lanes `<{lanes_str} x {elem_str}>`"),
        });
        return;
    };
    let elem_bits = scalar_bit_width(elem_str).unwrap_or(64);
    let total_bits = lanes.saturating_mul(elem_bits);
    if !lanes.is_power_of_two() || total_bits > 256 || total_bits == 0 {
        out.push(TpdeViolation {
            line: line_no,
            rule: "non_native_vector_width",
            detail: format!(
                "vector `<{lanes} x {elem_str}>` ({total_bits} bits) exceeds native TPDE 256-bit power-of-two limit"
            ),
        });
    }
}

fn scalar_bit_width(tok: &str) -> Option<u32> {
    match tok {
        "half" | "bfloat" => Some(16),
        "float" => Some(32),
        "double" | "ptr" => Some(64),
        _ => tok.strip_prefix('i').and_then(|s| s.parse::<u32>().ok()),
    }
}

fn check_integer_widths(line_no: usize, line: &str, out: &mut Vec<TpdeViolation>) {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'i' && (i == 0 || !is_ident_char(bytes[i - 1])) {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1 && (j == bytes.len() || !is_ident_char(bytes[j])) {
                let width_str = &line[i + 1..j];
                if let Ok(bits) = width_str.parse::<u32>()
                    && !matches!(bits, 1 | 8 | 16 | 32 | 64 | 128)
                {
                    out.push(TpdeViolation {
                        line: line_no,
                        rule: "illegal_integer_width",
                        detail: format!("non-standard integer type `i{bits}`"),
                    });
                }
            }
            i = j;
        } else {
            i += 1;
        }
    }
}

fn check_legacy_typed_pointers(line_no: usize, line: &str, out: &mut Vec<TpdeViolation>) {
    for tok in line.split(|c: char| c.is_whitespace() || matches!(c, ',' | '(' | ')' | '[' | ']')) {
        if let Some(stem) = tok.strip_suffix('*')
            && (matches!(stem, "ptr" | "double" | "float" | "half" | "void")
                || stem
                    .strip_prefix('i')
                    .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit())))
        {
            out.push(TpdeViolation {
                line: line_no,
                rule: "legacy_typed_pointer",
                detail: format!("legacy typed pointer `{tok}` disallowed; use opaque `ptr`"),
            });
        }
    }
}

const fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'.'
}
