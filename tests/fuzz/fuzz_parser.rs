//! Deterministic mutation fuzzer for `kolv-syntax`, `kolv-fmt`, and `kolv-ksum`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use kolv_fmt::format_source;
use kolv_ksum::{decode_ksum, encode_ksum};
use kolv_span::FileId;
use kolv_syntax::parse;

const GOLDEN_KSUM_BYTES: &[u8] = include_bytes!("../abi_compat/golden.ksum");

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        usize::try_from(self.next_u64() % (bound as u64)).unwrap_or(0)
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn collect_seeds(root: &Path) -> Vec<String> {
    let mut seeds = vec![
        String::new(),
        "   \n\t\n".to_owned(),
        "# comment only\n".to_owned(),
        "fn main() -> Int:\n    return 0\n".to_owned(),
        "fn bad(: ;;; ) -> ???:\n    let x = \"unterminated\n".to_owned(),
        "struct S:\n    a: Int\nenum E:\n    A(Int)\n    B\n".to_owned(),
        "bundle Vec[T].at(i: Int):\n    in -> in T\n    inout -> inout T\n    take -> T\n"
            .to_owned(),
        "fn deep() -> Int:\n    if true:\n        if false:\n            return (((((((1 + 2)))))))\n    return 0\n"
            .to_owned(),
    ];
    for rel in ["stdlib", "tests/ui", "examples", "benchmarks/shootout"] {
        let mut stack = vec![root.join(rel)];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().and_then(|s| s.to_str()) == Some("kolv")
                    && let Ok(text) = fs::read_to_string(&p)
                {
                    seeds.push(text);
                }
            }
        }
    }
    seeds
}

fn fuzz_tokens() -> &'static [&'static str] {
    &[
        "fn ",
        "struct ",
        "enum ",
        "trait ",
        "impl ",
        "bundle ",
        "match ",
        "if ",
        "elif ",
        "else:",
        "while ",
        "for ",
        "in ",
        "inout ",
        "take ",
        "with ",
        "defer ",
        "return ",
        "let ",
        "var ",
        "esc ",
        "@fip ",
        "@test ",
        "=> ",
        "-> ",
        ": ",
        "(",
        ")",
        "[",
        "]",
        "|",
        ",",
        "\n",
        "    ",
        "\t",
        "0 ",
        "-1 ",
        "999999999999999 ",
        "\"abc\"",
        "\"\\n\\t\"",
        "true ",
        "false ",
        "# c\n",
    ]
}

fn floor_char_boundary_compat(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn mutate_text(rng: &mut SplitMix64, seeds: &[String], iter: usize) -> String {
    let base = &seeds[rng.gen_range(seeds.len())];
    let mode = iter % 6;
    match mode {
        0 => {
            let toks = fuzz_tokens();
            let count = 4 + rng.gen_range(28);
            let mut out = String::new();
            for _ in 0..count {
                out.push_str(toks[rng.gen_range(toks.len())]);
            }
            out
        }
        1 => {
            let mut bytes = base.as_bytes().to_vec();
            let flips = 1 + rng.gen_range(8);
            for _ in 0..flips {
                if bytes.is_empty() {
                    bytes.push(b'x');
                } else {
                    let pos = rng.gen_range(bytes.len());
                    let shift = u32::try_from(rng.gen_range(8)).unwrap_or(0);
                    bytes[pos] ^= 1u8.wrapping_shl(shift);
                }
            }
            String::from_utf8_lossy(&bytes).into_owned()
        }
        2 => {
            let other = &seeds[rng.gen_range(seeds.len())];
            let cut1 = floor_char_boundary_compat(base, base.len() / 2);
            let cut2 = floor_char_boundary_compat(other, other.len() / 2);
            format!("{}{}", &base[..cut1], &other[cut2..])
        }
        3 => {
            let depth = 8 + rng.gen_range(24);
            let mut out = String::from("fn nested() -> Int:\n");
            for d in 0..depth {
                out.push_str(&"    ".repeat((d % 8) + 1));
                out.push_str("if true:\n");
            }
            out.push_str("    return ");
            out.push_str(&"(".repeat(depth));
            out.push('1');
            out.push_str(&")".repeat(depth));
            out.push('\n');
            out
        }
        4 => {
            let mut lines: Vec<&str> = base.lines().collect();
            if !lines.is_empty() {
                let drop_idx = rng.gen_range(lines.len());
                lines.remove(drop_idx);
            }
            lines.join("\n")
        }
        _ => {
            let mut raw = vec![0u8; 16 + rng.gen_range(96)];
            for b in &mut raw {
                *b = u8::try_from(rng.gen_range(256)).unwrap_or(b' ');
            }
            String::from_utf8_lossy(&raw).into_owned()
        }
    }
}

fn check_parse_and_fmt(fid_num: u32, src: &str) {
    let fid = FileId(fid_num);
    let parsed = parse(fid, src);
    assert_eq!(
        parsed.syntax(fid).text(),
        src,
        "lossless CST roundtrip failed for input len={}",
        src.len()
    );
    if let Ok(fmt1) = format_source(fid, src) {
        let fmt2 =
            format_source(fid, &fmt1).expect("format_source must remain valid on formatted output");
        assert_eq!(fmt1, fmt2, "format_source is not idempotent");
        let reparsed = parse(FileId(fid_num + 50_000), &fmt1);
        assert_eq!(reparsed.syntax(FileId(fid_num + 50_000)).text(), fmt1);
    }
}

fn fuzz_ksum_decoder(rng: &mut SplitMix64, iters: usize) {
    for i in 0..iters {
        let mut buf = GOLDEN_KSUM_BYTES.to_vec();
        match i % 4 {
            0 => {
                let trunc = rng.gen_range(buf.len() + 1);
                buf.truncate(trunc);
            }
            1 => {
                let flips = 1 + rng.gen_range(6);
                for _ in 0..flips {
                    let pos = rng.gen_range(buf.len());
                    buf[pos] ^= u8::try_from(1 + rng.gen_range(255)).unwrap_or(1);
                }
            }
            2 => {
                buf.extend_from_slice(&[0xFF, 0x00, 0x7F, 0x80, 0x01]);
            }
            _ => {
                let len = rng.gen_range(256);
                buf = (0..len)
                    .map(|_| u8::try_from(rng.gen_range(256)).unwrap_or(0))
                    .collect();
            }
        }
        if let Ok(ksum) = decode_ksum(&buf) {
            let reencoded = encode_ksum(&ksum).expect("re-encode decoded ksum");
            let redecoded = decode_ksum(&reencoded).expect("decode re-encoded ksum");
            assert_eq!(ksum, redecoded);
        }
    }
}

fn fuzz_budget() -> (usize, Option<Duration>) {
    let iters = std::env::var("KOLV_FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(500);
    let max_secs = std::env::var("KOLV_FUZZ_SECONDS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .map(Duration::from_secs);
    (iters, max_secs)
}

#[test]
fn fuzz_parser_cst_and_fmt_never_panic() {
    let root = workspace_root();
    let seeds = collect_seeds(&root);
    let mut rng = SplitMix64::new(0x4B4F_4C56_5041_5253);
    let (min_iters, time_limit) = fuzz_budget();
    let start = Instant::now();

    for (idx, seed) in seeds.iter().enumerate() {
        check_parse_and_fmt(u32::try_from(idx + 1).unwrap_or(1), seed);
    }

    let mut iter = 0usize;
    loop {
        if let Some(limit) = time_limit {
            if start.elapsed() >= limit {
                break;
            }
        } else if iter >= min_iters {
            break;
        }
        let mutated = mutate_text(&mut rng, &seeds, iter);
        let fid = u32::try_from((iter % 10_000) + 1000).unwrap_or(1000);
        check_parse_and_fmt(fid, &mutated);
        iter += 1;
    }

    fuzz_ksum_decoder(&mut rng, min_iters.min(1000));
}
