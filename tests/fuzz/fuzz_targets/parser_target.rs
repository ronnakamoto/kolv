#![no_main]

use kolv_fmt::format_source;
use kolv_ksum::decode_ksum;
use kolv_span::FileId;
use kolv_syntax::parse;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = decode_ksum(data);
    let src = String::from_utf8_lossy(data);
    let fid = FileId(1);
    let parsed = parse(fid, &src);
    assert_eq!(parsed.syntax(fid).text(), src);
    if let Ok(fmt1) = format_source(fid, &src) {
        let fmt2 = format_source(fid, &fmt1).expect("idempotent fmt");
        assert_eq!(fmt1, fmt2);
    }
});
