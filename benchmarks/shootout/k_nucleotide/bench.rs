fn generate_seq(n: usize) -> Vec<u8> {
    let mut seq = vec![0u8; n];
    let mut seed: i64 = 42;
    for slot in &mut seq {
        seed = (seed * 3877 + 29573) % 139968;
        *slot = if seed < 42404 {
            0
        } else if seed < 70116 {
            1
        } else if seed < 97766 {
            2
        } else {
            3
        };
    }
    seq
}

#[inline(always)]
fn hash_slot(stored: u64, cap_mask: usize) -> usize {
    let x = stored ^ (stored >> 17);
    let h = (x & 0x0FFF_FFFF) * 2_654_435_761;
    ((h ^ (h >> 8)) as usize) & cap_mask
}

fn count_k(seq: &[u8], k: usize, keys: &mut [u64], counts: &mut [i64]) {
    let cap_mask = keys.len() - 1;
    let key_mask = (1u64 << (2 * k)) - 1;
    let mut key: u64 = 0;
    for &b in &seq[..k - 1] {
        key = (key << 2) | (b as u64);
    }
    for &b in &seq[k - 1..] {
        key = ((key << 2) & key_mask) | (b as u64);
        let stored = key + 1;
        let mut slot = hash_slot(stored, cap_mask);
        loop {
            let cur = keys[slot];
            if cur == stored {
                counts[slot] += 1;
                break;
            }
            if cur == 0 {
                keys[slot] = stored;
                counts[slot] = 1;
                break;
            }
            slot = (slot + 1) & cap_mask;
        }
    }
}

fn lookup_k(encoded: u64, keys: &[u64], counts: &[i64]) -> i64 {
    let cap_mask = keys.len() - 1;
    let stored = encoded + 1;
    let mut slot = hash_slot(stored, cap_mask);
    loop {
        let cur = keys[slot];
        if cur == stored {
            return counts[slot];
        }
        if cur == 0 {
            return 0;
        }
        slot = (slot + 1) & cap_mask;
    }
}

fn encode_str(s: &str) -> u64 {
    let mut code = 0u64;
    for b in s.bytes() {
        let v = match b {
            b'A' => 0,
            b'C' => 1,
            b'G' => 2,
            _ => 3,
        };
        code = (code << 2) | v;
    }
    code
}

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(500_000);
    let cap = 1_048_576usize;
    let seq = generate_seq(n);
    let mut keys = vec![0u64; cap];
    let mut counts = vec![0i64; cap];
    let bases = ['A', 'C', 'G', 'T'];

    count_k(&seq, 1, &mut keys[..16], &mut counts[..16]);
    let mut e1: Vec<(usize, i64)> = (0..4)
        .map(|i| (i, lookup_k(i as u64, &keys[..16], &counts[..16])))
        .collect();
    e1.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (code, cnt) in e1 {
        println!("{} {:.3}", bases[code], 100.0 * (cnt as f64) / (n as f64));
    }
    println!();

    keys[..32].fill(0);
    counts[..32].fill(0);
    count_k(&seq, 2, &mut keys[..32], &mut counts[..32]);
    let mut e2: Vec<(usize, i64)> = (0..16)
        .map(|i| (i, lookup_k(i as u64, &keys[..32], &counts[..32])))
        .collect();
    e2.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (code, cnt) in e2 {
        println!(
            "{}{} {:.3}",
            bases[(code >> 2) & 3],
            bases[code & 3],
            100.0 * (cnt as f64) / ((n - 1) as f64)
        );
    }
    println!();

    let queries = ["GGT", "GGTA", "GGTATT", "GGTATTTTAATT", "GGTATTTTAATTTATAGT"];
    for &q in &queries {
        keys.fill(0);
        counts.fill(0);
        count_k(&seq, q.len(), &mut keys, &mut counts);
        let cnt = lookup_k(encode_str(q), &keys, &counts);
        println!("{cnt}\t{q}");
    }
}
