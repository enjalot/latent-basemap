//! lance_harness: train IVF centroids with Lance's own trainer (lance-index, PR #11300 commit, unmodified) on a
//! sample read from stdin, with the parameters the IVF build path uses (`train_ivf_model` in rust/lance/src/index/
//! vector/ivf.rs: max_iters 50, one redo, L2 over unit vectors for cosine, balance_factor 1.0; e-means sets 0).
//!
//! stdin: u64 n, u64 d, u64 dtype (4 = f32, 2 = f16), then n*d little-endian values (unit rows, in training order).
//! args:  --k K --mode hier|flat|emeans --hk 16 --refine 0 --epochs 5 --max-iters 50 --balance 1.0 --seed S
//!        --threads T --out centroids.f32 (raw k*d f32)
//! stdout: one JSON line (train wall seconds, train CPU seconds of this process, callback counts).
use std::io::{Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float16Type, Float32Type};
use arrow_array::{Float16Array, Float32Array};
use lance_index::vector::kmeans::{EMeansParams, KMeansParams, train_kmeans};
use lance_linalg::distance::DistanceType;

fn cpu_seconds() -> f64 {
    let s = std::fs::read_to_string("/proc/self/stat").unwrap();
    let rest = &s[s.rfind(')').unwrap() + 2..];
    let f: Vec<&str> = rest.split_whitespace().collect();
    // fields 14 and 15 of stat (utime, stime) are at 11 and 12 after the comm field; clock ticks of 1/100 s
    (f[11].parse::<f64>().unwrap() + f[12].parse::<f64>().unwrap()) / 100.0
}

/// start / end marks on stderr (the driver confines its thread and load checks to this window)
fn mark(what: &str) {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
    eprintln!("{what} {t:.3}");
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let get = |name: &str, default: &str| -> String {
        argv.iter().position(|a| a == name).map(|i| argv[i + 1].clone()).unwrap_or_else(|| default.to_string())
    };
    let k: usize = get("--k", "0").parse().unwrap();
    let mode = get("--mode", "hier");
    let hk: usize = get("--hk", "16").parse().unwrap();
    let refine: u32 = get("--refine", "0").parse().unwrap();
    let epochs: f64 = get("--epochs", "5").parse().unwrap();
    let max_iters: u32 = get("--max-iters", "50").parse().unwrap();
    let balance: f32 = get("--balance", "1.0").parse().unwrap();
    let seed: u64 = get("--seed", "1").parse().unwrap();
    let threads: usize = get("--threads", "12").parse().unwrap();
    let out = get("--out", "");
    assert!(k > 0 && !out.is_empty());
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().unwrap();

    let t_load = Instant::now();
    let mut stdin = std::io::stdin().lock();
    let mut hdr = [0u8; 24];
    stdin.read_exact(&mut hdr).unwrap();
    let n = u64::from_le_bytes(hdr[0..8].try_into().unwrap()) as usize;
    let d = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
    let dt = u64::from_le_bytes(hdr[16..24].try_into().unwrap()) as usize;
    assert!(dt == 4 || dt == 2);
    // read straight into the typed vector in 64 MiB pieces (no second copy of a 30 GB sample)
    let mut buf = vec![0u8; 1 << 26];
    let total = n * d;
    let mut v32: Vec<f32> = Vec::new();
    let mut v16: Vec<half::f16> = Vec::new();
    if dt == 4 { v32.reserve_exact(total) } else { v16.reserve_exact(total) }
    let mut left = total * dt;
    while left > 0 {
        let take = left.min(buf.len());
        stdin.read_exact(&mut buf[..take]).unwrap();
        if dt == 4 {
            v32.extend(buf[..take].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())));
        } else {
            v16.extend(buf[..take].chunks_exact(2).map(|b| half::f16::from_le_bytes(b.try_into().unwrap())));
        }
        left -= take;
    }
    let load_s = t_load.elapsed().as_secs_f64();

    let calls = Arc::new(AtomicU64::new(0));
    let c2 = calls.clone();
    let mut params = KMeansParams::new(None, max_iters, 1, DistanceType::L2)
        .with_balance_factor(balance)
        .with_seed(seed)
        .with_refine_iters(refine)
        .with_hierarchical_k(if mode == "flat" { 1 } else { hk })
        .with_on_progress(Arc::new(move |_i, _m| {
            c2.fetch_add(1, Ordering::Relaxed);
        }));
    if mode == "emeans" {
        params = params.with_e_means(EMeansParams { epochs, ..Default::default() });
    } else {
        assert!(mode == "hier" || mode == "flat", "unknown mode {mode}");
    }
    // sample_rate large enough that train_kmeans keeps every row given (the sample is already drawn)
    let sample_rate = n / k + 1;

    let (cent, loss, wall, cpu) = if dt == 4 {
        let arr = Float32Array::from(std::mem::take(&mut v32));
        mark("TRAIN_START");
        let (c0, t0) = (cpu_seconds(), Instant::now());
        let km = train_kmeans::<Float32Type>(&arr, params, d, k, sample_rate).unwrap();
        let (wall, cpu) = (t0.elapsed().as_secs_f64(), cpu_seconds() - c0);
        mark("TRAIN_END");
        (km.centroids.as_primitive::<Float32Type>().values().to_vec(), km.loss, wall, cpu)
    } else {
        let arr = Float16Array::from(std::mem::take(&mut v16));
        mark("TRAIN_START");
        let (c0, t0) = (cpu_seconds(), Instant::now());
        let km = train_kmeans::<Float16Type>(&arr, params, d, k, sample_rate).unwrap();
        let (wall, cpu) = (t0.elapsed().as_secs_f64(), cpu_seconds() - c0);
        mark("TRAIN_END");
        let c = km.centroids.as_primitive::<Float16Type>();
        (c.values().iter().map(|x| x.to_f32()).collect(), km.loss, wall, cpu)
    };
    assert_eq!(cent.len(), k * d, "trained {} values, want {}", cent.len(), k * d);
    let mut f = std::fs::File::create(&out).unwrap();
    let raw: Vec<u8> = cent.iter().flat_map(|x| x.to_le_bytes()).collect();
    f.write_all(&raw).unwrap();
    let rec = serde_json::json!({
        "n": n, "d": d, "dtype_bytes": dt, "k": k, "mode": mode, "hk": hk, "refine_iters": refine, "epochs": epochs,
        "max_iters": max_iters, "balance_factor": balance, "seed": seed, "threads": threads,
        "load_s": load_s, "train_wall_s": wall, "train_cpu_s": cpu, "progress_callbacks": calls.load(Ordering::Relaxed),
        "loss": loss, "finite": cent.iter().all(|x| x.is_finite()),
        "hnsw_speedup_env": std::env::var("LANCE_USE_HNSW_SPEEDUP_INDEXING").unwrap_or_default(),
    });
    println!("{}", rec);
}
