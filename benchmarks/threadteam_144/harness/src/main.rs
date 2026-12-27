// threadteam-rs#144 ISSP harness: 24^4 f64 block copy with paired empty fork.
// Small Rust program, threadteam only.  Build with --features old_api for
// 218dfad (0.6.1 API) and --features new_api for d9fea5f / PR #146.

#[cfg(all(not(feature = "old_api"), not(feature = "new_api")))]
compile_error!("enable exactly one of the `old_api` or `new_api` features");
#[cfg(all(feature = "old_api", feature = "new_api"))]
compile_error!("features `old_api` and `new_api` are mutually exclusive");

use std::ffi::c_void;
use std::fs::{self, OpenOptions};
use std::hint::black_box;
use std::io::Write as _;
use std::path::Path;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use threadteam::{Exec, Pool, Team};

const N: usize = 24 * 24 * 24 * 24; // 331,776 f64 = 2,654,208 bytes
const BYTES: usize = N * 8;

extern "C" {
    fn sched_getcpu() -> i32;
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}

fn current_cpu() -> usize {
    unsafe { sched_getcpu() as usize }
}

fn pin_current_thread(cpu: usize) {
    let mut bits = [0u64; 16]; // 1024 CPUs
    bits[cpu / 64] |= 1u64 << (cpu % 64);
    let rc = unsafe { sched_setaffinity(0, bits.len() * 8, bits.as_ptr()) };
    if rc != 0 {
        panic!("sched_setaffinity to cpu {} failed", cpu);
    }
}

/// Runs `f` on a fresh thread pinned to `cpu`; used to give the source and the
/// warm destination one fixed first-touch NUMA node without narrowing the main
/// thread's affinity mask.
fn run_on_cpu<T: Send + 'static>(cpu: usize, f: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::spawn(move || {
        pin_current_thread(cpu);
        f()
    })
    .join()
    .expect("home-cpu helper thread")
}

const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_PRIVATE: i32 = 0x02;
const MAP_ANONYMOUS: i32 = 0x20;

fn map_anon(len: usize) -> *mut f64 {
    let p = unsafe {
        mmap(
            std::ptr::null_mut(),
            len,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if p == usize::MAX as *mut c_void {
        panic!("mmap failed for {} bytes", len);
    }
    p as *mut f64
}

fn unmap_anon(p: *mut f64, len: usize) {
    let rc = unsafe { munmap(p as *mut c_void, len) };
    if rc != 0 {
        panic!("munmap failed");
    }
}

#[derive(Clone, Copy)]
struct SyncPtr(*mut f64);
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}
impl SyncPtr {
    #[inline]
    fn get(self) -> *mut f64 {
        self.0
    }
}

fn parse_cpulist(text: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for piece in text.trim().split(',') {
        if piece.is_empty() {
            continue;
        }
        let mut it = piece.splitn(2, '-');
        let a = it.next().unwrap().trim().parse::<usize>();
        let b = it.next().map(|s| s.trim().parse::<usize>());
        match (a, b) {
            (Ok(lo), None) => out.push(lo),
            (Ok(lo), Some(Ok(hi))) => {
                for c in lo..=hi {
                    out.push(c);
                }
            }
            _ => {}
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn read_affinity() -> Vec<usize> {
    let text = fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("Cpus_allowed_list:") {
            return parse_cpulist(rest);
        }
    }
    panic!("no Cpus_allowed_list in /proc/self/status");
}

fn read_numa_nodes() -> Vec<Vec<usize>> {
    let mut nodes: Vec<(usize, Vec<usize>)> = Vec::new();
    if let Ok(rd) = fs::read_dir("/sys/devices/system/node") {
        for ent in rd.flatten() {
            let name = ent.file_name().to_string_lossy().into_owned();
            if let Some(num) = name.strip_prefix("node").and_then(|s| s.parse::<usize>().ok()) {
                let path = ent.path().join("cpulist");
                if let Ok(t) = fs::read_to_string(path) {
                    let cpus = parse_cpulist(&t);
                    if !cpus.is_empty() {
                        nodes.push((num, cpus));
                    }
                }
            }
        }
    }
    nodes.sort_by_key(|(n, _)| *n);
    if nodes.is_empty() {
        let online = fs::read_to_string("/sys/devices/system/cpu/online")
            .map(|s| parse_cpulist(&s))
            .unwrap_or_else(|_| (0..std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)).collect());
        vec![online]
    } else {
        nodes.into_iter().map(|(_, c)| c).collect()
    }
}

fn node_of(nodes: &[Vec<usize>], cpu: usize) -> usize {
    for (i, n) in nodes.iter().enumerate() {
        if n.binary_search(&cpu).is_ok() {
            return i;
        }
    }
    usize::MAX
}

fn node_label(nodes: &[Vec<usize>], cpu: usize) -> String {
    let n = node_of(nodes, cpu);
    if n == usize::MAX {
        "unknown".to_string()
    } else {
        n.to_string()
    }
}

/// Old 0.6.1 PinStrategy::Spread order: node-round-robin over the mask.
fn old_order(mask: &[usize], nodes: &[Vec<usize>]) -> Vec<usize> {
    let max_nodes = nodes.len().max(1) + 1;
    let mut rank = vec![usize::MAX; max_nodes];
    let mut seen = vec![0usize; max_nodes];
    let mut groups = 0usize;
    let mut keyed: Vec<((usize, usize), usize)> = Vec::with_capacity(mask.len());
    for &cpu in mask {
        let mut g = node_of(nodes, cpu);
        if g == usize::MAX {
            g = max_nodes - 1;
        }
        if rank[g] == usize::MAX {
            rank[g] = groups;
            groups += 1;
        }
        keyed.push(((seen[g], rank[g]), cpu));
        seen[g] += 1;
    }
    keyed.sort_by_key(|&(k, _)| k);
    keyed.into_iter().map(|(_, c)| c).collect()
}

/// Predicted new 0.7.5 default mapping (Places::Threads, [Auto, Close]) for
/// participant `i` of a region of width `p` over mask `mask`.
fn new_default_cpu(mask: &[usize], nodes: &[Vec<usize>], p: usize, i: usize) -> usize {
    let m = mask.len();
    let leader_node = node_of(nodes, mask[0]);
    let cap = mask
        .iter()
        .filter(|&&c| node_of(nodes, c) == leader_node)
        .count();
    if p <= cap {
        // Close: one place per CPU, t <= p; participant i takes place i.
        mask[i.min(m - 1)]
    } else {
        // Spread: t = p <= m singleton places; place is the block start.
        let q = m / p;
        let r = m % p;
        let first = i * q + i.min(r);
        mask[first.min(m - 1)]
    }
}

fn split_shares(p: usize, q: usize) -> Vec<usize> {
    let q = q.min(p).max(1);
    let base = p / q;
    let rem = p % q;
    (0..q).map(|l| base + usize::from(l < rem)).collect()
}

fn lane_starts(shares: &[usize]) -> Vec<(usize, usize)> {
    // (leader participant, lane index); copy bands are split separately.
    let mut s = 0usize;
    let mut out = Vec::with_capacity(shares.len());
    for &sh in shares {
        out.push((s, sh));
        s += sh;
    }
    out
}

fn copy_bands(q: usize) -> Vec<(usize, usize)> {
    // Split N elements into q contiguous bands, as evenly as split_leaves does.
    let base = N / q;
    let rem = N % q;
    let mut out = Vec::with_capacity(q);
    let mut s = 0usize;
    for l in 0..q {
        let len = base + usize::from(l < rem);
        out.push((s, len));
        s += len;
    }
    out
}

#[cfg(feature = "new_api")]
fn old_order_positions(mask: &[usize], nodes: &[Vec<usize>], p: usize) -> Vec<Vec<usize>> {
    let order = old_order(mask, nodes);
    let pos_of = |cpu: usize| mask.iter().position(|&c| c == cpu).unwrap();
    order
        .into_iter()
        .take(p)
        .map(|cpu| vec![pos_of(cpu)])
        .collect()
}

struct Cell {
    p: usize,
    q_req: Option<usize>, // None = automatic width
    reason: &'static str,
}

fn grid(node_type: &str, scope: &str, rehearsal: bool, mask_len: usize) -> Vec<Cell> {
    if rehearsal {
        return vec![
            Cell { p: mask_len, q_req: None, reason: "rehearsal automatic width" },
            Cell { p: mask_len, q_req: Some((mask_len / 4).max(1)), reason: "rehearsal P/4" },
            Cell { p: mask_len, q_req: Some((mask_len / 2).max(1)), reason: "rehearsal P/2" },
            Cell { p: mask_len, q_req: Some(mask_len), reason: "rehearsal full width" },
        ];
    }
    if scope == "one-node" {
        return if node_type == "fat" {
            vec![
                Cell { p: 28, q_req: Some(7), reason: "one-node control P=28 q=7 (P/4): both 1 node" },
                Cell { p: 28, q_req: Some(14), reason: "one-node control P=28 q=14 (P/2): both 1 node" },
                Cell { p: 28, q_req: Some(28), reason: "one-node control P=28 q=28 (local capacity/full width, same q as cross-node q=28): both 1 node" },
                Cell { p: 28, q_req: None, reason: "one-node control P=28 automatic width" },
            ]
        } else {
            vec![
                Cell { p: 16, q_req: Some(4), reason: "one-node control P=16 q=4 (P/4): both 1 node" },
                Cell { p: 16, q_req: Some(8), reason: "one-node control P=16 q=8 (P/2): both 1 node" },
                Cell { p: 16, q_req: Some(16), reason: "one-node control P=16 q=16 (local capacity/full width, same q as cross-node q=16): both 1 node" },
                Cell { p: 16, q_req: None, reason: "one-node control P=16 automatic width" },
            ]
        };
    }
    if node_type == "fat" {
        vec![
            Cell { p: 112, q_req: Some(14), reason: "half local node capacity (14 of 28): old leaders 1 node, new 4 nodes" },
            Cell { p: 112, q_req: Some(28), reason: "P/4 = local node capacity (28): old leaders 1 node, new 4 nodes" },
            Cell { p: 112, q_req: Some(56), reason: "P/2: old leaders 2 nodes (0,2), new 4 nodes" },
            Cell { p: 112, q_req: Some(112), reason: "full width P: both 4 nodes, participant-to-CPU mapping differs" },
            Cell { p: 112, q_req: None, reason: "automatic width at P=112" },
            Cell { p: 96, q_req: Some(24), reason: "reporter cell P=96 q=24: old leaders 1 node, new 4 nodes" },
            Cell { p: 96, q_req: Some(28), reason: "local node capacity (28) at P=96: old 4 nodes (uneven shares), new 4 nodes, mapping differs" },
            Cell { p: 96, q_req: Some(48), reason: "P/2 at P=96: old leaders 2 nodes, new 4 nodes" },
            Cell { p: 96, q_req: Some(96), reason: "full width q=96 at P=96: both 4 nodes, mapping differs" },
            Cell { p: 96, q_req: None, reason: "automatic width at reporter P=96" },
        ]
    } else {
        vec![
            Cell { p: 128, q_req: Some(8), reason: "half local node capacity (8 of 16): old leaders 1 node, new 8 nodes" },
            Cell { p: 128, q_req: Some(16), reason: "local node capacity (16): old leaders 1 node, new 8 nodes" },
            Cell { p: 128, q_req: Some(32), reason: "P/4: old leaders 2 nodes (0,4), new 8 nodes" },
            Cell { p: 128, q_req: Some(64), reason: "P/2: old leaders 4 nodes (even), new 8 nodes" },
            Cell { p: 128, q_req: Some(128), reason: "full width P: both 8 nodes, participant-to-CPU mapping differs" },
            Cell { p: 128, q_req: None, reason: "automatic width at P=128" },
            Cell { p: 96, q_req: Some(24), reason: "reporter cell P=96 q=24 (P/4): old leaders 2 nodes (0,4), new 8 nodes" },
            Cell { p: 96, q_req: Some(16), reason: "local node capacity (16) at P=96: old 4 nodes, new 8 nodes" },
            Cell { p: 96, q_req: Some(48), reason: "P/2 at P=96: old leaders 4 nodes, new 8 nodes" },
            Cell { p: 96, q_req: Some(96), reason: "full width q=96 at P=96: both 8 nodes, mapping differs" },
            Cell { p: 96, q_req: None, reason: "automatic width at reporter P=96" },
        ]
    }
}

fn hostname() -> String {
    fs::read_to_string("/proc/sys/kernel/hostname")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "unknown".to_string())
}

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

fn mhz_stats(cpus: &[usize]) -> (String, String, String) {
    let text = match fs::read_to_string("/proc/cpuinfo") {
        Ok(t) => t,
        Err(_) => return ("missing".into(), "missing".into(), "missing".into()),
    };
    let mut cur: Option<usize> = None;
    let mut vals: Vec<f64> = Vec::new();
    for line in text.lines() {
        let low = line.to_ascii_lowercase();
        if low.starts_with("processor") {
            cur = line.split(':').nth(1).and_then(|s| s.trim().parse::<usize>().ok());
        } else if low.starts_with("cpu mhz") {
            if let (Some(c), Some(v)) = (
                cur,
                line.split(':').nth(1).and_then(|s| s.trim().parse::<f64>().ok()),
            ) {
                if cpus.binary_search(&c).is_ok() {
                    vals.push(v);
                }
            }
        }
    }
    if vals.is_empty() {
        return ("missing".into(), "missing".into(), "missing".into());
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min = vals[0];
    let max = vals[vals.len() - 1];
    let med = if vals.len() % 2 == 1 {
        vals[vals.len() / 2]
    } else {
        0.5 * (vals[vals.len() / 2 - 1] + vals[vals.len() / 2])
    };
    (format!("{:.3}", min), format!("{:.3}", med), format!("{:.3}", max))
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        sorted[lo] * (hi as f64 - pos) + sorted[hi] * (pos - lo as f64)
    }
}

fn ensure_header(path: &str, header: &str) {
    if !Path::new(path).exists() {
        if let Some(parent) = Path::new(path).parent() {
            fs::create_dir_all(parent).ok();
        }
        fs::write(path, format!("{}\n", header)).expect("write header");
    }
}

fn append_line(path: &str, line: &str) {
    let mut f = OpenOptions::new().create(true).append(true).open(path).expect("open out");
    writeln!(f, "{}", line).expect("write row");
}

fn do_fork_copy(
    root: &mut Exec<'_>,
    shares: &[usize],
    src: SyncPtr,
    dst: SyncPtr,
    bands: &[(usize, usize)],
    empty: bool,
) -> Result<(), threadteam::Error> {
    root.reborrow().fork_sized(shares, move |lane, mut child| {
        // Two reborrows per child, as in threadteam-rs#143/#144.
        for _ in 0..2 {
            let _ = black_box(child.reborrow());
        }
        if !empty {
            let (start, len) = bands[lane];
            unsafe {
                std::ptr::copy_nonoverlapping(src.get().add(start), dst.get().add(start), len);
            }
        }
    })
}

struct MapObs {
    lane: usize,
    share: usize,
    cpu: usize,
    place: String,
}

fn map_lanes(
    root: &mut Exec<'_>,
    shares: &[usize],
) -> Vec<MapObs> {
    let obs: Mutex<Vec<MapObs>> = Mutex::new(Vec::with_capacity(shares.len()));
    root.reborrow()
        .fork_sized(shares, |lane, child| {
            let share = child.budget().get();
            let cpu = current_cpu();
            #[cfg(feature = "new_api")]
            let place = match child.place(0) {
                Some(p) => format!(
                    "node={:?};domain={:?};rank={};width={}",
                    p.node, p.domain, p.domain_rank, p.domain_width
                ),
                None => "none".to_string(),
            };
            #[cfg(feature = "old_api")]
            let place = "n/a_old_api".to_string();
            obs.lock().unwrap().push(MapObs { lane, share, cpu, place });
        })
        .expect("mapping fork_sized");
    let mut v = obs.into_inner().unwrap();
    v.sort_by_key(|o| o.lane);
    v
}

fn verify_copy(
    root: &mut Exec<'_>,
    shares: &[usize],
    src: &[f64],
    bands: &[(usize, usize)],
    fresh: bool,
) -> Result<(), String> {
    let sp = SyncPtr(src.as_ptr() as *mut f64);
    if fresh {
        let dst = map_anon(BYTES);
        do_fork_copy(root, shares, sp, SyncPtr(dst), bands, false).map_err(|e| format!("fork: {e}"))?;
        let got = unsafe { std::slice::from_raw_parts(dst, N) };
        let ok = got.iter().zip(src.iter()).all(|(a, b)| a == b);
        unmap_anon(dst, BYTES);
        if !ok {
            return Err("fresh copy mismatch".into());
        }
    } else {
        let mut dst = vec![-1.0f64; N];
        do_fork_copy(root, shares, sp, SyncPtr(dst.as_mut_ptr()), bands, false)
            .map_err(|e| format!("fork: {e}"))?;
        if dst.iter().zip(src.iter()).any(|(a, b)| a != b) {
            return Err("warm copy mismatch".into());
        }
    }
    Ok(())
}

struct MeasureResult {
    samples: Vec<f64>,
    iters: usize,
}

fn measure(
    root: &mut Exec<'_>,
    shares: &[usize],
    src: &[f64],
    bands: &[(usize, usize)],
    empty: bool,
    fresh: bool,
    block_ms: u64,
    blocks: usize,
    home_cpu: usize,
) -> MeasureResult {
    let sp = SyncPtr(src.as_ptr() as *mut f64);
    let mut warm_dst = if !empty && !fresh {
        run_on_cpu(home_cpu, || {
            // Non-zero initialization writes every element (and faults every
            // page) on home_cpu; zeroed vec! could be served by lazy zero
            // pages and first-touched later by the copy lanes.
            let v = vec![-1.0f64; N];
            black_box(v.as_ptr());
            v
        })
    } else {
        Vec::new()
    };
    let warm_ptr = SyncPtr(if warm_dst.is_empty() {
        std::ptr::null_mut()
    } else {
        warm_dst.as_mut_ptr()
    });
    let target_ns = (block_ms.max(1) as u128) * 1_000_000;

    let one_call = |root: &mut Exec<'_>| -> Result<f64, threadteam::Error> {
        if !empty && fresh {
            let dst = map_anon(BYTES);
            let t0 = Instant::now();
            let r = do_fork_copy(root, shares, sp, SyncPtr(dst), bands, false);
            let ns = t0.elapsed().as_nanos() as f64;
            unmap_anon(dst, BYTES);
            r.map(|()| ns)
        } else {
            let t0 = Instant::now();
            let r = do_fork_copy(root, shares, sp, warm_ptr, bands, empty);
            let ns = t0.elapsed().as_nanos() as f64;
            r.map(|()| ns)
        }
    };

    // Warm up the first lazy team setup, then calibrate iterations per block.
    for _ in 0..5 {
        let _ = one_call(root).expect("setup call");
    }
    let mut cal_ns = 0.0;
    let cal_calls = 5usize;
    for _ in 0..cal_calls {
        cal_ns += one_call(root).expect("calibration call");
    }
    let per_call = (cal_ns / cal_calls as f64).max(1.0);
    let iters = ((target_ns as f64 / per_call).round() as usize).clamp(1, 2_000_000);
    let warm_iters = (iters / 5).clamp(5, 10_000);
    for _ in 0..warm_iters {
        one_call(root).expect("warmup call");
    }

    let mut samples = Vec::with_capacity(blocks);
    for _ in 0..blocks {
        if !empty && fresh {
            let mut sum = 0.0f64;
            for _ in 0..iters {
                sum += one_call(root).expect("fresh call");
            }
            samples.push(sum / iters as f64);
        } else {
            let t0 = Instant::now();
            for _ in 0..iters {
                if let Err(e) = do_fork_copy(root, shares, sp, warm_ptr, bands, empty) {
                    panic!("timed call failed: {e}");
                }
            }
            let dt = t0.elapsed().as_nanos() as f64;
            samples.push(dt / iters as f64);
        }
    }
    MeasureResult { samples, iters }
}

fn serial_copy_ns(src: &[f64]) -> f64 {
    let mut dst = vec![0.0f64; N];
    let sp = SyncPtr(src.as_ptr() as *mut f64);
    let dp = SyncPtr(dst.as_mut_ptr());
    let one = || {
        let t0 = Instant::now();
        unsafe {
            std::ptr::copy_nonoverlapping(sp.0, dp.0, N);
        }
        black_box(&dst[0]);
        t0.elapsed().as_nanos() as f64
    };
    let _ = one();
    let mut vals: Vec<f64> = (0..5).map(|_| one()).collect();
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    vals[vals.len() / 2]
}

fn auto_width(root: &mut Exec<'_>, serial_ns: f64) -> usize {
    root.width_for(Duration::from_nanos(serial_ns.max(1.0) as u64), 1)
        .get()
}

struct Args {
    arm: String,
    sha: String,
    placement: String,
    node_type: String,
    scope: String,
    pass: usize,
    rehearsal: bool,
    mapping_only: bool,
    block_ms: u64,
    blocks: usize,
    out_rows: String,
    out_map: String,
    out_pred: String,
    out_meta: String,
}

fn parse_args() -> Args {
    let mut a = Args {
        arm: "arm".into(),
        sha: "0".repeat(40),
        placement: "default".into(),
        node_type: "cpu".into(),
        scope: "full".into(),
        pass: 1,
        rehearsal: false,
        mapping_only: false,
        block_ms: 50,
        blocks: 11,
        out_rows: "rows.tsv".into(),
        out_map: "mapping.tsv".into(),
        out_pred: "predictions.tsv".into(),
        out_meta: "meta.txt".into(),
    };
    let v: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < v.len() {
        let k = &v[i];
        let mut next = || {
            i += 1;
            v.get(i).cloned().unwrap_or_else(|| panic!("missing value for {}", k))
        };
        match k.as_str() {
            "--arm" => a.arm = next(),
            "--sha" => a.sha = next(),
            "--placement" => a.placement = next(),
            "--node-type" => a.node_type = next(),
            "--scope" => a.scope = next(),
            "--pass" => a.pass = next().parse().expect("pass"),
            "--rehearsal" => a.rehearsal = true,
            "--mapping-only" => a.mapping_only = true,
            "--block-ms" => a.block_ms = next().parse().expect("block-ms"),
            "--blocks" => a.blocks = next().parse().expect("blocks"),
            "--out-rows" => a.out_rows = next(),
            "--out-map" => a.out_map = next(),
            "--out-pred" => a.out_pred = next(),
            "--out-meta" => a.out_meta = next(),
            other => panic!("unknown argument {other}"),
        }
        i += 1;
    }
    if a.sha.len() != 40 || !a.sha.chars().all(|c| c.is_ascii_hexdigit()) {
        panic!("--sha must be full 40-hex, got {:?}", a.sha);
    }
    a
}

fn main() {
    let args = parse_args();
    let mask = read_affinity();
    let nodes = read_numa_nodes();
    let host = hostname();
    let job_id = env_or("SLURM_JOB_ID", "none");
    let partition = env_or("SLURM_JOB_PARTITION", "none");
    let nproc = mask.len();
    let nproc_all = parse_cpulist(
        &fs::read_to_string("/sys/devices/system/cpu/online").unwrap_or_else(|_| "".into()),
    )
    .len()
    .max(nproc);
    let allowed = mask
        .iter()
        .map(|c| c.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let nodes_text = nodes
        .iter()
        .enumerate()
        .map(|(i, cpus)| {
            format!(
                "node{}={}",
                i,
                cpus.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(",")
            )
        })
        .collect::<Vec<_>>()
        .join(";");
    let cpu_model = fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|t| {
            t.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split(':').nth(1))
                .map(|s| s.trim().to_string())
        })
        .unwrap_or_else(|| "unknown".into());
    let gov = fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "missing".into());
    let boost = fs::read_to_string("/sys/devices/system/cpu/cpufreq/boost")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "missing".into());

    if !args.rehearsal {
        let expect = if args.scope == "one-node" {
            if args.node_type == "fat" { 28 } else { 16 }
        } else if args.node_type == "fat" {
            112
        } else {
            128
        };
        if mask.len() != expect {
            panic!(
                "affinity mask has {} CPUs, expected {} for node_type={} scope={}; mask={}",
                mask.len(), expect, args.node_type, args.scope, allowed
            );
        }
    }

    // Source is initialized and first-touched on the leader's home CPU (mask[0])
    // by a helper thread, so every arm/placement process starts with the same
    // source page placement while the main thread keeps the whole mask.
    let home_cpu = mask[0];
    let (src, serial_ns): (Vec<f64>, f64) = run_on_cpu(home_cpu, || {
        let src: Vec<f64> = (0..N).map(|i| ((i % 997) as f64) * 0.5 + 1.0).collect();
        let ns = serial_copy_ns(&src);
        (src, ns)
    });

    let rows_header = [
        "threadteam_sha", "arm", "placement", "node_type", "scope", "pass", "host", "job_id", "partition",
        "nproc", "nproc_all", "allowed_cpus", "P", "q", "q_requested", "reason", "workload", "mode",
        "share_sum", "share_min", "share_max", "median_ns", "min_ns", "max_ns", "p25_ns", "p75_ns",
        "samples_ns", "iters_per_block", "mhz_before_min", "mhz_before_med", "mhz_before_max",
        "mhz_after_min", "mhz_after_med", "mhz_after_max", "serial_copy_ns", "auto_q",
    ].join("\t");
    let map_header = [
        "threadteam_sha", "arm", "placement", "node_type", "scope", "pass", "host", "P", "q", "q_requested",
        "lane", "share", "leader_participant", "predicted_old_cpu", "predicted_old_node",
        "predicted_new_cpu", "predicted_new_node", "observed_cpu", "observed_node", "match_old",
        "match_new", "places",
    ].join("\t");
    let pred_header = [
        "threadteam_sha", "arm", "placement", "node_type", "scope", "pass", "host", "P", "q", "q_requested",
        "reason", "old_leaders_cpus", "old_leaders_nodes", "old_nodes_used", "new_leaders_cpus",
        "new_leaders_nodes", "new_nodes_used",
    ].join("\t");
    let meta_header = [
        "threadteam_sha", "arm", "placement", "node_type", "scope", "pass", "host", "job_id",
        "partition", "nproc", "nproc_all", "allowed_cpus", "numa_nodes", "cpu_model", "governor",
        "boost", "serial_copy_ns", "mhz_before_min", "mhz_before_med", "mhz_before_max",
    ].join("\t");
    if !args.mapping_only {
        ensure_header(&args.out_rows, &rows_header);
    }
    ensure_header(&args.out_map, &map_header);
    ensure_header(&args.out_pred, &pred_header);
    ensure_header(&args.out_meta, &meta_header);

    let (mbmin, mbmed, mbmax) = mhz_stats(&mask);
    let meta = format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{}\t{}\t{}",
        args.sha, args.arm, args.placement, args.node_type, args.scope, args.pass, host, job_id,
        partition, nproc, nproc_all, allowed, nodes_text, cpu_model, gov, boost, serial_ns,
        mbmin, mbmed, mbmax
    );
    append_line(&args.out_meta, &meta);

    let cells = grid(&args.node_type, &args.scope, args.rehearsal, mask.len());
    let mut seen_cells: Vec<(usize, usize)> = Vec::new();

    for cell in cells {
        let p = cell.p;
        if p > mask.len() {
            panic!("cell P={} exceeds affinity mask {} CPUs", p, mask.len());
        }
        // Build pool with the placement variant.
        let mut builder = Pool::builder()
            .threads(p)
            .acquire_timeout(Duration::from_secs(60));
        #[cfg(feature = "old_api")]
        {
            if args.placement == "old_order" {
                panic!("old_order placement is not supported by the 0.6.1 API; its default is old order");
            }
            builder = builder.pin_strategy(threadteam::PinStrategy::Spread);
        }
        #[cfg(feature = "new_api")]
        {
            if args.placement == "old_order" {
                let list = old_order_positions(&mask, &nodes, p);
                builder = builder.places(&[threadteam::Places::List(list)]);
            }
        }
        let pool = builder.build().expect("build pool");
        let team: Team = pool.into_team(p).expect("into_team");

        // Determine q (automatic width may depend on this team).
        let auto_q = {
            let mut root = team.exec(p);
            auto_width(&mut root, serial_ns)
        };
        let q = cell.q_req.unwrap_or(auto_q).clamp(1, p);
        let q_requested = cell.q_req.map(|v| v.to_string()).unwrap_or_else(|| "auto".into());
        if seen_cells.contains(&(p, q)) {
            // Automatic width equals a fixed cell already in the grid: skip duplicate.
            continue;
        }
        seen_cells.push((p, q));
        let reason = if cell.q_req.is_none() && q == auto_q {
            format!("{} (chosen q={})", cell.reason, q)
        } else {
            cell.reason.to_string()
        };
        let shares = split_shares(p, q);
        let starts = lane_starts(&shares);
        let share_sum: usize = shares.iter().sum();
        let share_min = *shares.iter().min().unwrap();
        let share_max = *shares.iter().max().unwrap();
        let bands = copy_bands(q);
        let order = old_order(&mask, &nodes);

        // Predicted leaders for this cell.
        let mut old_cpus = Vec::new();
        let mut old_nodes = Vec::new();
        let mut new_cpus = Vec::new();
        let mut new_nodes = Vec::new();
        for &(leader, _) in &starts {
            let oc = order[leader];
            old_cpus.push(oc.to_string());
            old_nodes.push(node_label(&nodes, oc));
            let nc = new_default_cpu(&mask, &nodes, p, leader);
            new_cpus.push(nc.to_string());
            new_nodes.push(node_label(&nodes, nc));
        }
        let old_nodes_used = {
            let mut u: Vec<&String> = old_nodes.iter().collect();
            u.sort();
            u.dedup();
            u.len()
        };
        let new_nodes_used = {
            let mut u: Vec<&String> = new_nodes.iter().collect();
            u.sort();
            u.dedup();
            u.len()
        };
        append_line(
            &args.out_pred,
            &format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                args.sha, args.arm, args.placement, args.node_type, args.scope, args.pass, host, p, q,
                q_requested, reason,
                old_cpus.join(","), old_nodes.join(","), old_nodes_used,
                new_cpus.join(","), new_nodes.join(","), new_nodes_used
            ),
        );

        // Mapping run (untimed) and placement verification.
        let obs = {
            let mut root = team.exec(p);
            map_lanes(&mut root, &shares)
        };
        if obs.len() != q {
            panic!("mapping observed {} lanes, expected {}", obs.len(), q);
        }
        for (lane, (leader, _share)) in starts.iter().enumerate() {
            let o = &obs[lane];
            let oc = order[*leader];
            let nc = new_default_cpu(&mask, &nodes, p, *leader);
            let match_old = o.cpu == oc;
            let match_new = o.cpu == nc;
            append_line(
                &args.out_map,
                &format!(
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    args.sha, args.arm, args.placement, args.node_type, args.scope, args.pass, host, p, q,
                    q_requested, lane, o.share, leader, oc, node_label(&nodes, oc), nc,
                    node_label(&nodes, nc), o.cpu, node_label(&nodes, o.cpu),
                    if match_old { "yes" } else { "no" },
                    if match_new { "yes" } else { "no" }, o.place
                ),
            );
        }
        // For default placement on new API expect match_new; for old API or
        // old_order placement expect match_old.  One-node both agree.
        let expected_old = args.placement == "old_order" || cfg!(feature = "old_api");
        let mut mismatches = 0usize;
        for (lane, (leader, _)) in starts.iter().enumerate() {
            let o = &obs[lane];
            let want = if expected_old {
                order[*leader]
            } else {
                new_default_cpu(&mask, &nodes, p, *leader)
            };
            if o.cpu != want {
                mismatches += 1;
            }
        }
        if mismatches > 0 {
            panic!(
                "placement verification failed: {} lanes differ from prediction (arm={} placement={} P={} q={})",
                mismatches, args.arm, args.placement, p, q
            );
        }

        // Correctness (warm and fresh) + paired empty fork.
        {
            let mut root = team.exec(p);
            verify_copy(&mut root, &shares, &src, &bands, false).expect("warm copy correctness");
            verify_copy(&mut root, &shares, &src, &bands, true).expect("fresh copy correctness");
            do_fork_copy(
                &mut root,
                &shares,
                SyncPtr(src.as_ptr() as *mut f64),
                SyncPtr(std::ptr::null_mut()),
                &bands,
                true,
            )
            .expect("empty fork");
        }

        if args.mapping_only {
            continue;
        }

        // Timing: copy warm, copy fresh, paired empty fork.
        let mut root = team.exec(p);
        let modes: [(&str, &str, bool, bool); 3] = [
            ("copy", "warm", false, false),
            ("copy", "fresh", false, true),
            ("empty", "none", true, false),
        ];
        for (workload, mode, empty, fresh) in modes {
            let (bmin, bmed, bmax) = mhz_stats(&mask);
            let res = measure(&mut root, &shares, &src, &bands, empty, fresh, args.block_ms, args.blocks, home_cpu);
            let (amin, amed, amax) = mhz_stats(&mask);
            let mut sorted = res.samples.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median = quantile(&sorted, 0.5);
            let p25 = quantile(&sorted, 0.25);
            let p75 = quantile(&sorted, 0.75);
            let min = sorted[0];
            let max = sorted[sorted.len() - 1];
            let samples = res
                .samples
                .iter()
                .map(|v| format!("{:.3}", v))
                .collect::<Vec<_>>()
                .join(",");
            append_line(
                &args.out_rows,
                &format!(
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{}",
                    args.sha, args.arm, args.placement, args.node_type, args.scope, args.pass, host, job_id,
                    partition, nproc, nproc_all, allowed, p, q, q_requested, reason, workload, mode,
                    share_sum, share_min, share_max, median, min, max, p25, p75, samples,
                    res.iters, bmin, bmed, bmax, amin, amed, amax, serial_ns, auto_q
                ),
            );
        }
    }
}
