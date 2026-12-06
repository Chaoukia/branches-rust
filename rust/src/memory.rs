//! Memory used by the process, to stop the search at a memory limit.
//!
//! macOS: the physical footprint (as in Activity Monitor, compressed memory included); Linux: the resident set size.

#[cfg(target_os = "macos")]
pub fn footprint() -> Option<u64> {
    extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
    }
    const RUSAGE_INFO_V2: i32 = 2;
    let mut buffer = [0u64; 64]; // Larger than rusage_info_v2.
    let r = unsafe { proc_pid_rusage(std::process::id() as i32, RUSAGE_INFO_V2, buffer.as_mut_ptr()) };
    if r != 0 {
        return None;
    }
    Some(buffer[2 + 7]) // rusage_info_v2.ri_phys_footprint, after the 16-byte uuid and 7 other fields.
}

#[cfg(target_os = "linux")]
pub fn footprint() -> Option<u64> {
    let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
    let resident: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
    Some(resident * 4096)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn footprint() -> Option<u64> {
    None
}
