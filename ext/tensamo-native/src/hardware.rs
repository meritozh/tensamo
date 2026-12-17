//! Apple Silicon hardware & live thermal/memory probe for Tensamo.

use std::{
    ffi::CString,
    process::Command,
    sync::OnceLock,
};

use nsh_core::prelude::*;

/// Static + recommended-budget hardware profile of this Mac.
#[derive(Debug, Clone, Default, PartialEq, JsObject)]
pub struct HardwareProfile {
    /// Chip name, e.g. `"Apple M4 Max"`.
    pub chip_name: String,
    /// Apple GPU family number (e.g. `9` for M3/M4, `10` for M5).
    pub apple_gpu_family: u32,
    /// Human-readable Metal tier, e.g. `"Metal 4"` or `"Metal 3"`.
    pub metal_version: String,
    /// GPU core count (e.g. `40` on M4 Max).
    pub gpu_cores: u32,
    /// Total logical CPU cores.
    pub cpu_cores: u32,
    /// Performance CPU cores.
    pub perf_cores: u32,
    /// Efficiency CPU cores.
    pub eff_cores: u32,
    /// Total physical unified memory in bytes.
    pub total_memory_bytes: f64,
    /// Recommended GPU working set budget in bytes (~75-78% of unified memory).
    pub recommended_working_set_bytes: f64,
    /// Estimated peak memory bandwidth in GB/s.
    pub bandwidth_gbps: f64,
    /// macOS version string, e.g. `"27.2.1"`.
    pub macos_version: String,
    /// Whether this Mac satisfies Splash's floor (Apple9+ & macOS 26.4+).
    pub splash_supported: bool,
    /// Whether this Mac satisfies Tensa's floor (Apple Silicon Metal).
    pub tensa_supported: bool,
    /// Whether Apple Neural Engine prefill assist is available.
    pub has_ane: bool,
    /// Whether hardware INT8 activation path is available (Apple10 / M5+).
    pub has_int8_activations: bool,
}

/// Live thermal and memory pressure telemetry.
#[derive(Debug, Clone, Default, PartialEq, JsObject)]
pub struct LiveHardwareStatus {
    /// `"nominal"`, `"fair"`, `"serious"`, or `"critical"`.
    pub thermal_state: String,
    /// `"normal"`, `"warning"`, or `"critical"`.
    pub memory_pressure: String,
    /// First private LAN IPv4 address if available.
    pub lan_ip: Option<String>,
}

static CACHED_PROFILE: OnceLock<HardwareProfile> = OnceLock::new();

pub fn probe_profile() -> HardwareProfile {
    CACHED_PROFILE.get_or_init(compute_profile).clone()
}

fn compute_profile() -> HardwareProfile {
    let chip_name = sysctl_string("machdep.cpu.brand_string")
        .unwrap_or_else(|| "Apple Silicon".to_owned());
    let total_mem = sysctl_u64("hw.memsize").unwrap_or(16 * 1024 * 1024 * 1024);
    let cpu_cores = sysctl_u32("hw.ncpu").unwrap_or(8);
    let perf_cores = sysctl_u32("hw.perflevel0.logicalcpu").unwrap_or(cpu_cores);
    let eff_cores = sysctl_u32("hw.perflevel1.logicalcpu").unwrap_or(0);
    let macos_version = read_macos_version();
    let (gpu_cores, metal_version) = read_gpu_info(&chip_name);

    let apple_gpu_family = infer_apple_gpu_family(&chip_name);
    let bandwidth_gbps = estimate_bandwidth_gbps(&chip_name, gpu_cores, total_mem);

    // macOS Metal recommendedMaxWorkingSetSize is ~75% on <=36 GB Macs and ~76-78% on >=48 GB Macs,
    // minus a 1 GiB working-set margin for safe residency.
    let ram_gib = total_mem as f64 / (1024.0 * 1024.0 * 1024.0);
    let share = if ram_gib >= 96.0 {
        0.78
    } else if ram_gib >= 48.0 {
        0.76
    } else {
        0.73
    };
    let margin = (1024.0 * 1024.0 * 1024.0_f64).max(total_mem as f64 * 0.02);
    let recommended_working_set_bytes = ((total_mem as f64 * share) - margin).max(4.0 * 1024.0 * 1024.0 * 1024.0);

    let splash_supported = apple_gpu_family >= 9 && macos_at_least(&macos_version, 26, 4);
    let tensa_supported = chip_name.contains("Apple") || cfg!(target_arch = "aarch64");
    let has_ane = tensa_supported;
    let has_int8_activations = apple_gpu_family >= 10;

    HardwareProfile {
        chip_name,
        apple_gpu_family,
        metal_version,
        gpu_cores,
        cpu_cores,
        perf_cores,
        eff_cores,
        total_memory_bytes: total_mem as f64,
        recommended_working_set_bytes,
        bandwidth_gbps,
        macos_version,
        splash_supported,
        tensa_supported,
        has_ane,
        has_int8_activations,
    }
}

pub fn probe_live() -> LiveHardwareStatus {
    let thermal_level = sysctl_u32("machdep.xcpm.cpu_thermal_level").unwrap_or(0);
    let thermal_state = match thermal_level {
        0..=15 => "nominal",
        16..=45 => "fair",
        46..=75 => "serious",
        _ => "critical",
    }
    .to_owned();

    // kern.memorystatus_vm_pressure_level: 1 = normal, 2 = warning, 4 = critical
    let pressure_raw = sysctl_u32("kern.memorystatus_vm_pressure_level").unwrap_or(1);
    let memory_pressure = match pressure_raw {
        0 | 1 => "normal",
        2 => "warning",
        _ => "critical",
    }
    .to_owned();

    LiveHardwareStatus {
        thermal_state,
        memory_pressure,
        lan_ip: detect_lan_ipv4(),
    }
}

pub fn detect_lan_ipv4() -> Option<String> {
    for iface in ["en0", "en1", "en2", "bridge0"] {
        if let Ok(out) = Command::new("/usr/sbin/ipconfig")
            .args(["getifaddr", iface])
            .output()
        {
            if out.status.success() {
                let ip = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                if !ip.is_empty() && !ip.starts_with("127.") {
                    return Some(ip);
                }
            }
        }
    }
    None
}

fn read_macos_version() -> String {
    Command::new("/usr/bin/sw_vers")
        .arg("-productVersion")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "15.0".to_owned())
}

fn read_gpu_info(chip_name: &str) -> (u32, String) {
    let mut cores = 0u32;
    let mut metal = "Metal 3".to_owned();
    if let Ok(out) = Command::new("/usr/sbin/system_profiler")
        .arg("SPDisplaysDataType")
        .output()
    {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            for line in text.lines() {
                let trimmed = line.trim();
                if let Some(rest) = trimmed.strip_prefix("Total Number of Cores:") {
                    if let Ok(n) = rest.trim().parse::<u32>() {
                        cores = n;
                    }
                } else if let Some(rest) = trimmed.strip_prefix("Metal Support:") {
                    let v = rest.trim();
                    if !v.is_empty() {
                        metal = v.to_owned();
                    }
                }
            }
        }
    }
    if cores == 0 {
        cores = fallback_gpu_cores(chip_name);
    }
    (cores, metal)
}

fn fallback_gpu_cores(chip: &str) -> u32 {
    if chip.contains("Ultra") {
        64
    } else if chip.contains("Max") {
        40
    } else if chip.contains("Pro") {
        20
    } else {
        10
    }
}

fn infer_apple_gpu_family(chip: &str) -> u32 {
    if chip.contains("M6") {
        11
    } else if chip.contains("M5") {
        10
    } else if chip.contains("M4") || chip.contains("M3") {
        9
    } else if chip.contains("M2") {
        8
    } else if chip.contains("M1") {
        7
    } else {
        9
    }
}

fn estimate_bandwidth_gbps(chip: &str, gpu_cores: u32, total_mem_bytes: u64) -> f64 {
    let ram_gb = total_mem_bytes / (1024 * 1024 * 1024);
    if chip.contains("M4 Max") {
        // 32-core M4 Max: 410 GB/s; 40-core M4 Max: 546 GB/s
        if gpu_cores >= 38 { 546.0 } else { 410.0 }
    } else if chip.contains("M4 Pro") {
        273.0
    } else if chip.contains("M4") {
        120.0
    } else if chip.contains("M5 Max") {
        if gpu_cores >= 38 { 614.0 } else { 460.0 }
    } else if chip.contains("M5 Pro") {
        307.0
    } else if chip.contains("M5") {
        153.0
    } else if chip.contains("M3 Max") {
        if gpu_cores >= 38 { 400.0 } else { 300.0 }
    } else if chip.contains("M3 Pro") {
        150.0
    } else if chip.contains("M3") {
        100.0
    } else if chip.contains("Ultra") {
        800.0
    } else if chip.contains("Max") {
        400.0
    } else if chip.contains("Pro") {
        200.0
    } else if ram_gb >= 32 {
        200.0
    } else {
        100.0
    }
}

fn macos_at_least(ver: &str, min_major: u32, min_minor: u32) -> bool {
    let mut parts = ver.split('.');
    let major = parts.next().and_then(|p| p.parse::<u32>().ok()).unwrap_or(0);
    let minor = parts.next().and_then(|p| p.parse::<u32>().ok()).unwrap_or(0);
    (major, minor) >= (min_major, min_minor)
}

fn sysctl_string(name: &str) -> Option<String> {
    let c_name = CString::new(name).ok()?;
    let mut size: libc::size_t = 0;
    let rc = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            std::ptr::null_mut(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || size == 0 {
        return None;
    }
    let mut buf = vec![0u8; size];
    let rc = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return None;
    }
    if let Some(pos) = buf.iter().position(|&b| b == 0) {
        buf.truncate(pos);
    }
    String::from_utf8(buf).ok().map(|s| s.trim().to_owned())
}

fn sysctl_u64(name: &str) -> Option<u64> {
    let c_name = CString::new(name).ok()?;
    let mut val: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    let rc = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            (&mut val as *mut u64).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 { Some(val) } else { None }
}

fn sysctl_u32(name: &str) -> Option<u32> {
    let c_name = CString::new(name).ok()?;
    let mut val: u32 = 0;
    let mut size = std::mem::size_of::<u32>();
    let rc = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            (&mut val as *mut u32).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 { Some(val) } else { None }
}
