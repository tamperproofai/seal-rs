use crate::error::{Result, SealError};
use crate::types::{RawTelemetry, TopLogit};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};

pub enum MsCtx {}

pub type FnMsOpen =
    unsafe extern "C" fn(*const c_char, *const c_char, c_int, *mut *mut MsCtx) -> c_int;
pub type FnMsGenerate = unsafe extern "C" fn(
    *mut MsCtx,
    *const i32,
    c_int,
    c_int,
    *mut i32,
    *mut TopLogit,
    c_int,
) -> c_int;
pub type FnMsEncode =
    unsafe extern "C" fn(*mut MsCtx, *const i32, c_int, c_int, *mut f32, c_int) -> c_int;
pub type FnMsForwardVec =
    unsafe extern "C" fn(*mut MsCtx, *const f32, c_int, *mut f32, c_int) -> c_int;
pub type FnMsForwardGraph = unsafe extern "C" fn(
    *mut MsCtx,
    *const i32,
    c_int,
    *const f32,
    c_int,
    *mut f32,
    c_int,
) -> c_int;
pub type FnMsGetTelemetry = unsafe extern "C" fn(*mut MsCtx, *mut RawTelemetry) -> c_int;
pub type FnMsGetReceipt = unsafe extern "C" fn(*mut MsCtx, u64, *mut c_char, usize) -> c_int;
pub type FnMsApplyLeaseJson = unsafe extern "C" fn(*mut MsCtx, *const c_char) -> c_int;
pub type FnMsSetQueryBudget = unsafe extern "C" fn(*mut MsCtx, u64) -> c_int;
pub type FnMsClose = unsafe extern "C" fn(*mut MsCtx);

#[cfg(unix)]
mod sys {
    use super::*;
    pub const RTLD_NOW: c_int = 0x2;
    extern "C" {
        pub fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        pub fn dlerror() -> *const c_char;
        pub fn dlclose(handle: *mut c_void) -> c_int;
    }
}

pub struct RuntimeLib {
    #[cfg(unix)]
    handle: *mut c_void,
    pub ms_open: FnMsOpen,
    pub ms_generate: FnMsGenerate,
    pub ms_encode: FnMsEncode,
    pub ms_forward_vec: FnMsForwardVec,
    pub ms_forward_graph: FnMsForwardGraph,
    pub ms_get_telemetry: FnMsGetTelemetry,
    pub ms_get_receipt: FnMsGetReceipt,
    pub ms_apply_lease_json: FnMsApplyLeaseJson,
    pub ms_set_query_budget: FnMsSetQueryBudget,
    pub ms_close: FnMsClose,
}

unsafe impl Send for RuntimeLib {}
unsafe impl Sync for RuntimeLib {}

fn default_lib_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    for var in ["SEAL_RUNTIME_LIB", "MODELSHIELD_LIB"] {
        if let Ok(val) = std::env::var(var) {
            if !val.is_empty() {
                out.push(PathBuf::from(val));
            }
        }
    }
    let lib_names: &[&str] = if cfg!(target_os = "macos") {
        &["libseal.dylib", "libmodelshield.dylib"]
    } else if cfg!(target_os = "windows") {
        &["seal.dll", "modelshield.dll"]
    } else {
        &["libseal.so", "libmodelshield.so"]
    };
    for lib_name in lib_names {
        out.push(PathBuf::from(lib_name));
        out.push(PathBuf::from(format!("./{lib_name}")));
    }
    out
}

#[cfg(unix)]
unsafe fn resolve_sym<T>(handle: *mut c_void, name: &'static str) -> Result<T> {
    let c_sym = CString::new(name).map_err(|_| SealError::MissingSymbol(name))?;
    let ptr = unsafe { sys::dlsym(handle, c_sym.as_ptr()) };
    if ptr.is_null() {
        return Err(SealError::MissingSymbol(name));
    }
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
}

impl RuntimeLib {
    #[cfg(unix)]
    pub fn load(override_path: Option<&Path>) -> Result<Self> {
        let candidates: Vec<PathBuf> = match override_path {
            Some(p) => vec![p.to_path_buf()],
            None => default_lib_candidates(),
        };
        let mut last_err = String::from("runtime shared library not found; set SEAL_RUNTIME_LIB");
        for cand in candidates {
            if override_path.is_none() && cand.is_absolute() && !cand.exists() {
                continue;
            }
            let c_p = match CString::new(cand.to_string_lossy().as_bytes()) {
                Ok(s) => s,
                Err(_) => continue,
            };
            let handle = unsafe { sys::dlopen(c_p.as_ptr(), sys::RTLD_NOW) };
            if !handle.is_null() {
                return unsafe {
                    Ok(Self {
                        ms_open: resolve_sym(handle, "ms_open")?,
                        ms_generate: resolve_sym(handle, "ms_generate")?,
                        ms_encode: resolve_sym(handle, "ms_encode")?,
                        ms_forward_vec: resolve_sym(handle, "ms_forward_vec")?,
                        ms_forward_graph: resolve_sym(handle, "ms_forward_graph")?,
                        ms_get_telemetry: resolve_sym(handle, "ms_get_telemetry")?,
                        ms_get_receipt: resolve_sym(handle, "ms_get_receipt")?,
                        ms_apply_lease_json: resolve_sym(handle, "ms_apply_lease_json")?,
                        ms_set_query_budget: resolve_sym(handle, "ms_set_query_budget")?,
                        ms_close: resolve_sym(handle, "ms_close")?,
                        handle,
                    })
                };
            }
            let err_p = unsafe { sys::dlerror() };
            if !err_p.is_null() {
                last_err = unsafe { CStr::from_ptr(err_p) }
                    .to_string_lossy()
                    .into_owned();
            }
        }
        Err(SealError::LibraryLoad(last_err))
    }

    #[cfg(not(unix))]
    pub fn load(_override_path: Option<&Path>) -> Result<Self> {
        Err(SealError::LibraryLoad(
            "dynamic C ABI loading requires a Unix host; use SealCliRunner".into(),
        ))
    }
}

#[cfg(unix)]
impl Drop for RuntimeLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { sys::dlclose(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}
