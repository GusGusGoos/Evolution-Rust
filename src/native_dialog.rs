//! Native Windows file dialogs.
//!
//! Evidence: `GalleryViewController` and the file browsers use
//! `NativeFileSO.shared.OpenFiles/SaveFile`, which on Windows opens the
//! standard `GetOpenFileNameW` / `GetSaveFileNameW` dialogs.

use std::ffi::c_void;
use std::path::PathBuf;

#[repr(C)]
struct OpenFileNameW {
    l_struct_size: u32,
    hwnd_owner: *mut c_void,
    h_instance: *mut c_void,
    lpstr_filter: *const u16,
    lpstr_custom_filter: *mut u16,
    n_max_cust_filter: u32,
    n_filter_index: u32,
    lpstr_file: *mut u16,
    n_max_file: u32,
    lpstr_file_title: *mut u16,
    n_max_file_title: u32,
    lpstr_initial_dir: *const u16,
    lpstr_title: *const u16,
    flags: u32,
    n_file_offset: u16,
    n_file_extension: u16,
    lpstr_def_ext: *const u16,
    l_cust_data: isize,
    lpfn_hook: *mut c_void,
    lp_template_name: *const u16,
    pv_reserved: *mut c_void,
    dw_reserved: u32,
    flags_ex: u32,
}

#[link(name = "comdlg32")]
unsafe extern "system" {
    fn GetOpenFileNameW(ofn: *mut OpenFileNameW) -> i32;
    fn GetSaveFileNameW(ofn: *mut OpenFileNameW) -> i32;
}

const OFN_OVERWRITEPROMPT: u32 = 0x0000_0002;
const OFN_NOCHANGEDIR: u32 = 0x0000_0008;
const OFN_PATHMUSTEXIST: u32 = 0x0000_0800;
const OFN_FILEMUSTEXIST: u32 = 0x0000_1000;
const OFN_EXPLORER: u32 = 0x0008_0000;

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Builds the double-NUL terminated filter list used by the Win32 dialogs.
fn filter(description: &str, pattern: &str) -> Vec<u16> {
    let mut out = Vec::new();
    out.extend(wide(description));
    out.extend(wide(pattern));
    out.push(0);
    out
}

fn run(
    open: bool,
    title: &str,
    description: &str,
    pattern: &str,
    extension: &str,
    suggested_name: &str,
    initial_dir: Option<&std::path::Path>,
) -> Option<PathBuf> {
    let mut file_buffer = [0u16; 1024];
    if !suggested_name.is_empty() {
        let name = wide(suggested_name);
        let n = name.len().min(file_buffer.len() - 1);
        file_buffer[..n].copy_from_slice(&name[..n]);
    }
    let filter = filter(description, pattern);
    let title = wide(title);
    let ext = wide(extension);
    let initial = initial_dir.map(|p| wide(&p.to_string_lossy()));
    let mut ofn = OpenFileNameW {
        l_struct_size: std::mem::size_of::<OpenFileNameW>() as u32,
        hwnd_owner: std::ptr::null_mut(),
        h_instance: std::ptr::null_mut(),
        lpstr_filter: filter.as_ptr(),
        lpstr_custom_filter: std::ptr::null_mut(),
        n_max_cust_filter: 0,
        n_filter_index: 1,
        lpstr_file: file_buffer.as_mut_ptr(),
        n_max_file: file_buffer.len() as u32,
        lpstr_file_title: std::ptr::null_mut(),
        n_max_file_title: 0,
        lpstr_initial_dir: initial
            .as_ref()
            .map(|d| d.as_ptr())
            .unwrap_or(std::ptr::null()),
        lpstr_title: title.as_ptr(),
        flags: OFN_EXPLORER | OFN_NOCHANGEDIR | OFN_PATHMUSTEXIST
            | if open { OFN_FILEMUSTEXIST } else { OFN_OVERWRITEPROMPT },
        n_file_offset: 0,
        n_file_extension: 0,
        lpstr_def_ext: ext.as_ptr(),
        l_cust_data: 0,
        lpfn_hook: std::ptr::null_mut(),
        lp_template_name: std::ptr::null(),
        pv_reserved: std::ptr::null_mut(),
        dw_reserved: 0,
        flags_ex: 0,
    };
    let ok = unsafe {
        if open {
            GetOpenFileNameW(&mut ofn)
        } else {
            GetSaveFileNameW(&mut ofn)
        }
    };
    if ok == 0 {
        return None;
    }
    let len = file_buffer.iter().position(|&c| c == 0).unwrap_or(0);
    if len == 0 {
        return None;
    }
    Some(PathBuf::from(String::from_utf16_lossy(&file_buffer[..len])))
}

pub fn open_file(title: &str, description: &str, pattern: &str) -> Option<PathBuf> {
    run(true, title, description, pattern, "", "", None)
}

pub fn save_file(
    title: &str,
    description: &str,
    pattern: &str,
    extension: &str,
    suggested_name: &str,
    initial_dir: Option<&std::path::Path>,
) -> Option<PathBuf> {
    run(
        false,
        title,
        description,
        pattern,
        extension,
        suggested_name,
        initial_dir,
    )
}
