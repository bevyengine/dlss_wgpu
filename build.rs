use std::{
    env,
    path::{Path, PathBuf},
};

fn main() {
    if cfg!(feature = "mock") {
        return;
    }

    // Get SDK paths
    println!("cargo:rerun-if-env-changed=DLSS_SDK");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    let dlss_sdk = env::var("DLSS_SDK")
        .expect("DLSS_SDK environment variable not set. Consult the dlss_wgpu readme.");
    let vulkan_sdk = env::var("VULKAN_SDK").expect("VULKAN_SDK environment variable not set");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    // Determine platform info
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let platform = match target_os.as_str() {
        "windows" => format!("Windows_{target_arch}"),
        "linux" => format!("Linux_{target_arch}"),
        _ => panic!("DLSS only supports Windows and Linux, not {target_os}."),
    };
    println!("cargo:rustc-env=DLSS_SDK_PLATFORM={platform}");

    // Link to needed libraries
    let mut lib_dir = format!("{dlss_sdk}/lib/{platform}");
    if target_os == "windows" && target_arch == "x86_64" {
        lib_dir.push_str("/x64");
    }
    if !Path::new(&lib_dir).is_dir() {
        panic!("DLSS SDK at {dlss_sdk} has no libraries for {platform}");
    }
    println!("cargo:rustc-link-search=native={lib_dir}");
    if target_os == "windows" {
        let crt_static = env::var("CARGO_CFG_TARGET_FEATURE")
            .is_ok_and(|features| features.split(',').any(|feature| feature == "crt-static"));
        let ngx_lib = if crt_static {
            "nvsdk_ngx_s"
        } else {
            "nvsdk_ngx_d"
        };
        println!("cargo:rustc-link-lib=static={ngx_lib}");
        println!("cargo:rustc-link-lib=dylib=advapi32");
        println!("cargo:rustc-link-lib=dylib=user32");
    } else {
        println!("cargo:rustc-link-lib=static=nvsdk_ngx");
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rustc-link-lib=dylib=dl");
    }

    // Generate rust bindings
    let vulkan_sdk_include = if Path::new(&format!("{vulkan_sdk}/Include")).is_dir() {
        "Include"
    } else {
        "include"
    };
    bindgen::Builder::default()
        .header(format!("{}/src/wrapper.h", env!("CARGO_MANIFEST_DIR")))
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .wrap_static_fns(true)
        .wrap_static_fns_path(out_dir.join("wrap_static_fns"))
        .clang_arg(format!("-I{dlss_sdk}/include"))
        .clang_arg(format!("-I{vulkan_sdk}/{vulkan_sdk_include}"))
        .allowlist_item(".*NGX.*")
        .blocklist_item("Vk.*")
        .blocklist_item("PFN_vk.*")
        .blocklist_item(".*Cuda.*")
        .blocklist_item(".*CUDA.*")
        .blocklist_item(".*D3[Dd].*")
        .generate()
        .unwrap()
        .write_to_file(out_dir.join("bindings.rs"))
        .unwrap();

    // Generate and link a library for static inline functions
    cc::Build::new()
        .file(out_dir.join("wrap_static_fns.c"))
        .includes([
            format!("{dlss_sdk}/include"),
            format!("{vulkan_sdk}/{vulkan_sdk_include}"),
        ])
        .compile("wrap_static_fns");
}
