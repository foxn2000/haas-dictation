use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn archives_in(dir: &Path, archives: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read CMake build directory") {
        let path = entry.expect("read CMake build entry").path();
        if path.is_dir() {
            archives_in(&path, archives);
        } else if path.extension().is_some_and(|ext| ext == "a") {
            archives.push(path);
        }
    }
}

fn main() {
    assert_eq!(
        env::var("CARGO_CFG_TARGET_OS").as_deref(),
        Ok("macos"),
        "speech-cpp currently supports only macOS with Metal"
    );
    // Directories are scanned recursively, so a change to any native source
    // (not just the build files) rebuilds the static library.
    for path in [
        "build.rs",
        "speech.cpp/VERSION",
        "speech.cpp/CMakeLists.txt",
        "speech.cpp/include",
        "speech.cpp/src",
        "speech.cpp/vendor",
        "speech.cpp/ggml/CMakeLists.txt",
        "speech.cpp/ggml/cmake",
        "speech.cpp/ggml/include",
        "speech.cpp/ggml/src",
    ] {
        println!("cargo:rerun-if-changed={path}");
    }

    let dst = cmake::Config::new("speech.cpp")
        .profile("Release")
        .define("BUILD_SHARED_LIBS", "OFF")
        .define("GGML_BACKEND_DL", "OFF")
        .define("GGML_METAL", "ON")
        .define("GGML_METAL_EMBED_LIBRARY", "ON")
        .define("GGML_BLAS", "ON")
        .define("GGML_BLAS_VENDOR", "Apple")
        .define("GGML_OPENMP", "OFF")
        .build_target("speech-static")
        .build();

    // Only speech-static and its dependencies were built; enumerate their actual archives.
    let mut archives = Vec::new();
    archives_in(&dst.join("build"), &mut archives);
    archives.sort();
    assert!(
        archives
            .iter()
            .any(|p| p.file_name().is_some_and(|n| n == "libspeech-static.a")),
        "CMake did not produce libspeech-static.a"
    );
    for path in archives {
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("archive name");
        let name = name.strip_prefix("lib").expect("static library prefix");
        println!(
            "cargo:rustc-link-search=native={}",
            path.parent().expect("archive directory").display()
        );
        println!("cargo:rustc-link-lib=static={name}");
    }
    println!("cargo:rustc-link-lib=dylib=c++");
    for framework in ["Foundation", "Metal", "MetalKit", "Accelerate"] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
}
