fn main() {
    let crate_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let output_dir = std::path::Path::new(&crate_dir).join("include");
    std::fs::create_dir_all(&output_dir).ok();

    let config = match cbindgen::Config::from_file(
        std::path::Path::new(&crate_dir).join("cbindgen.toml"),
    ) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("cargo:warning=cbindgen config error, skipping header generation: {e}");
            return;
        }
    };

    match cbindgen::Builder::new()
        .with_crate(&crate_dir)
        .with_config(config)
        .generate()
    {
        Ok(bindings) => {
            bindings.write_to_file(output_dir.join("memorus_r.h"));
        }
        Err(e) => {
            eprintln!("cargo:warning=cbindgen generation failed (this is OK on first build): {e}");
        }
    }
}
