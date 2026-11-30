fn main() {
    // Allows building the extension module with plain cargo (e.g. `cargo build --workspace`) outside
    // of maturin: on macOS, Python symbols have to be resolved when the module is loaded by Python
    // (`-undefined dynamic_lookup`). Maturin adds these flags itself, so this is redundant there.
    pyo3_build_config::add_extension_module_link_args();

    // Required to run the stub generator or tests outside a maturin build (i.e. without the
    // `extension-module` feature, where libpython is linked): adds an rpath to the Python library
    // directory so that these binaries find libpython at runtime. This is a no-op for extension
    // module builds.
    pyo3_build_config::add_libpython_rpath_link_args();
}
