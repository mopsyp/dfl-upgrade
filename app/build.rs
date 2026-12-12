fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon.ico");
        res.set_manifest_file("assets/dflive.manifest");
        res.set("FileDescription", "DFLive");
        res.set("ProductName", "DFLive");
        res.compile().expect("resources");
    }
    println!("cargo:rerun-if-changed=assets");
}
