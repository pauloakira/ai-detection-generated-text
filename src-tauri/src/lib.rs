mod sidecar;

use sidecar::SidecarState;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_dialog::init())
        .manage(SidecarState::default())
        .setup(|app| {
            let handle = app.handle().clone();
            let state = app.state::<SidecarState>();
            sidecar::start(&handle, &state);
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![sidecar::sidecar_info])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
