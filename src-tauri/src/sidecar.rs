//! Supervises the Python inference sidecar.
//!
//! Responsibilities (see docs/research-software_engineer.md §2, §13, §14):
//!   * pick a free loopback port and generate a per-launch bearer token
//!   * spawn the bundled PyInstaller executable ("detector-backend") with those
//!     as env vars, binding to 127.0.0.1 only
//!   * expose the URL + token to the frontend via the `sidecar_info` command
//!
//! Restart-on-crash and `/health` polling are intentionally left as focused
//! follow-ups; the seam is here so they slot in without touching the frontend.

use std::net::TcpListener;
use std::sync::Mutex;

use serde::Serialize;
use tauri::State;

/// Shared, resolved connection details for the running sidecar.
#[derive(Default)]
pub struct SidecarState {
    pub info: Mutex<Option<SidecarInfo>>,
}

#[derive(Clone, Serialize)]
pub struct SidecarInfo {
    pub url: String,
    pub token: String,
}

/// Reserve a free port by binding to :0 and reading the assigned port back.
fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .expect("no free loopback port")
        .local_addr()
        .unwrap()
        .port()
}

/// Cheap per-launch token. Replace with a CSPRNG-backed value before release.
fn launch_token() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    format!("{nanos:x}")
}

/// Resolve connection details and (in a real build) spawn the sidecar binary.
pub fn start(app: &tauri::AppHandle, state: &SidecarState) {
    let port = free_port();
    let token = launch_token();
    let url = format!("http://127.0.0.1:{port}");

    // In development you run the backend yourself:
    //     uvicorn app.main:app --host 127.0.0.1 --port <port>
    // In the packaged app, spawn the bundled sidecar instead, e.g.:
    //
    // use tauri_plugin_shell::ShellExt;
    // let _ = app.shell().sidecar("detector-backend").unwrap()
    //     .env("HOST", "127.0.0.1")
    //     .env("PORT", port.to_string())
    //     .env("APP_TOKEN", &token)
    //     .spawn();
    let _ = app;

    *state.info.lock().unwrap() = Some(SidecarInfo { url, token });
}

/// Command the frontend calls to learn where the sidecar is and how to auth.
#[tauri::command]
pub fn sidecar_info(state: State<'_, SidecarState>) -> Result<SidecarInfo, String> {
    state
        .info
        .lock()
        .unwrap()
        .clone()
        .ok_or_else(|| "sidecar not started".to_string())
}
