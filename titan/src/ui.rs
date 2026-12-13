use tray_icon::{Icon, TrayIconBuilder};
use winit::event_loop::EventLoopBuilder;
#[cfg(windows)]
use winit::platform::windows::EventLoopBuilderExtWindows;

/// Tray icon runs on its own thread with its own event loop (Windows requirement:
/// the thread that creates the icon must run an event loop).
pub fn spawn_tray() {
    std::thread::spawn(|| {
        let mut builder = EventLoopBuilder::<()>::new();
        #[cfg(windows)]
        builder.with_any_thread(true);
        let event_loop = match builder.build() {
            Ok(e) => e,
            Err(e) => {
                eprintln!("tray event loop unavailable: {e}");
                return;
            }
        };
        let mut rgba = Vec::with_capacity(32 * 32 * 4);
        for y in 0..32u32 {
            for x in 0..32u32 {
                let d = (((x as f32 - 15.5).powi(2)) + ((y as f32 - 15.5).powi(2))).sqrt();
                let c = if d < 8.0 { [40, 200, 180, 255] }
                        else if d < 12.0 { [20, 90, 110, 255] }
                        else { [0, 0, 0, 0] };
                rgba.extend_from_slice(&c);
            }
        }
        if let Ok(icon) = Icon::from_rgba(rgba, 32, 32) {
            let _tray = TrayIconBuilder::new()
                .with_tooltip("Titan · Bonsai 2.5 27B · PTQ1_0 + MTP")
                .with_icon(icon)
                .build();
            #[allow(deprecated)]
            let _ = event_loop.run(|_, _| {});
        }
    });
}
