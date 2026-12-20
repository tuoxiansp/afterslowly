import AppKit
import DuplexVoiceCore

@MainActor
private func runApp() {
    let app = NSApplication.shared
    let delegate = DuplexAppDelegate()
    app.delegate = delegate
    app.setActivationPolicy(.accessory)
    app.run()
}

runApp()
