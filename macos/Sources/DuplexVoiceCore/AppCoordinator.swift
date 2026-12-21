import AppKit
import Foundation

/// Top-level macOS application delegate coordinating the transparent right-edge overlay,
/// menu bar status item, global hotkeys, backend process lifecycle, and audio session controller.
@MainActor
public final class DuplexAppDelegate: NSObject, NSApplicationDelegate {
    public let store: CompanionStore
    public private(set) var endpoint: AppEndpointConfig
    public let backendManager: BackendProcessManager
    public let hotkeyManager: GlobalHotkeyManager
    public let sessionController: DuplexSessionControlling

    private var overlayController: RightEdgeOverlayController?
    private var menuBarController: MenuBarController?
    private var appActiveObserver: NSObjectProtocol?
    private var workspaceWakeObserver: NSObjectProtocol?

    public override init() {
        let store = CompanionStore()
        let endpoint = store.serverEndpoint
        let session = LiveDuplexSessionController(store: store)
        let backendManager = BackendProcessManager(endpoint: endpoint, store: store)

        session.onPlannedRestartStarted = { [weak backendManager] in
            backendManager?.beginExternalRestartGrace(durationSeconds: 30.0)
        }

        self.store = store
        self.endpoint = endpoint
        self.sessionController = session
        self.backendManager = backendManager
        self.hotkeyManager = GlobalHotkeyManager()
        super.init()

        store.sessionController = session
    }

    public func applicationDidFinishLaunching(_ notification: Notification) {
        // Stay invisible in the Dock & Cmd+Tab switcher (accessory agent app).
        NSApp.setActivationPolicy(.accessory)

        let overlay = RightEdgeOverlayController(store: store)
        overlay.show()
        self.overlayController = overlay

        let menuBar = MenuBarController(store: store, backendManager: backendManager)
        menuBar.onToggleListening = { [weak self] in
            self?.overlayController?.repositionToRightEdge()
            self?.store.toggleMicrophoneListening()
        }
        menuBar.onSelectStandbyMode = { [weak self] mode in
            self?.store.setStandbyMode(mode, announce: true)
        }
        menuBar.onSelectHotkeyPreset = { [weak self] preset in
            self?.switchToggleHotkeyPreset(preset)
        }
        menuBar.onSelectSpeed = { [weak self] speed in
            self?.store.applyTTSSpeed(speed, announce: true)
        }
        menuBar.onResetConversation = { [weak self] in
            self?.resetConversation()
        }
        menuBar.onToggleHeadphoneMode = { [weak self] in
            self?.toggleHeadphoneMode()
        }
        menuBar.onToggleSystemAEC = { [weak self] in
            self?.toggleSystemAEC()
        }
        menuBar.onChangeServerEndpoint = { [weak self] newEndpoint in
            self?.switchServerEndpoint(newEndpoint)
        }
        menuBar.onMenuWillOpen = { [weak self] in
            self?.sessionController.reconcileMicrophoneState(allowPermissionPrompt: false)
        }
        menuBar.onQuit = {
            NSApp.terminate(nil)
        }
        self.menuBarController = menuBar

        store.onChromeStateChanged = { [weak self] in
            self?.menuBarController?.refreshStatusIcon()
        }

        registerHotkeys(preset: store.toggleHotkeyPreset)

        let env = ProcessInfo.processInfo.environment
        let autoLaunch = env["AFTERSLOWLY_DISABLE_AUTO_BACKEND"] != "1"
            && env["DUPLEX_DISABLE_AUTO_BACKEND"] != "1"
        backendManager.startMonitoring(autoLaunchIfOffline: autoLaunch)
        sessionController.connect(to: endpoint)
        sessionController.setMicrophoneActive(store.shouldAutoRestoreListening)

        appActiveObserver = NotificationCenter.default.addObserver(
            forName: NSApplication.didBecomeActiveNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.sessionController.reconcileMicrophoneState(allowPermissionPrompt: false)
            }
        }
        workspaceWakeObserver = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didWakeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.sessionController.reconcileMicrophoneState(allowPermissionPrompt: false)
            }
        }

        if store.standbyMode == .alwaysOn || store.hasCompletedFirstHotkey {
            let modeSuffix = store.standbyMode == .alwaysOn
                ? "全时聆听"
                : "\(store.toggleHotkeyPreset.displayLabel) 开口"
            let bootMessage = endpoint.isRemote
                ? "After Slowly · 远端 \(endpoint.displayAddress) · \(modeSuffix)"
                : "After Slowly · \(modeSuffix)"
            store.showEphemeralNotice(bootMessage, symbolName: "waveform", durationSeconds: 2.0)
        }

        if store.systemAECEnabled {
            applySystemAEC(enabled: true, announce: false)
        }
    }

    public func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        overlayController?.repositionToRightEdge()

        let noticeText: String
        let symbol: String
        switch store.backendPhase {
        case .ready:
            noticeText = store.isMicActive
                ? "After Slowly 聆听中 · 直接开口（\(store.toggleHotkeyPreset.displayLabel) 静音）"
                : "After Slowly 已静音 · 按 \(store.toggleHotkeyPreset.displayLabel) 开麦"
            symbol = store.isMicActive ? "waveform" : "mic.slash"
        case .starting, .loadingModels:
            noticeText = store.loadingProgressText ?? "After Slowly · 模型加载中…"
            symbol = "waveform.badge.ellipsis"
        case .disconnected:
            noticeText = "After Slowly · 后端未连接"
            symbol = "waveform.slash"
        case .error(let msg):
            noticeText = "After Slowly 异常：\(ActiveTaskItem.truncate(msg, maxCharacters: 34))"
            symbol = "exclamationmark.circle"
        }
        store.showEphemeralNotice(noticeText, symbolName: symbol, durationSeconds: 2.6)
        menuBarController?.openMenu()
        return true
    }

    public func applicationWillTerminate(_ notification: Notification) {
        if let appActiveObserver {
            NotificationCenter.default.removeObserver(appActiveObserver)
            self.appActiveObserver = nil
        }
        if let workspaceWakeObserver {
            NSWorkspace.shared.notificationCenter.removeObserver(workspaceWakeObserver)
            self.workspaceWakeObserver = nil
        }
        hotkeyManager.unregisterAll()
        sessionController.disconnect()
        backendManager.shutdownIfManaged()
    }

    private func registerHotkeys(preset: ToggleListeningHotkeyPreset) {
        let result = hotkeyManager.register(togglePreset: preset) { [weak self] action in
            guard let self else { return }
            switch action {
            case .toggleListening:
                self.overlayController?.repositionToRightEdge()
                self.store.toggleMicrophoneListening()
            case .toggleStandbyMode:
                self.store.toggleStandbyMode()
            case .resetConversation:
                self.resetConversation()
            }
        }
        store.isToggleHotkeyConflicted = !result.toggleListeningRegistered
    }

    private func switchToggleHotkeyPreset(_ preset: ToggleListeningHotkeyPreset) {
        store.toggleHotkeyPreset = preset
        registerHotkeys(preset: preset)
        if store.isToggleHotkeyConflicted {
            store.showEphemeralNotice(
                "快捷键 \(preset.displayLabel) 已被占用，请尝试其他组合",
                symbolName: "exclamationmark.triangle",
                durationSeconds: 3.0
            )
        } else {
            store.showEphemeralNotice(
                "唤醒快捷键已切换为 \(preset.displayLabel)",
                symbolName: "keyboard",
                durationSeconds: 2.0
            )
        }
    }

    private func toggleHeadphoneMode() {
        let next = !store.headphoneModeEnabled
        store.headphoneModeEnabled = next
        if next {
            store.showEphemeralNotice(
                "已开启耳机模式（保留高音质）",
                symbolName: "headphones",
                durationSeconds: 2.0
            )
        } else {
            store.showEphemeralNotice(
                "已关闭耳机模式（启用硬件回声消除）",
                symbolName: "speaker.wave.2",
                durationSeconds: 2.0
            )
        }
    }

    private func toggleSystemAEC() {
        if store.systemAECPendingRestart {
            store.systemAECEnabled = false
            store.systemAECPendingRestart = false
            applySystemAEC(enabled: false, announce: true)
            return
        }
        let next = !store.systemAECEnabled
        store.systemAECEnabled = next
        applySystemAEC(enabled: next, announce: true)
    }

    private func applySystemAEC(enabled: Bool, announce: Bool) {
        guard let liveSession = sessionController as? LiveDuplexSessionController else { return }
        Task { @MainActor [weak self] in
            let status = await liveSession.setSystemAECEnabled(enabled)
            guard let self else { return }
            switch status {
            case .running:
                self.store.systemAECPendingRestart = false
                if announce {
                    self.store.showEphemeralNotice("系统回声消除已开启", symbolName: "waveform.badge.minus", durationSeconds: 2.0)
                }
            case .disabled:
                self.store.systemAECPendingRestart = false
                if announce {
                    self.store.showEphemeralNotice("系统回声消除已关闭", symbolName: "waveform", durationSeconds: 1.8)
                }
            case .permissionPendingRestart, .permissionDenied:
                // Keep toggle checked in pending-restart state instead of snapping unchecked with a hard failure.
                self.store.systemAECEnabled = true
                self.store.systemAECPendingRestart = true
                self.store.showEphemeralNotice(
                    "请在系统设置勾选录屏权限后重启 After Slowly",
                    symbolName: "lock.shield",
                    durationSeconds: 4.5
                )
            case .unavailable(let reason):
                self.store.systemAECPendingRestart = false
                self.store.systemAECEnabled = false
                self.store.showEphemeralNotice(
                    "系统回声消除不可用：\(reason)",
                    symbolName: "exclamationmark.triangle",
                    durationSeconds: 3.5
                )
            }
        }
    }

    private func switchServerEndpoint(_ newEndpoint: AppEndpointConfig) {
        self.endpoint = newEndpoint
        store.serverEndpoint = newEndpoint
        store.resetLocalConversationState(announce: false)

        let env = ProcessInfo.processInfo.environment
        let autoLaunch = env["AFTERSLOWLY_DISABLE_AUTO_BACKEND"] != "1"
            && env["DUPLEX_DISABLE_AUTO_BACKEND"] != "1"
        backendManager.updateEndpoint(newEndpoint, autoLaunchIfOffline: autoLaunch)
        sessionController.connect(to: newEndpoint)

        let label = newEndpoint.isRemote
            ? "已切换至远端服务 \(newEndpoint.displayAddress)"
            : "已恢复本地服务 \(newEndpoint.displayAddress)"
        store.showEphemeralNotice(label, symbolName: newEndpoint.isRemote ? "network" : "desktopcomputer", durationSeconds: 2.4)
    }

    private func resetConversation() {
        store.resetLocalConversationState(announce: true)
        sessionController.resetConversation()
    }
}
