import AppKit
import Foundation

/// Native macOS Menu Bar status item (`NSStatusItem`) + `NSMenu`.
/// Keeps the companion invisible from the Dock while giving honest connection diagnostics
/// and instant access to listening, startup mode, hotkeys, audio modes, models, and logs.
@MainActor
public final class MenuBarController: NSObject, NSMenuDelegate {
    private static let microphonePrivacyURL = URL(
        string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
    )!
    private static let screenCapturePrivacyURL = URL(
        string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"
    )!

    private let store: CompanionStore
    private let backendManager: BackendProcessManager
    private let statusItem: NSStatusItem
    private let menu: NSMenu

    public var onToggleListening: (() -> Void)?
    public var onSelectStandbyMode: ((StandbyMode) -> Void)?
    public var onSelectHotkeyPreset: ((ToggleListeningHotkeyPreset) -> Void)?
    public var onSelectSpeed: ((Double) -> Void)?
    public var onToggleHeadphoneMode: (() -> Void)?
    public var onToggleSystemAEC: (() -> Void)?
    public var onResetConversation: (() -> Void)?
    public var onChangeServerEndpoint: ((AppEndpointConfig) -> Void)?
    public var onMenuWillOpen: (() -> Void)?
    public var onQuit: (() -> Void)?

    public init(store: CompanionStore, backendManager: BackendProcessManager) {
        self.store = store
        self.backendManager = backendManager
        self.statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        self.menu = NSMenu()
        super.init()

        self.menu.delegate = self
        self.statusItem.menu = menu
        refreshStatusIcon()
    }

    /// Programmatically opens the menu bar popover (e.g. when the user clicks the app icon again).
    public func openMenu() {
        statusItem.button?.performClick(nil)
    }

    public func refreshStatusIcon() {
        guard let button = statusItem.button else { return }

        let symbolName: String
        let tooltip: String
        var paletteColor: NSColor?
        let isRemote = backendManager.endpoint.isRemote
        let hotkeyLabel = store.toggleHotkeyPreset.displayLabel

        switch store.backendPhase {
        case .starting, .loadingModels:
            symbolName = "waveform.badge.ellipsis"
            let progress = store.loadingProgressText ?? store.backendPhase.displayText(isRemote: isRemote)
            tooltip = "After Slowly · \(progress)"
            paletteColor = .systemOrange
        case .error(let msg):
            symbolName = "exclamationmark.circle"
            tooltip = "After Slowly · 后端异常：\(msg)"
            paletteColor = .systemRed
        case .disconnected:
            symbolName = "waveform.slash"
            tooltip = isRemote ? "After Slowly · 远端后端未连接" : "After Slowly · 后端未连接"
            paletteColor = .systemOrange
        case .ready:
            if store.isMicrophonePermissionDenied {
                symbolName = "mic.slash"
                tooltip = "After Slowly · 麦克风未授权"
                paletteColor = .systemRed
            } else {
                switch store.duplexState {
                case .listening:
                    symbolName = "waveform"
                    tooltip = "After Slowly · 正在聆听"
                    paletteColor = .systemTeal
                case .thinking:
                    symbolName = "sparkles"
                    tooltip = "After Slowly · 正在思考"
                    paletteColor = .systemYellow
                case .speaking:
                    symbolName = "waveform"
                    tooltip = "After Slowly · 正在回复"
                    paletteColor = .systemBlue
                case .interrupted:
                    symbolName = "waveform"
                    tooltip = "After Slowly · 已打断"
                    paletteColor = .systemPink
                case .idle:
                    if store.isMicActive {
                        symbolName = "waveform"
                        tooltip = "After Slowly · 正在待命聆听（按 \(hotkeyLabel) 静音）"
                    } else {
                        symbolName = "mic.slash"
                        tooltip = "After Slowly · 已静音（按 \(hotkeyLabel) 开口）"
                    }
                }
            }
        }

        let baseImage = NSImage(systemSymbolName: symbolName, accessibilityDescription: "After Slowly")
        if let paletteColor, let configured = baseImage?.withSymbolConfiguration(
            NSImage.SymbolConfiguration(paletteColors: [paletteColor])
        ) {
            configured.isTemplate = false
            button.image = configured
        } else {
            baseImage?.isTemplate = true
            button.image = baseImage
        }
        button.toolTip = tooltip
    }

    // MARK: - NSMenuDelegate

    public func menuNeedsUpdate(_ menu: NSMenu) {
        onMenuWillOpen?()
        menu.removeAllItems()

        let isRemote = backendManager.endpoint.isRemote
        let hotkeyPreset = store.toggleHotkeyPreset

        // 1. Honest Live Status Header
        let backendLabel: String
        if let progress = store.loadingProgressText {
            backendLabel = progress
        } else {
            backendLabel = store.backendPhase.displayText(isRemote: isRemote)
        }

        let voiceStatus: String
        if store.isMicrophonePermissionDenied {
            voiceStatus = "麦克风未授权"
        } else if !store.backendPhase.isReady {
            voiceStatus = ""
        } else if !store.isWebSocketConnected {
            voiceStatus = "正在连接语音通道…"
        } else if store.isMicActive {
            voiceStatus = store.duplexState.displayNameZH
        } else {
            voiceStatus = "已静音"
        }

        let statusLine = voiceStatus.isEmpty ? backendLabel : "\(backendLabel) · \(voiceStatus)"
        let headerItem = NSMenuItem(title: "After Slowly  (\(statusLine))", action: nil, keyEquivalent: "")
        headerItem.isEnabled = false
        menu.addItem(headerItem)
        menu.addItem(.separator())

        // 1b. Persistent Actionable Alerts & Last Error Banner
        var hasAlerts = false

        if store.isMicrophonePermissionDenied {
            let micAlert = NSMenuItem(
                title: "⚠ 麦克风未授权 → 打开系统设置",
                action: #selector(handleOpenMicrophoneSettings),
                keyEquivalent: ""
            )
            micAlert.target = self
            menu.addItem(micAlert)
            hasAlerts = true
        }

        if store.isToggleHotkeyConflicted {
            let hotkeyAlert = NSMenuItem(
                title: "⚠ 快捷键 \(hotkeyPreset.displayLabel) 已被占用（点击切换）",
                action: nil,
                keyEquivalent: ""
            )
            hotkeyAlert.submenu = buildHotkeyPresetSubmenu()
            menu.addItem(hotkeyAlert)
            hasAlerts = true
        }

        if store.hardwareAECUnavailable && !store.headphoneModeEnabled {
            let aecAlert = NSMenuItem(
                title: "⚠ 硬件 AEC 不可用（建议戴耳机）",
                action: #selector(handleToggleHeadphoneMode),
                keyEquivalent: ""
            )
            aecAlert.target = self
            menu.addItem(aecAlert)
            hasAlerts = true
        }

        if store.systemAECPendingRestart {
            let screenAlert = NSMenuItem(
                title: "⚠ 请在系统设置勾选录屏权限后重启 After Slowly",
                action: #selector(handleOpenScreenCaptureSettings),
                keyEquivalent: ""
            )
            screenAlert.target = self
            menu.addItem(screenAlert)
            hasAlerts = true
        }

        if let errorText = store.displayLastError {
            let shortError = ActiveTaskItem.truncate(errorText, maxCharacters: 38)
            let errItem = NSMenuItem(title: "✕ 最近错误：\(shortError)", action: nil, keyEquivalent: "")
            let errMenu = NSMenu()

            let detailLine = NSMenuItem(
                title: ActiveTaskItem.truncate(errorText, maxCharacters: 120),
                action: nil,
                keyEquivalent: ""
            )
            detailLine.isEnabled = false
            errMenu.addItem(detailLine)
            errMenu.addItem(.separator())

            let copyItem = NSMenuItem(
                title: "复制错误信息",
                action: #selector(handleCopyText(_:)),
                keyEquivalent: ""
            )
            copyItem.target = self
            copyItem.representedObject = errorText
            errMenu.addItem(copyItem)

            let clearItem = NSMenuItem(
                title: "清除错误",
                action: #selector(handleClearLastError),
                keyEquivalent: ""
            )
            clearItem.target = self
            errMenu.addItem(clearItem)

            errItem.submenu = errMenu
            menu.addItem(errItem)
            hasAlerts = true
        }

        if hasAlerts {
            menu.addItem(.separator())
        }

        // 2. Primary Listen / Mute Toggle
        let toggleTitle = store.isMicActive ? "暂停聆听（静音并停播）" : "开启聆听（开始说话）"
        let toggleItem = NSMenuItem(
            title: toggleTitle,
            action: #selector(handleToggleListening),
            keyEquivalent: hotkeyPreset.menuKeyEquivalent
        )
        toggleItem.keyEquivalentModifierMask = modifierFlags(for: hotkeyPreset)
        toggleItem.target = self
        menu.addItem(toggleItem)

        // 3. Startup / Standby Mode (Clear Binary Choice)
        let modeHeader = NSMenuItem(title: "启动模式（⌥⇧Space 切换）", action: nil, keyEquivalent: "")
        modeHeader.isEnabled = false
        menu.addItem(modeHeader)

        for mode in StandbyMode.allCases {
            let item = NSMenuItem(
                title: "  \(mode.displayTitle)",
                action: #selector(handleSelectStandbyMode(_:)),
                keyEquivalent: ""
            )
            item.target = self
            item.representedObject = mode.rawValue
            item.state = (store.standbyMode == mode) ? .on : .off
            menu.addItem(item)
        }

        // 3b. Global Hotkey Presets
        let hotkeyMenuTitle = store.isToggleHotkeyConflicted
            ? "⚠ 唤醒热键（\(hotkeyPreset.displayLabel) 冲突）"
            : "唤醒热键（\(hotkeyPreset.displayLabel)）"
        let hotkeyItem = NSMenuItem(title: hotkeyMenuTitle, action: nil, keyEquivalent: "")
        hotkeyItem.submenu = buildHotkeyPresetSubmenu()
        menu.addItem(hotkeyItem)

        menu.addItem(.separator())

        // 4. Voice Speed Submenu (0.8x, 1.0x, 1.2x, 1.5x, 1.8x)
        let speedItem = NSMenuItem(
            title: String(format: "播报语速 (%.1f×)", store.ttsSpeed),
            action: nil,
            keyEquivalent: ""
        )
        let speedMenu = NSMenu()
        for preset in CompanionStore.speedPresets {
            let pItem = NSMenuItem(
                title: String(format: "%.1f×", preset),
                action: #selector(handleSelectSpeed(_:)),
                keyEquivalent: ""
            )
            pItem.target = self
            pItem.representedObject = preset
            pItem.state = abs(store.ttsSpeed - preset) < 0.025 ? .on : .off
            speedMenu.addItem(pItem)
        }
        speedItem.submenu = speedMenu
        menu.addItem(speedItem)

        // 5. Audio & Presence Toggles
        let headphoneItem = NSMenuItem(
            title: "耳机模式（关闭硬件回声消除，保留高音质）",
            action: #selector(handleToggleHeadphoneMode),
            keyEquivalent: ""
        )
        headphoneItem.target = self
        headphoneItem.state = store.headphoneModeEnabled ? .on : .off
        menu.addItem(headphoneItem)

        let aecTitle = store.systemAECPendingRestart
            ? "系统回声消除（需重启生效）"
            : "系统回声消除（实验）"
        let aecItem = NSMenuItem(
            title: aecTitle,
            action: #selector(handleToggleSystemAEC),
            keyEquivalent: ""
        )
        aecItem.target = self
        aecItem.state = store.systemAECEnabled ? .on : .off
        menu.addItem(aecItem)

        let hideIdleItem = NSMenuItem(
            title: "静默待机时完全隐藏右侧微光",
            action: #selector(handleToggleHideIdle),
            keyEquivalent: ""
        )
        hideIdleItem.target = self
        hideIdleItem.state = store.hideIdlePresence ? .on : .off
        menu.addItem(hideIdleItem)

        #if DEBUG
        // 6. Visual Preview Submenu (Debug builds only)
        let previewTitle = store.activePreview == nil ? "视觉效果预览（右侧边缘）" : "视觉效果预览（演示中…）"
        let previewItem = NSMenuItem(title: previewTitle, action: nil, keyEquivalent: "")
        let previewMenu = NSMenu()
        addPreviewMenuItem(to: previewMenu, title: "完整对话体验（聆听 → 思考 → 字幕 → 打断）", scenario: .fullConversation)
        previewMenu.addItem(.separator())
        addPreviewMenuItem(to: previewMenu, title: "预览：用户说话（右侧柔光 + 波纹）", scenario: .listening)
        addPreviewMenuItem(to: previewMenu, title: "预览：思考呼吸流光", scenario: .thinking)
        addPreviewMenuItem(to: previewMenu, title: "预览：助手播报（右侧淡入字幕）", scenario: .speaking)
        previewMenu.addItem(.separator())
        let stopPreviewItem = NSMenuItem(title: "停止预览", action: #selector(handleStopPreview), keyEquivalent: "")
        stopPreviewItem.target = self
        stopPreviewItem.isEnabled = (store.activePreview != nil)
        previewMenu.addItem(stopPreviewItem)
        previewItem.submenu = previewMenu
        menu.addItem(previewItem)
        #endif

        menu.addItem(.separator())

        // 7. Active Background Tasks (only shown while tasks are active/lingering)
        if !store.activeTasks.isEmpty {
            let tasksHeader = NSMenuItem(title: "后台任务", action: nil, keyEquivalent: "")
            tasksHeader.isEnabled = false
            menu.addItem(tasksHeader)
            for task in store.activeTasks {
                let badge: String
                switch task.status {
                case .running: badge = "●"
                case .needsInput: badge = "◐"
                case .done: badge = "✓"
                case .failed: badge = "✕"
                case .cancelled: badge = "○"
                }
                let item = NSMenuItem(
                    title: "  \(badge) \(task.compactDisplayText)（\(task.status.displayNameZH)）",
                    action: nil,
                    keyEquivalent: ""
                )
                item.isEnabled = false
                menu.addItem(item)
            }
            menu.addItem(.separator())
        }

        // 8. Per-Slot Models Readiness Submenu (uses additive v1 `model_status` & `model_errors`)
        let modelsTitle = isRemote ? "远端引擎状态" : "本地引擎状态"
        let modelsItem = NSMenuItem(title: modelsTitle, action: nil, keyEquivalent: "")
        let modelsMenu = NSMenu()
        let orderedSlots: [(key: String, label: String)] = [
            ("asr", "语音识别 (ASR)"),
            ("turn_detector", "停顿检测"),
            ("agent", "对话引擎"),
            ("tts", "语音合成 (TTS)"),
        ]

        for slot in orderedSlots {
            let detail = formatModelSlotStatus(key: slot.key)
            let mItem = NSMenuItem(title: "\(slot.label)：\(detail)", action: nil, keyEquivalent: "")
            mItem.isEnabled = false
            modelsMenu.addItem(mItem)

            if let slotError = store.modelErrors[slot.key]?.trimmingCharacters(in: .whitespacesAndNewlines),
               !slotError.isEmpty
            {
                let errLine = NSMenuItem(
                    title: "  ✕ \(ActiveTaskItem.truncate(slotError, maxCharacters: 56))（点击复制）",
                    action: #selector(handleCopyText(_:)),
                    keyEquivalent: ""
                )
                errLine.target = self
                errLine.representedObject = "\(slot.key): \(slotError)"
                modelsMenu.addItem(errLine)
            }
        }
        modelsItem.submenu = modelsMenu
        menu.addItem(modelsItem)

        menu.addItem(.separator())

        // 9. Conversation, Server & Backend Actions
        let resetItem = NSMenuItem(title: "重置对话上下文", action: #selector(handleResetConversation), keyEquivalent: "r")
        resetItem.keyEquivalentModifierMask = [.option, .shift]
        resetItem.target = self
        menu.addItem(resetItem)

        let endpoint = backendManager.endpoint
        let modeBadge = endpoint.isRemote ? "远端" : "本地"
        let serverMenuItem = NSMenuItem(
            title: "服务器：\(endpoint.displayAddress)（\(modeBadge)）",
            action: nil,
            keyEquivalent: ""
        )
        let serverSubmenu = NSMenu()

        let switchServerItem = NSMenuItem(
            title: "切换服务器地址…",
            action: #selector(handlePromptServerURL),
            keyEquivalent: ""
        )
        switchServerItem.target = self
        serverSubmenu.addItem(switchServerItem)

        let restoreLocalItem = NSMenuItem(
            title: "恢复本地服务 (\(AppEndpointConfig.defaultLocal.displayAddress))",
            action: #selector(handleRestoreLocalServer),
            keyEquivalent: ""
        )
        restoreLocalItem.target = self
        restoreLocalItem.isEnabled = (endpoint != AppEndpointConfig.defaultLocal)
        serverSubmenu.addItem(restoreLocalItem)

        serverSubmenu.addItem(.separator())

        let healthItem = NSMenuItem(
            title: "查看服务健康状态 (/health)",
            action: #selector(handleOpenHealthEndpoint),
            keyEquivalent: ""
        )
        healthItem.target = self
        serverSubmenu.addItem(healthItem)

        serverMenuItem.submenu = serverSubmenu
        menu.addItem(serverMenuItem)

        let restartTitle = Self.restartMenuItemTitle(
            shouldManageLocalBackend: backendManager.shouldManageLocalBackend,
            backendManagedByApp: store.backendManagedByApp,
            backendPhase: store.backendPhase
        )
        let restartItem = NSMenuItem(title: restartTitle, action: #selector(handleRestartBackend), keyEquivalent: "")
        restartItem.target = self
        menu.addItem(restartItem)

        if !endpoint.isRemote, backendManager.resolvedLogFileURL() != nil {
            let logItem = NSMenuItem(title: "查看后端日志", action: #selector(handleOpenBackendLog), keyEquivalent: "")
            logItem.target = self
            menu.addItem(logItem)
        }

        menu.addItem(.separator())

        let quitItem = NSMenuItem(title: "退出 After Slowly", action: #selector(handleQuit), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)
    }

    private func buildHotkeyPresetSubmenu() -> NSMenu {
        let submenu = NSMenu()
        for preset in ToggleListeningHotkeyPreset.allCases {
            let item = NSMenuItem(
                title: preset.displayLabel,
                action: #selector(handleSelectHotkeyPreset(_:)),
                keyEquivalent: ""
            )
            item.target = self
            item.representedObject = preset.rawValue
            item.state = (store.toggleHotkeyPreset == preset) ? .on : .off
            submenu.addItem(item)
        }
        return submenu
    }

    private func modifierFlags(for preset: ToggleListeningHotkeyPreset) -> NSEvent.ModifierFlags {
        switch preset {
        case .optionSpace, .optionA:
            return [.option]
        case .controlOptionSpace:
            return [.control, .option]
        }
    }

    internal nonisolated static func restartMenuItemTitle(
        shouldManageLocalBackend: Bool,
        backendManagedByApp: Bool,
        backendPhase: BackendConnectionPhase
    ) -> String {
        if !shouldManageLocalBackend {
            return "刷新远端后端连接"
        }
        if backendManagedByApp {
            return "重启托管的本地后端"
        }
        if backendPhase.isReady {
            return "重启本地语音服务"
        }
        return "启动 / 刷新本地后端连接"
    }

    internal func formatModelSlotStatus(key: String) -> String {
        let pluginName = store.models[key]?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let explicitStatus = store.modelStatus[key]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()

        let badge: String
        if let explicitStatus, !explicitStatus.isEmpty {
            switch explicitStatus {
            case "ready":
                badge = "● 就绪"
            case "loading":
                badge = "◐ 加载中…"
            case "error":
                badge = "✕ 异常"
            case "unloaded":
                badge = "○ 未加载"
            default:
                badge = explicitStatus
            }
        } else if store.loadingStage == key {
            badge = "◐ 加载中…"
        } else if pluginName.isEmpty || pluginName == "unloaded" {
            switch store.backendPhase {
            case .disconnected:
                return "○ 未连接"
            case .starting, .loadingModels:
                return "○ 等待加载"
            case .error, .ready:
                return "○ 未加载"
            }
        } else {
            switch store.backendPhase {
            case .ready: badge = "● 就绪"
            case .starting, .loadingModels: badge = "◐ 加载中…"
            case .error: badge = "✕ 异常"
            case .disconnected: badge = "○ 未连接"
            }
        }

        if pluginName.isEmpty || pluginName == "unloaded" {
            return badge
        }
        return "\(badge) · \(pluginName)"
    }

    #if DEBUG
    private func addPreviewMenuItem(to submenu: NSMenu, title: String, scenario: CompanionStore.PreviewScenario) {
        let item = NSMenuItem(title: title, action: #selector(handleStartPreview(_:)), keyEquivalent: "")
        item.target = self
        item.representedObject = scenario.rawValue
        item.state = (store.activePreview == scenario) ? .on : .off
        submenu.addItem(item)
    }
    #endif

    // MARK: - Actions

    @objc private func handleToggleListening() {
        onToggleListening?()
    }

    @objc private func handleSelectStandbyMode(_ sender: NSMenuItem) {
        guard let raw = sender.representedObject as? String,
              let mode = StandbyMode(rawValue: raw)
        else { return }
        onSelectStandbyMode?(mode)
    }

    @objc private func handleSelectHotkeyPreset(_ sender: NSMenuItem) {
        guard let raw = sender.representedObject as? String,
              let preset = ToggleListeningHotkeyPreset(rawValue: raw)
        else { return }
        onSelectHotkeyPreset?(preset)
    }

    @objc private func handleSelectSpeed(_ sender: NSMenuItem) {
        guard let speed = sender.representedObject as? Double else { return }
        onSelectSpeed?(speed)
    }

    @objc private func handleToggleHeadphoneMode() {
        onToggleHeadphoneMode?()
    }

    @objc private func handleToggleHideIdle() {
        store.hideIdlePresence.toggle()
    }

    @objc private func handleToggleSystemAEC() {
        onToggleSystemAEC?()
    }

    @objc private func handleOpenMicrophoneSettings() {
        NSWorkspace.shared.open(Self.microphonePrivacyURL)
    }

    @objc private func handleOpenScreenCaptureSettings() {
        NSWorkspace.shared.open(Self.screenCapturePrivacyURL)
    }

    @objc private func handleCopyText(_ sender: NSMenuItem) {
        guard let text = sender.representedObject as? String, !text.isEmpty else { return }
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(text, forType: .string)
        store.showEphemeralNotice("已复制错误信息", symbolName: "doc.on.doc", durationSeconds: 1.5)
    }

    @objc private func handleClearLastError() {
        store.clearLastError()
    }

    #if DEBUG
    @objc private func handleStartPreview(_ sender: NSMenuItem) {
        guard let raw = sender.representedObject as? String,
              let scenario = CompanionStore.PreviewScenario(rawValue: raw)
        else { return }
        store.startPreview(scenario)
    }

    @objc private func handleStopPreview() {
        store.stopPreview()
    }
    #endif

    @objc private func handleResetConversation() {
        onResetConversation?()
    }

    @objc private func handlePromptServerURL() {
        let alert = NSAlert()
        alert.messageText = "切换语音服务地址"
        alert.informativeText = "输入远端或局域网服务 URL（例如 http://192.168.1.100:8765）。连接非本机地址时将自动启用纯客户端模式，不启动本地 Python 后端。"
        alert.alertStyle = .informational
        alert.addButton(withTitle: "连接")
        alert.addButton(withTitle: "恢复本地")
        alert.addButton(withTitle: "取消")

        let input = NSTextField(frame: NSRect(x: 0, y: 0, width: 320, height: 24))
        input.placeholderString = "http://192.168.1.100:8765"
        input.stringValue = backendManager.endpoint.normalizedURLString
        alert.accessoryView = input

        NSApp.activate(ignoringOtherApps: true)
        alert.window.initialFirstResponder = input

        let response = alert.runModal()
        switch response {
        case .alertFirstButtonReturn:
            let raw = input.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
            guard let parsed = AppEndpointConfig.parse(raw) else {
                store.showEphemeralNotice(
                    "无效的服务地址：\(raw.isEmpty ? "不能为空" : raw)",
                    symbolName: "exclamationmark.triangle",
                    durationSeconds: 3.0
                )
                return
            }
            onChangeServerEndpoint?(parsed)
        case .alertSecondButtonReturn:
            onChangeServerEndpoint?(.defaultLocal)
        default:
            break
        }
    }

    @objc private func handleRestoreLocalServer() {
        onChangeServerEndpoint?(.defaultLocal)
    }

    @objc private func handleOpenHealthEndpoint() {
        NSWorkspace.shared.open(backendManager.endpoint.healthURL)
    }

    @objc private func handleRestartBackend() {
        backendManager.restartManagedBackend()
    }

    @objc private func handleOpenBackendLog() {
        guard let logPath = backendManager.resolvedLogFileURL() else { return }
        NSWorkspace.shared.open(logPath)
    }

    @objc private func handleQuit() {
        onQuit?()
    }
}
