import Foundation
import Observation

/// Central reactive state store driving the right-edge ambient overlay and menu bar.
@MainActor
@Observable
public final class CompanionStore {
    public enum PreviewScenario: String, Sendable {
        case listening
        case thinking
        case speaking
        case fullConversation
    }

    private enum DefaultsKey {
        static let standbyMode = "duplex.desktop.standby_mode"
        static let micActive = "duplex.desktop.mic_active"
        static let userExplicitlyMuted = "duplex.desktop.user_explicitly_muted"
        static let ttsSpeed = "duplex.desktop.tts_speed"
        static let hideIdlePresence = "duplex.desktop.hide_idle_presence"
        static let systemAECEnabled = "duplex.desktop.system_aec_enabled"
        static let headphoneModeEnabled = "afterslowly.headphone_mode"
        static let toggleHotkeyPreset = "afterslowly.hotkey_preset"
        static let hasCompletedFirstHotkey = "afterslowly.hasCompletedFirstHotkey"
        static let serverURL = AppEndpointConfig.defaultServerURLDefaultsKey
    }

    // MARK: - User Preferences & Mode

    public var standbyMode: StandbyMode {
        didSet {
            defaults.set(standbyMode.rawValue, forKey: DefaultsKey.standbyMode)
            notifyChromeChanged()
        }
    }

    public var isMicActive: Bool {
        didSet {
            if !suppressMicIntentPersistence {
                inSessionDesiredMicActive = isMicActive
                if isMicActive {
                    userExplicitlyMuted = false
                } else if standbyMode == .alwaysOn || oldValue {
                    userExplicitlyMuted = true
                }
                defaults.set(isMicActive, forKey: DefaultsKey.micActive)
                defaults.set(userExplicitlyMuted, forKey: DefaultsKey.userExplicitlyMuted)
            }
            if !suppressSessionMicSync {
                sessionController?.setMicrophoneActive(isMicActive)
            }
            notifyChromeChanged()
        }
    }

    /// Tracks whether the user explicitly muted the microphone (vs. a transient
    /// permission denial or audio startup failure).
    public private(set) var userExplicitlyMuted: Bool

    /// True when listening should automatically activate or re-attach on launch,
    /// WebSocket reconnect, permission recovery, or wake.
    public var shouldAutoRestoreListening: Bool {
        if isMicActive {
            return true
        }
        guard !userExplicitlyMuted else {
            return false
        }
        return standbyMode == .alwaysOn || inSessionDesiredMicActive
    }

    public var hideIdlePresence: Bool {
        didSet {
            defaults.set(hideIdlePresence, forKey: DefaultsKey.hideIdlePresence)
            notifyChromeChanged()
        }
    }

    public var systemAECEnabled: Bool {
        didSet {
            defaults.set(systemAECEnabled, forKey: DefaultsKey.systemAECEnabled)
            notifyChromeChanged()
        }
    }

    /// True when macOS Screen Recording permission has been requested and requires an app restart to take effect.
    public var systemAECPendingRestart: Bool = false {
        didSet {
            if systemAECPendingRestart != oldValue {
                notifyChromeChanged()
            }
        }
    }

    /// When enabled, disables hardware `VoiceProcessingIO` so Bluetooth headphones keep full-band stereo audio.
    public var headphoneModeEnabled: Bool {
        didSet {
            defaults.set(headphoneModeEnabled, forKey: DefaultsKey.headphoneModeEnabled)
            if headphoneModeEnabled {
                hardwareAECUnavailable = false
            }
            sessionController?.setHeadphoneMode(headphoneModeEnabled)
            notifyChromeChanged()
        }
    }

    /// True when speakerphone mode (`!headphoneModeEnabled`) failed to activate hardware `VoiceProcessingIO`.
    public var hardwareAECUnavailable: Bool = false {
        didSet {
            if hardwareAECUnavailable != oldValue {
                notifyChromeChanged()
            }
        }
    }

    public var toggleHotkeyPreset: ToggleListeningHotkeyPreset {
        didSet {
            defaults.set(toggleHotkeyPreset.rawValue, forKey: DefaultsKey.toggleHotkeyPreset)
            notifyChromeChanged()
        }
    }

    /// True when the active toggle-listening global hotkey conflicted with another macOS app/shortcut.
    public var isToggleHotkeyConflicted: Bool = false {
        didSet {
            if isToggleHotkeyConflicted != oldValue {
                notifyChromeChanged()
            }
        }
    }

    /// Persisted in `afterslowly.hasCompletedFirstHotkey`; once the user presses `⌥Space` once while ready,
    /// the first-launch right-edge ready prompt fades away permanently.
    public var hasCompletedFirstHotkey: Bool {
        didSet {
            defaults.set(hasCompletedFirstHotkey, forKey: DefaultsKey.hasCompletedFirstHotkey)
            notifyChromeChanged()
        }
    }

    public var ttsSpeed: Double {
        didSet {
            defaults.set(ttsSpeed, forKey: DefaultsKey.ttsSpeed)
            notifyChromeChanged()
        }
    }

    public var serverEndpoint: AppEndpointConfig {
        didSet {
            defaults.set(serverEndpoint.normalizedURLString, forKey: DefaultsKey.serverURL)
            notifyChromeChanged()
        }
    }

    // MARK: - Live Duplex & Acoustic Telemetry

    public var duplexState: DuplexState = .idle {
        didSet {
            if duplexState != oldValue {
                notifyChromeChanged()
            }
        }
    }

    /// Smoothed user microphone loudness normalized to [0, 1].
    public var micEnergy: Double = 0.0

    /// Smoothed assistant playback loudness normalized to [0, 1].
    public var outputEnergy: Double = 0.0

    /// Incremented on barge-in interruption to trigger a gentle ripple transition.
    public var interruptPulseCount: Int = 0

    // MARK: - Live Transcript & Session Status

    public private(set) var partialUserTranscript: String = ""
    public private(set) var lastFinalUserTranscript: String = ""
    public private(set) var activeAssistantTurnId: Int?
    public private(set) var activeAssistantReplyText: String = ""
    public private(set) var lastErrorMessage: String? {
        didSet {
            if lastErrorMessage != oldValue {
                notifyChromeChanged()
            }
        }
    }
    public private(set) var lastErrorCode: String?

    /// Persistent error summary shown at the top of the menu bar until recovered or cleared.
    public var displayLastError: String? {
        if let msg = lastErrorMessage?.trimmingCharacters(in: .whitespacesAndNewlines), !msg.isEmpty {
            return msg
        }
        if case .error(let phaseMsg) = backendPhase {
            let trimmed = phaseMsg.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                return trimmed
            }
        }
        return nil
    }

    public var isWebSocketConnected: Bool = false {
        didSet {
            if isWebSocketConnected != oldValue {
                notifyChromeChanged()
            }
        }
    }

    public var isMicrophonePermissionDenied: Bool = false {
        didSet {
            if isMicrophonePermissionDenied != oldValue {
                notifyChromeChanged()
            }
        }
    }

    // MARK: - Right-Edge Subtitles (Audio-Synced)

    public private(set) var currentSubtitle: SubtitleLine?
    public private(set) var previousSubtitle: SubtitleLine?
    public private(set) var isSubtitleVisible: Bool = false

    // MARK: - Right-Edge Background Tasks (Wire Contract v1 `task`)

    public static let maxVisibleTasks: Int = 3
    public var terminalTaskDismissSeconds: Double = 2.5
    public private(set) var activeTasks: [ActiveTaskItem] = []

    // MARK: - Ephemeral Mode / Hotkey Notice

    public private(set) var ephemeralNotice: EphemeralNotice?

    // MARK: - Backend Health & Models

    public var backendPhase: BackendConnectionPhase = .disconnected {
        didSet {
            if backendPhase != oldValue {
                notifyChromeChanged()
            }
        }
    }

    public var models: [String: String] = [:] {
        didSet {
            if models != oldValue {
                notifyChromeChanged()
            }
        }
    }

    public var loadingStage: String? = nil {
        didSet {
            if loadingStage != oldValue {
                notifyChromeChanged()
            }
        }
    }

    public var modelStatus: [String: String] = [:] {
        didSet {
            if modelStatus != oldValue {
                notifyChromeChanged()
            }
        }
    }

    public var modelErrors: [String: String] = [:] {
        didSet {
            if modelErrors != oldValue {
                notifyChromeChanged()
            }
        }
    }

    /// Whisper-light right-edge status line displayed while speech models are downloading/loading.
    public var loadingProgressText: String? {
        switch backendPhase {
        case .loadingModels:
            let stage = loadingStage?.trimmingCharacters(in: .whitespacesAndNewlines)
                ?? modelStatus.first(where: { $0.value == "loading" })?.key
            switch stage {
            case "asr":
                return "加载语音模型 · ASR (1/3)…"
            case "turn_detector":
                return "加载语音模型 · 停顿检测 (2/3)…"
            case "tts":
                return "加载语音模型 · TTS (3/3)…"
            case "agent":
                return "正在连接对话引擎 · Agent…"
            default:
                let speechSlots = ["asr", "turn_detector", "tts"]
                let readyCount = speechSlots.filter { modelStatus[$0] == "ready" }.count
                if readyCount > 0 && readyCount < speechSlots.count {
                    return "加载语音模型 (\(readyCount)/\(speechSlots.count))…"
                }
                return serverEndpoint.isRemote ? "远端正在加载语音模型…" : "加载语音模型…"
            }
        case .starting:
            return serverEndpoint.isRemote ? "正在连接远端语音服务…" : "正在启动本地语音服务…"
        case .disconnected, .ready, .error:
            return nil
        }
    }

    /// Shown on the right edge before the user's first `⌥Space` press once the backend is ready.
    public var shouldShowFirstLaunchReadyPrompt: Bool {
        backendPhase == .ready && !hasCompletedFirstHotkey && !isMicActive && activePreview == nil
    }

    public var firstLaunchReadyPromptText: String {
        "After Slowly 已就绪 · 按 \(toggleHotkeyPreset.displayLabel) 开口"
    }

    public private(set) var activeSessions: Int = 0
    public private(set) var reportedActiveTasks: Int = 0

    public var backendManagedByApp: Bool = false
    public var backendLogPath: URL?

    // MARK: - Preview Simulation State

    public private(set) var activePreview: PreviewScenario?

    // MARK: - Internal Wiring

    private let defaults: UserDefaults
    private var inSessionDesiredMicActive: Bool
    private var suppressMicIntentPersistence: Bool = false
    private var suppressSessionMicSync: Bool = false
    private var pendingMicActivationAnnouncement: Bool = false
    private var lastErrorToastCode: String?
    private var lastErrorToastUptime: TimeInterval = -.infinity
    public var errorToastThrottleSeconds: Double = 6.0
    public var backendLoadFailedToastThrottleSeconds: Double = 15.0
    private var pendingSubtitles: [AudioChunkKey: SubtitleEventPayload] = [:]
    private var minAllowedTurnId: Int = 0
    private var lastDisplayedClauseKey: (turnId: Int, clauseId: Int)?
    private var subtitleFadeTask: Task<Void, Never>?
    private var noticeFadeTask: Task<Void, Never>?
    private var taskDismissTasks: [String: Task<Void, Never>] = [:]
    private var previewTask: Task<Void, Never>?

    public weak var sessionController: DuplexSessionControlling?
    public var onChromeStateChanged: (() -> Void)?

    public static let speedPresets: [Double] = [0.8, 1.0, 1.2, 1.5, 1.8]

    public init(
        defaults: UserDefaults = .standard,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) {
        self.defaults = defaults

        let savedMode = defaults.string(forKey: DefaultsKey.standbyMode)
            .flatMap(StandbyMode.init(rawValue:)) ?? .hotkeyStandby
        let savedExplicitMute = defaults.object(forKey: DefaultsKey.userExplicitlyMuted) as? Bool ?? false
        let initialMicActive: Bool
        switch savedMode {
        case .alwaysOn:
            initialMicActive = !savedExplicitMute
        case .hotkeyStandby:
            // Clear binary startup semantics: hotkeyStandby always starts muted on cold launch.
            initialMicActive = false
        }
        let savedSpeed = defaults.object(forKey: DefaultsKey.ttsSpeed) as? Double ?? 1.2
        let savedHideIdle = defaults.object(forKey: DefaultsKey.hideIdlePresence) as? Bool ?? false
        let savedSystemAEC = defaults.object(forKey: DefaultsKey.systemAECEnabled) as? Bool ?? false
        let savedHeadphoneMode = defaults.object(forKey: DefaultsKey.headphoneModeEnabled) as? Bool ?? false
        let savedHotkeyPreset = defaults.string(forKey: DefaultsKey.toggleHotkeyPreset)
            .flatMap(ToggleListeningHotkeyPreset.init(rawValue:)) ?? .optionSpace
        let savedFirstHotkey = defaults.object(forKey: DefaultsKey.hasCompletedFirstHotkey) as? Bool ?? false
        let resolvedEndpoint = AppEndpointConfig.resolve(
            defaults: defaults,
            environment: environment,
            defaultsKey: DefaultsKey.serverURL
        )

        self.standbyMode = savedMode
        self.userExplicitlyMuted = (savedMode == .alwaysOn) ? savedExplicitMute : false
        self.inSessionDesiredMicActive = initialMicActive
        self.isMicActive = initialMicActive
        self.ttsSpeed = Self.clampSpeed(savedSpeed)
        self.hideIdlePresence = savedHideIdle
        self.systemAECEnabled = savedSystemAEC
        self.headphoneModeEnabled = savedHeadphoneMode
        self.toggleHotkeyPreset = savedHotkeyPreset
        self.hasCompletedFirstHotkey = savedFirstHotkey
        self.serverEndpoint = resolvedEndpoint
    }

    public nonisolated static func clampSpeed(_ speed: Double) -> Double {
        guard speed.isFinite else { return 1.0 }
        return (min(2.0, max(0.6, speed)) * 100.0).rounded() / 100.0
    }

    // MARK: - Standby Mode & Hotkey Controls

    public func markFirstHotkeyCompleted() {
        if !hasCompletedFirstHotkey {
            hasCompletedFirstHotkey = true
        }
    }

    public func setStandbyMode(_ mode: StandbyMode, announce: Bool = true) {
        stopPreview()
        standbyMode = mode
        switch mode {
        case .alwaysOn:
            userExplicitlyMuted = false
            defaults.set(false, forKey: DefaultsKey.userExplicitlyMuted)
            isMicActive = true
            if announce {
                showEphemeralNotice("开机自动开麦 · 全时聆听", symbolName: "waveform")
            }
        case .hotkeyStandby:
            let shouldCancelTurn = (duplexState == .speaking || duplexState == .thinking || outputEnergy > 0 || (sessionController?.hasActivePlayback ?? false))
            isMicActive = false
            if shouldCancelTurn {
                sessionController?.cancelCurrentTurn()
                dismissSubtitlesImmediately()
            }
            duplexState = .idle
            micEnergy = 0
            outputEnergy = 0
            if announce {
                showEphemeralNotice("开机静音 · 按 \(toggleHotkeyPreset.displayLabel) 开/关麦", symbolName: "mic.slash")
            }
        }
    }

    public func toggleStandbyMode() {
        let next: StandbyMode = (standbyMode == .alwaysOn) ? .hotkeyStandby : .alwaysOn
        setStandbyMode(next, announce: true)
    }

    public func toggleMicrophoneListening() {
        stopPreview()

        // Muting is always allowed immediately and stops any active speaking/thinking turn without wiping history.
        if isMicActive {
            let shouldCancelTurn = (duplexState == .speaking || duplexState == .thinking || outputEnergy > 0 || (sessionController?.hasActivePlayback ?? false))
            isMicActive = false
            if shouldCancelTurn {
                sessionController?.cancelCurrentTurn()
                dismissSubtitlesImmediately()
            }
            duplexState = .idle
            micEnergy = 0
            outputEnergy = 0
            showEphemeralNotice("已静音待机", symbolName: "mic.slash")
            return
        }

        // Unmuting requires a ready backend so we never pretend-listen & silently drop audio frames.
        switch backendPhase {
        case .starting, .loadingModels:
            showEphemeralNotice("模型加载中，请稍候", symbolName: "waveform.badge.ellipsis", durationSeconds: 2.0)
            return
        case .disconnected:
            showEphemeralNotice("后端未连接", symbolName: "waveform.slash", durationSeconds: 2.4)
            return
        case .error(let msg):
            let short = ActiveTaskItem.truncate(msg, maxCharacters: 42)
            showEphemeralNotice("后端异常：\(short)", symbolName: "exclamationmark.triangle", durationSeconds: 3.0)
            return
        case .ready:
            break
        }

        markFirstHotkeyCompleted()

        // Check OS microphone authorization BEFORE optimistically displaying "随时聆听中".
        let authStatus = sessionController?.microphoneAuthorizationStatus ?? .authorized
        switch authStatus {
        case .denied:
            inSessionDesiredMicActive = true
            userExplicitlyMuted = false
            defaults.set(false, forKey: DefaultsKey.userExplicitlyMuted)
            handleMicrophonePermissionDenied()
        case .notDetermined:
            inSessionDesiredMicActive = true
            userExplicitlyMuted = false
            defaults.set(false, forKey: DefaultsKey.userExplicitlyMuted)
            pendingMicActivationAnnouncement = true
            sessionController?.setMicrophoneActive(true)
        case .authorized:
            isMicActive = true
            showEphemeralNotice("随时聆听中", symbolName: "waveform")
        }
    }

    public func applyTTSSpeed(_ speed: Double, announce: Bool = false) {
        let clamped = Self.clampSpeed(speed)
        ttsSpeed = clamped
        sessionController?.updateTTSSpeed(clamped)
        if announce {
            showEphemeralNotice(String(format: "语速 %.2f×", clamped), symbolName: "gauge.with.needle")
        }
    }

    /// Applies a speed value confirmed by the server without re-sending `config`.
    public func applyServerTTSSpeed(_ speed: Double) {
        let clamped = Self.clampSpeed(speed)
        if abs(ttsSpeed - clamped) > 0.005 {
            ttsSpeed = clamped
        }
    }

    /// Updates local microphone loudness from native `AVAudioEngine` capture.
    public func updateLocalMicEnergy(_ normalizedEnergy: Double) {
        guard isMicActive else {
            micEnergy = 0
            return
        }
        let clamped = min(1.0, max(0.0, normalizedEnergy))
        micEnergy = micEnergy * 0.45 + clamped * 0.55
    }

    /// Updates assistant speaker loudness synchronized with active playback buffers.
    public func updateLocalOutputEnergy(_ normalizedEnergy: Double) {
        let clamped = min(1.0, max(0.0, normalizedEnergy))
        outputEnergy = clamped == 0 ? 0 : (outputEnergy * 0.35 + clamped * 0.65)
    }

    public func updatePartialUserTranscript(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        partialUserTranscript = trimmed
    }

    public func finalizeUserTranscript(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        partialUserTranscript = ""
        if !trimmed.isEmpty {
            lastFinalUserTranscript = trimmed
        }
    }

    public func updateAssistantReply(turnId: Int, text: String, isFinal: Bool, cancelled: Bool = false) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            activeAssistantTurnId = turnId
            activeAssistantReplyText = trimmed
        } else if isFinal && activeAssistantTurnId == turnId && cancelled {
            activeAssistantReplyText = ""
        }
    }

    /// Applies Wire Contract v1 `GET /health` payload (including additive optional diagnostics).
    public func applyHealthResponse(_ health: BackendHealthResponse) {
        models = health.models
        loadingStage = health.loadingStage
        modelStatus = health.modelStatus ?? [:]
        modelErrors = health.modelErrors ?? [:]
        activeSessions = health.activeSessions
        reportedActiveTasks = health.activeTasks
        if !isWebSocketConnected {
            applyServerTTSSpeed(health.ttsSpeed)
        }
        applyRuntimePhase(
            ready: health.ready,
            phase: health.phase,
            ok: health.ok,
            healthError: health.error,
            slotErrors: health.modelErrors
        )
    }

    /// Applies Wire Contract v1 WS `session` snapshot fields without disturbing active playback.
    public func applySessionSnapshot(
        ready: Bool,
        phase: RuntimePhase,
        models snapshotModels: [String: String]?,
        ttsSpeed serverSpeed: Double?
    ) {
        if let snapshotModels, !snapshotModels.isEmpty {
            models = snapshotModels
        }
        if let serverSpeed {
            applyServerTTSSpeed(serverSpeed)
        }
        applyRuntimePhase(ready: ready, phase: phase, ok: phase != .error)
    }

    private func applyRuntimePhase(
        ready: Bool,
        phase: RuntimePhase,
        ok: Bool,
        healthError: String? = nil,
        slotErrors: [String: String]? = nil
    ) {
        let wasError: Bool = {
            if case .error = backendPhase { return true }
            return false
        }()

        if ready || phase == .ready {
            backendPhase = .ready
            loadingStage = nil
            // Clear backend startup/load errors on recovery, while preserving recoverable runtime errors
            // (e.g. invalid API key) during routine 4s /health polls until the user clears or succeeds.
            if wasError {
                lastErrorMessage = nil
                lastErrorCode = nil
            }
        } else if phase == .error || !ok {
            let trimmedHealthError = healthError?.trimmingCharacters(in: .whitespacesAndNewlines)
            let firstSlotError = slotErrors?.values
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .first(where: { !$0.isEmpty })
            let msg = (trimmedHealthError?.isEmpty == false ? trimmedHealthError! : nil)
                ?? firstSlotError
                ?? lastErrorMessage
                ?? "后端模型加载异常"
            backendPhase = .error(msg)
            lastErrorMessage = msg
        } else {
            backendPhase = .loadingModels
        }
    }

    public func recordBackendError(_ message: String) {
        let trimmed = message.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        lastErrorMessage = trimmed
        lastErrorCode = nil
    }

    public func clearLastError() {
        lastErrorMessage = nil
        lastErrorCode = nil
        lastErrorToastCode = nil
        lastErrorToastUptime = -.infinity
    }

    public func applyServerError(
        code: String,
        message: String,
        recoverable: Bool,
        nowUptime: TimeInterval = ProcessInfo.processInfo.systemUptime
    ) {
        let trimmedCode = code.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedMessage = message.trimmingCharacters(in: .whitespacesAndNewlines)
        let display = trimmedMessage.isEmpty ? trimmedCode : trimmedMessage
        guard !display.isEmpty else { return }

        lastErrorMessage = display
        lastErrorCode = trimmedCode.isEmpty ? nil : trimmedCode

        let cooldown = (trimmedCode == "BACKEND_LOAD_FAILED")
            ? backendLoadFailedToastThrottleSeconds
            : errorToastThrottleSeconds
        let toastKey = trimmedCode.isEmpty ? display : trimmedCode
        let isThrottled = (lastErrorToastCode == toastKey) && (nowUptime - lastErrorToastUptime < cooldown)

        if !isThrottled {
            lastErrorToastCode = toastKey
            lastErrorToastUptime = nowUptime
            let notice = trimmedCode.isEmpty ? display : "[\(trimmedCode)] \(display)"
            showEphemeralNotice(notice, symbolName: "exclamationmark.triangle", durationSeconds: 3.5)
        }

        if !recoverable {
            backendPhase = .error(display)
        }
    }

    /// Synchronizes `isMicActive` with runtime session state (e.g., after permission
    /// approval or capture recovery) without re-triggering `sessionController`.
    public func syncMicActiveFromSession(_ active: Bool, persistIntent: Bool = false) {
        let prevPersist = suppressMicIntentPersistence
        let prevSync = suppressSessionMicSync
        suppressMicIntentPersistence = !persistIntent
        suppressSessionMicSync = true
        defer {
            suppressMicIntentPersistence = prevPersist
            suppressSessionMicSync = prevSync
        }
        if isMicActive != active {
            isMicActive = active
        }
        if active && pendingMicActivationAnnouncement {
            pendingMicActivationAnnouncement = false
            showEphemeralNotice("随时聆听中", symbolName: "waveform")
        } else if !active {
            pendingMicActivationAnnouncement = false
        }
    }

    public func handleMicrophonePermissionDenied() {
        isMicrophonePermissionDenied = true
        pendingMicActivationAnnouncement = false
        // Preserve the user's listening intent (`inSessionDesiredMicActive` / `userExplicitlyMuted`)
        // so listening auto-restores as soon as macOS Microphone permission is granted.
        syncMicActiveFromSession(false, persistIntent: false)
        duplexState = .idle
        micEnergy = 0
        showEphemeralNotice("需要麦克风权限，请在系统设置中授权", symbolName: "mic.slash.fill", durationSeconds: 4.0)
    }

    public func showEphemeralNotice(_ text: String, symbolName: String, durationSeconds: Double = 1.6) {
        noticeFadeTask?.cancel()
        let notice = EphemeralNotice(text: text, symbolName: symbolName)
        ephemeralNotice = notice
        noticeFadeTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(durationSeconds))
            guard !Task.isCancelled, let self else { return }
            if self.ephemeralNotice?.id == notice.id {
                self.ephemeralNotice = nil
            }
        }
    }

    // MARK: - Background Task Whisper Pipeline (Wire Contract v1 `task`)

    /// Upserts a background task update and auto-dismisses terminal tasks after `terminalTaskDismissSeconds`.
    public func applyTaskEvent(_ event: TaskEventPayload, now: Date = Date()) {
        let taskID = event.taskId.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !taskID.isEmpty else { return }

        taskDismissTasks.removeValue(forKey: taskID)?.cancel()

        let item = ActiveTaskItem(
            taskID: taskID,
            title: event.title,
            status: event.status,
            summary: event.summary,
            updatedAt: now
        )

        if let existingIndex = activeTasks.firstIndex(where: { $0.taskID == taskID }) {
            activeTasks[existingIndex] = item
        } else {
            activeTasks.insert(item, at: 0)
            enforceVisibleTaskCap()
        }

        if item.status.isTerminal {
            let dismissDelay = terminalTaskDismissSeconds
            let stamp = item.updatedAt
            taskDismissTasks[taskID] = Task { [weak self] in
                if dismissDelay > 0 {
                    try? await Task.sleep(for: .seconds(dismissDelay))
                }
                guard !Task.isCancelled, let self else { return }
                self.dismissTaskIfUnchanged(taskID: taskID, updatedAt: stamp)
            }
        }

        notifyChromeChanged()
    }

    public func clearActiveTasks() {
        for task in taskDismissTasks.values {
            task.cancel()
        }
        taskDismissTasks.removeAll()
        if !activeTasks.isEmpty {
            activeTasks.removeAll()
            notifyChromeChanged()
        }
    }

    private func enforceVisibleTaskCap() {
        while activeTasks.count > Self.maxVisibleTasks {
            // Prefer evicting the oldest terminal task before evicting an active running task.
            let evictionIndex: Int
            if let oldestTerminal = activeTasks.enumerated()
                .filter({ $0.element.status.isTerminal })
                .min(by: { $0.element.updatedAt < $1.element.updatedAt })?.offset
            {
                evictionIndex = oldestTerminal
            } else if let oldestActive = activeTasks.enumerated()
                .min(by: { $0.element.updatedAt < $1.element.updatedAt })?.offset
            {
                evictionIndex = oldestActive
            } else {
                evictionIndex = activeTasks.count - 1
            }

            let removed = activeTasks.remove(at: evictionIndex)
            taskDismissTasks.removeValue(forKey: removed.taskID)?.cancel()
        }
    }

    private func dismissTaskIfUnchanged(taskID: String, updatedAt: Date) {
        taskDismissTasks.removeValue(forKey: taskID)
        guard let idx = activeTasks.firstIndex(where: { $0.taskID == taskID }),
              activeTasks[idx].status.isTerminal,
              activeTasks[idx].updatedAt == updatedAt
        else {
            return
        }
        activeTasks.remove(at: idx)
        notifyChromeChanged()
    }

    // MARK: - Audio-Synced Subtitle Pipeline (Wire Contract v1 `subtitle`)

    public func applyDuplexState(_ newState: DuplexState, reason: String? = nil) {
        duplexState = newState
        switch newState {
        case .idle:
            micEnergy = 0
            outputEnergy = 0
        case .listening:
            outputEnergy = 0
        case .thinking:
            micEnergy = 0
        case .speaking:
            break
        case .interrupted:
            interruptPulseCount &+= 1
            outputEnergy = 0
        }

        switch reason {
        case "silent":
            showEphemeralNotice("已保持静默", symbolName: "speaker.slash", durationSeconds: 1.2)
        case "empty_transcript":
            showEphemeralNotice("未听清", symbolName: "ear", durationSeconds: 1.2)
        default:
            break
        }
    }

    public func dismissSubtitlesImmediately() {
        subtitleFadeTask?.cancel()
        lastDisplayedClauseKey = nil
        isSubtitleVisible = false
        currentSubtitle = nil
        previousSubtitle = nil
    }

    /// Buffers an incoming v1 `subtitle` clause keyed by `(turn_id, seq)` before its paired
    /// first binary audio chunk begins playing on the speaker.
    public func registerSubtitle(_ subtitle: SubtitleEventPayload) {
        guard subtitle.turnId >= minAllowedTurnId else { return }
        let trimmed = subtitle.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let key = AudioChunkKey(turnId: subtitle.turnId, seq: subtitle.seq)
        pendingSubtitles[key] = subtitle
    }

    /// Invoked when audio chunk `(turnId, seq)` actually begins playing on the speaker.
    /// Guarantees right-edge subtitles stay synchronized with spoken audio rather than
    /// flashing the entire LLM paragraph early.
    public func notifyAudioChunkStarted(turnId: Int, seq: Int) {
        guard turnId >= minAllowedTurnId else { return }
        let key = AudioChunkKey(turnId: turnId, seq: seq)
        guard let subtitle = pendingSubtitles.removeValue(forKey: key) else { return }
        let trimmedText = subtitle.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedText.isEmpty else { return }

        guard lastDisplayedClauseKey?.turnId != turnId || lastDisplayedClauseKey?.clauseId != subtitle.clauseId else {
            return
        }

        subtitleFadeTask?.cancel()
        if let existing = currentSubtitle, existing.turnId == turnId {
            previousSubtitle = existing
        } else {
            previousSubtitle = nil
        }

        currentSubtitle = SubtitleLine(turnId: turnId, clauseId: subtitle.clauseId, text: trimmedText)
        lastDisplayedClauseKey = (turnId, subtitle.clauseId)
        isSubtitleVisible = true
    }

    /// Immediately clears queued subtitles and dissolves displayed lines on `audio_clear`.
    /// When `reason == "reset"`, transitions quietly without firing an interruption pulse.
    public func handleAudioClear(newTurnId: Int, reason: String? = nil) {
        if newTurnId > minAllowedTurnId {
            minAllowedTurnId = newTurnId
        }
        pendingSubtitles = pendingSubtitles.filter { $0.key.turnId >= minAllowedTurnId }
        subtitleFadeTask?.cancel()
        lastDisplayedClauseKey = nil
        isSubtitleVisible = false
        if reason != "reset" && reason != "cancel" {
            interruptPulseCount &+= 1
        }

        // Allow a brief fade-out transition before removing text models
        subtitleFadeTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(220))
            guard !Task.isCancelled, let self else { return }
            if !self.isSubtitleVisible {
                self.currentSubtitle = nil
                self.previousSubtitle = nil
            }
        }
    }

    /// Keeps the final spoken line softly visible for a brief dwell window before fading away.
    public func handlePlaybackFinished(turnId: Int, dwellSeconds: Double = 2.2) {
        guard currentSubtitle?.turnId == turnId else { return }
        subtitleFadeTask?.cancel()
        subtitleFadeTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(dwellSeconds))
            guard !Task.isCancelled, let self else { return }
            guard self.duplexState != .speaking else { return }
            self.isSubtitleVisible = false
            try? await Task.sleep(for: .milliseconds(550))
            guard !Task.isCancelled else { return }
            if !self.isSubtitleVisible {
                self.currentSubtitle = nil
                self.previousSubtitle = nil
                self.lastDisplayedClauseKey = nil
            }
        }
    }

    /// Resets per-session turn tracking on WebSocket connect/reconnect/disconnect so
    /// fresh turns starting from `turn_id = 1` are never dropped by a higher
    /// `minAllowedTurnId` raised before reconnect.
    public func resetSessionTurnTracking() {
        minAllowedTurnId = 0
        pendingSubtitles.removeAll()
        lastDisplayedClauseKey = nil
    }

    public func resetLocalConversationState(announce: Bool = true) {
        stopPreview()
        pendingSubtitles.removeAll()
        minAllowedTurnId = 0
        lastDisplayedClauseKey = nil
        subtitleFadeTask?.cancel()
        isSubtitleVisible = false
        currentSubtitle = nil
        previousSubtitle = nil
        duplexState = .idle
        micEnergy = 0
        outputEnergy = 0
        partialUserTranscript = ""
        lastFinalUserTranscript = ""
        activeAssistantTurnId = nil
        activeAssistantReplyText = ""
        clearLastError()
        if announce {
            showEphemeralNotice("已重置对话上下文", symbolName: "arrow.counterclockwise")
        }
    }

    // MARK: - Phase 1 Interactive Visual Preview Simulator

    public func startPreview(_ scenario: PreviewScenario) {
        stopPreview()
        activePreview = scenario
        notifyChromeChanged()

        previewTask = Task { [weak self] in
            guard let self else { return }
            switch scenario {
            case .listening:
                await self.runListeningPreview(durationSeconds: 12.0)
            case .thinking:
                await self.runThinkingPreview(durationSeconds: 10.0)
            case .speaking:
                await self.runSpeakingPreview()
            case .fullConversation:
                await self.runFullConversationPreview()
            }
            if !Task.isCancelled {
                self.activePreview = nil
                self.duplexState = .idle
                self.micEnergy = 0
                self.outputEnergy = 0
                self.notifyChromeChanged()
            }
        }
    }

    public func stopPreview() {
        previewTask?.cancel()
        previewTask = nil
        if activePreview != nil {
            activePreview = nil
            duplexState = .idle
            micEnergy = 0
            outputEnergy = 0
            isSubtitleVisible = false
            currentSubtitle = nil
            previousSubtitle = nil
            lastDisplayedClauseKey = nil
            notifyChromeChanged()
        }
    }

    private func runListeningPreview(durationSeconds: Double) async {
        applyDuplexState(.listening)
        let steps = Int(durationSeconds * 20)
        for i in 0..<steps {
            guard !Task.isCancelled else { return }
            let t = Double(i) * 0.05
            let syllable = max(0.0, sin(t * 5.2) * 0.5 + 0.5)
            let phrase = max(0.15, sin(t * 1.4) * 0.5 + 0.5)
            micEnergy = min(1.0, 0.16 + syllable * phrase * 0.78)
            try? await Task.sleep(for: .milliseconds(50))
        }
    }

    private func runThinkingPreview(durationSeconds: Double) async {
        applyDuplexState(.thinking)
        try? await Task.sleep(for: .seconds(durationSeconds))
    }

    private func runSpeakingPreview() async {
        let turnId = 9001
        minAllowedTurnId = 0
        applyDuplexState(.speaking)
        let clauses = [
            "下午好，我一直在桌面右侧安静陪着你。",
            "平时不会弹出打扰窗口，只在你开口时轻轻呼应。",
            "随时打断我说话也没关系，声音和字幕都会立刻收住。"
        ]
        for (idx, text) in clauses.enumerated() {
            guard !Task.isCancelled else { return }
            let seq = idx + 1
            let subtitle = SubtitleEventPayload(
                turnId: turnId,
                seq: seq,
                clauseId: seq,
                text: text
            )
            registerSubtitle(subtitle)
            notifyAudioChunkStarted(turnId: turnId, seq: seq)
            for step in 0..<48 {
                guard !Task.isCancelled else { return }
                let t = Double(step) * 0.05
                outputEnergy = 0.25 + abs(sin(t * 6.4)) * 0.55
                try? await Task.sleep(for: .milliseconds(50))
            }
        }
        applyDuplexState(.idle)
        handlePlaybackFinished(turnId: turnId, dwellSeconds: 2.0)
        try? await Task.sleep(for: .seconds(2.8))
    }

    private func runFullConversationPreview() async {
        await runListeningPreview(durationSeconds: 3.2)
        guard !Task.isCancelled else { return }
        await runThinkingPreview(durationSeconds: 1.6)
        guard !Task.isCancelled else { return }

        let turnId = 9002
        minAllowedTurnId = 0
        applyDuplexState(.speaking)
        let clauses = [
            "今天上海多云转晴，傍晚风挺舒服的。",
            "如果你待会儿准备出门散步，带件薄外套就够了。"
        ]
        for (idx, text) in clauses.enumerated() {
            guard !Task.isCancelled else { return }
            let seq = idx + 1
            registerSubtitle(
                SubtitleEventPayload(
                    turnId: turnId,
                    seq: seq,
                    clauseId: seq,
                    text: text
                )
            )
            notifyAudioChunkStarted(turnId: turnId, seq: seq)
            for step in 0..<38 {
                guard !Task.isCancelled else { return }
                let t = Double(step) * 0.05
                outputEnergy = 0.22 + abs(sin(t * 6.0)) * 0.58
                try? await Task.sleep(for: .milliseconds(50))
            }
        }

        // Simulate natural user barge-in interruption!
        applyDuplexState(.interrupted)
        handleAudioClear(newTurnId: turnId + 1, reason: "jev_barge_in")
        try? await Task.sleep(for: .milliseconds(320))
        guard !Task.isCancelled else { return }
        await runListeningPreview(durationSeconds: 2.2)
    }

    private func notifyChromeChanged() {
        onChromeStateChanged?()
    }
}
