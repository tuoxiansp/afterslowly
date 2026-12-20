import Foundation
import XCTest
@testable import DuplexVoiceCore

final class CompanionStoreTests: XCTestCase {
    @MainActor
    private func makeIsolatedStore() -> CompanionStore {
        let suiteName = "com.duplexvoice.tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defaults.removePersistentDomain(forName: suiteName)
        return CompanionStore(defaults: defaults)
    }

    func testDecodeV1HealthPayloadAndApplyToStore() throws {
        let json = """
        {
            "ok": true,
            "ready": true,
            "phase": "ready",
            "version": "1",
            "audio": { "in_hz": 16000, "out_hz": 24000 },
            "tts_speed": 1.35,
            "active_sessions": 2,
            "active_tasks": 1,
            "models": {
                "asr": "qwen3-mlx",
                "turn_detector": "qwen-jev-mlx",
                "tts": "qwen3-mlx",
                "agent": "openai-compatible"
            }
        }
        """
        let health = try JSONDecoder().decode(BackendHealthResponse.self, from: Data(json.utf8))
        XCTAssertTrue(health.ok)
        XCTAssertTrue(health.ready)
        XCTAssertEqual(health.phase, .ready)
        XCTAssertEqual(health.version, "1")
        XCTAssertEqual(health.audio, AudioConfigPayload(inHz: 16_000, outHz: 24_000))
        XCTAssertEqual(health.ttsSpeed, 1.35, accuracy: 0.001)
        XCTAssertEqual(health.activeSessions, 2)
        XCTAssertEqual(health.activeTasks, 1)
        XCTAssertEqual(health.models["turn_detector"], "qwen-jev-mlx")
        XCTAssertEqual(health.models["agent"], "openai-compatible")
    }

    @MainActor
    func testApplyHealthResponsePhasesToStore() {
        let store = makeIsolatedStore()

        store.applyHealthResponse(
            BackendHealthResponse(
                ok: true,
                ready: false,
                phase: .loading,
                ttsSpeed: 1.1,
                activeSessions: 0,
                activeTasks: 0,
                models: ["asr": "remote-http", "turn_detector": "remote-http", "tts": "remote-http", "agent": "openai-compatible"]
            )
        )
        XCTAssertEqual(store.backendPhase, .loadingModels)
        XCTAssertEqual(store.models["turn_detector"], "remote-http")
        XCTAssertEqual(store.ttsSpeed, 1.1, accuracy: 0.001)

        store.applyHealthResponse(
            BackendHealthResponse(
                ok: true,
                ready: true,
                phase: .ready,
                ttsSpeed: 1.25,
                activeSessions: 1,
                activeTasks: 2,
                models: ["asr": "remote-http", "turn_detector": "remote-http", "tts": "remote-http", "agent": "openai-compatible"]
            )
        )
        XCTAssertEqual(store.backendPhase, .ready)
        XCTAssertEqual(store.activeSessions, 1)
        XCTAssertEqual(store.reportedActiveTasks, 2)

        store.applyHealthResponse(
            BackendHealthResponse(
                ok: false,
                ready: false,
                phase: .error,
                ttsSpeed: 1.25,
                activeSessions: 0,
                activeTasks: 0,
                models: [:]
            )
        )
        if case .error = store.backendPhase {
            // Expected error phase
        } else {
            XCTFail("Expected .error backend phase, got \(store.backendPhase)")
        }
    }

    @MainActor
    func testDualStandbyModeSwitching() {
        let store = makeIsolatedStore()
        // Default startup mode is always-on full-duplex listening
        XCTAssertEqual(store.standbyMode, .alwaysOn)
        XCTAssertTrue(store.isMicActive)

        // Switch to optional hotkey standby mode (starts muted)
        store.setStandbyMode(.hotkeyStandby, announce: false)
        XCTAssertEqual(store.standbyMode, .hotkeyStandby)
        XCTAssertFalse(store.isMicActive)

        // Wake via hotkey requires backend ready; refuses to pretend-listen when disconnected/loading
        store.backendPhase = .loadingModels
        store.toggleMicrophoneListening()
        XCTAssertFalse(store.isMicActive)
        XCTAssertEqual(store.ephemeralNotice?.text, "模型加载中，请稍候")

        store.backendPhase = .disconnected
        store.toggleMicrophoneListening()
        XCTAssertFalse(store.isMicActive)
        XCTAssertEqual(store.ephemeralNotice?.text, "后端未连接")

        // Wake via hotkey once backend is ready while staying in hotkey standby mode
        store.backendPhase = .ready
        store.toggleMicrophoneListening()
        XCTAssertTrue(store.isMicActive)
        XCTAssertEqual(store.standbyMode, .hotkeyStandby)
        XCTAssertTrue(store.hasCompletedFirstHotkey)

        // Clean binary labels with zero contradictory dual strings
        XCTAssertEqual(StandbyMode.hotkeyStandby.displayTitle, "开机静音 · 按热键开/关麦")
        XCTAssertEqual(StandbyMode.alwaysOn.displayTitle, "开机自动开麦 · 全时聆听")
        XCTAssertEqual(CompanionStore.speedPresets, [0.8, 1.0, 1.2, 1.5, 1.8])

        // Switch back to always-on full-duplex mode
        store.setStandbyMode(.alwaysOn, announce: false)
        XCTAssertEqual(store.standbyMode, .alwaysOn)
        XCTAssertTrue(store.isMicActive)

        // Toggle back to hotkey standby mode mutes mic cleanly
        store.toggleStandbyMode()
        XCTAssertEqual(store.standbyMode, .hotkeyStandby)
        XCTAssertFalse(store.isMicActive)
    }

    @MainActor
    func testAudioSyncedV1SubtitleQueueAndAudioClear() {
        let store = makeIsolatedStore()

        // v1 sends `subtitle` once per clause bound to the first audio chunk `seq` of that clause.
        // Clause 1 plays across seq=1 and seq=2; Clause 2 starts at seq=3.
        store.registerSubtitle(
            SubtitleEventPayload(
                turnId: 1,
                seq: 1,
                clauseId: 1,
                text: "今天天气不错，"
            )
        )
        store.registerSubtitle(
            SubtitleEventPayload(
                turnId: 1,
                seq: 3,
                clauseId: 2,
                text: "适合出去走走。"
            )
        )

        // Before playback begins, nothing should prematurely pop up
        XCTAssertNil(store.currentSubtitle)
        XCTAssertFalse(store.isSubtitleVisible)

        // Chunk 1 starts playing -> Clause 1 appears
        store.notifyAudioChunkStarted(turnId: 1, seq: 1)
        XCTAssertTrue(store.isSubtitleVisible)
        XCTAssertEqual(store.currentSubtitle?.text, "今天天气不错，")
        XCTAssertNil(store.previousSubtitle)

        // Chunk 2 (same clause, no subtitle event) starts playing -> must not shift clause 1 into previousSubtitle
        store.notifyAudioChunkStarted(turnId: 1, seq: 2)
        XCTAssertEqual(store.currentSubtitle?.text, "今天天气不错，")
        XCTAssertNil(store.previousSubtitle)

        // Chunk 3 (clause 2) starts playing -> clause 1 shifts to ghost line, clause 2 is active
        store.notifyAudioChunkStarted(turnId: 1, seq: 3)
        XCTAssertEqual(store.previousSubtitle?.text, "今天天气不错，")
        XCTAssertEqual(store.currentSubtitle?.text, "适合出去走走。")

        // Barge-in audio_clear immediately hides subtitles, pulses interrupt, and rejects stale turn 1 frames
        let pulsesBefore = store.interruptPulseCount
        store.handleAudioClear(newTurnId: 2, reason: "jev_barge_in")
        XCTAssertFalse(store.isSubtitleVisible)
        XCTAssertEqual(store.interruptPulseCount, pulsesBefore + 1)

        store.registerSubtitle(
            SubtitleEventPayload(
                turnId: 1,
                seq: 4,
                clauseId: 3,
                text: "迟到的旧分片"
            )
        )
        store.notifyAudioChunkStarted(turnId: 1, seq: 4)
        XCTAssertFalse(store.isSubtitleVisible)

        // Reset audio_clear clears without firing an interruption pulse
        let pulsesBeforeReset = store.interruptPulseCount
        store.handleAudioClear(newTurnId: 3, reason: "reset")
        XCTAssertEqual(store.interruptPulseCount, pulsesBeforeReset)
    }

    @MainActor
    func testBackgroundTaskLifecycleCapAndAutoDismiss() async throws {
        let store = makeIsolatedStore()
        store.terminalTaskDismissSeconds = 0.08
        XCTAssertTrue(store.activeTasks.isEmpty)

        // Compact truncation respects ~22 char whisper budget
        let longItem = ActiveTaskItem(
            taskID: "long",
            title: "这是一段非常非常长超过二十二个字符的后台任务标题描述",
            status: .running
        )
        XCTAssertEqual(longItem.compactDisplayText.count, 22)
        XCTAssertTrue(longItem.compactDisplayText.hasSuffix("…"))

        let summaryFallback = ActiveTaskItem(taskID: "fb", title: "  ", status: .running, summary: "运行构建脚本")
        XCTAssertEqual(summaryFallback.compactDisplayText, "运行构建脚本")

        // Upsert up to cap (3); 4th task evicts oldest
        let t0 = Date(timeIntervalSince1970: 1000)
        store.applyTaskEvent(TaskEventPayload(taskId: "t1", title: "任务一", status: .running), now: t0)
        store.applyTaskEvent(TaskEventPayload(taskId: "t2", title: "任务二", status: .running), now: t0.addingTimeInterval(1))
        store.applyTaskEvent(TaskEventPayload(taskId: "t3", title: "任务三", status: .needsInput, summary: "等待确认"), now: t0.addingTimeInterval(2))
        XCTAssertEqual(store.activeTasks.count, 3)

        store.applyTaskEvent(TaskEventPayload(taskId: "t4", title: "任务四", status: .running), now: t0.addingTimeInterval(3))
        XCTAssertEqual(store.activeTasks.count, 3)
        XCTAssertFalse(store.activeTasks.contains(where: { $0.taskID == "t1" }))
        XCTAssertTrue(store.activeTasks.contains(where: { $0.taskID == "t4" }))

        // Updating an existing task preserves its slot and updates status cleanly
        store.applyTaskEvent(TaskEventPayload(taskId: "t3", title: "任务三", status: .done, summary: "已完成"), now: t0.addingTimeInterval(4))
        XCTAssertEqual(store.activeTasks.first(where: { $0.taskID == "t3" })?.status, .done)

        // Terminal task auto-dismisses cleanly after dwell window
        try await Task.sleep(for: .milliseconds(160))
        XCTAssertFalse(store.activeTasks.contains(where: { $0.taskID == "t3" }))
        XCTAssertEqual(store.activeTasks.count, 2)

        // Reviving a terminal task before auto-dismiss cancels dismissal
        store.applyTaskEvent(TaskEventPayload(taskId: "t2", title: "任务二", status: .failed, summary: "重试中"), now: t0.addingTimeInterval(5))
        try await Task.sleep(for: .milliseconds(25))
        store.applyTaskEvent(TaskEventPayload(taskId: "t2", title: "任务二", status: .running), now: t0.addingTimeInterval(6))
        try await Task.sleep(for: .milliseconds(140))
        XCTAssertEqual(store.activeTasks.first(where: { $0.taskID == "t2" })?.status, .running)

        // Finishing all remaining tasks leaves zero permanent clutter
        store.applyTaskEvent(TaskEventPayload(taskId: "t2", title: "任务二", status: .cancelled), now: t0.addingTimeInterval(7))
        store.applyTaskEvent(TaskEventPayload(taskId: "t4", title: "任务四", status: .done), now: t0.addingTimeInterval(8))
        try await Task.sleep(for: .milliseconds(160))
        XCTAssertTrue(store.activeTasks.isEmpty)
    }

    func testSpeedClamping() {
        XCTAssertEqual(CompanionStore.clampSpeed(0.2), 0.6)
        XCTAssertEqual(CompanionStore.clampSpeed(3.5), 2.0)
        XCTAssertEqual(CompanionStore.clampSpeed(1.25), 1.25)
        XCTAssertEqual(CompanionStore.clampSpeed(.nan), 1.0)
    }

    func testAppEndpointConfigParsingAndLoopbackDetection() {
        let lan = AppEndpointConfig.parse("http://192.168.1.100:8765")
        XCTAssertEqual(lan, AppEndpointConfig(host: "192.168.1.100", port: 8765, scheme: "http"))
        XCTAssertEqual(lan?.isLoopback, false)
        XCTAssertEqual(lan?.isRemote, true)
        XCTAssertEqual(lan?.webSocketURL.absoluteString, "ws://192.168.1.100:8765/ws/duplex")
        XCTAssertEqual(lan?.healthURL.absoluteString, "http://192.168.1.100:8765/health")

        // Bare host & ws:// / wss:// normalization
        XCTAssertEqual(AppEndpointConfig.parse("192.168.1.100"), lan)
        XCTAssertEqual(AppEndpointConfig.parse("ws://192.168.1.100:8765/ws/duplex"), lan)
        let secure = AppEndpointConfig.parse("wss://voice.example.com")
        XCTAssertEqual(secure?.scheme, "https")
        XCTAssertEqual(secure?.port, 443)
        XCTAssertEqual(secure?.webSocketURL.absoluteString, "wss://voice.example.com:443/ws/duplex")
        XCTAssertEqual(secure?.isRemote, true)

        // Loopback detection
        XCTAssertTrue(AppEndpointConfig(host: "127.0.0.1", port: 8765).isLoopback)
        XCTAssertTrue(AppEndpointConfig(host: "127.0.1.1", port: 8765).isLoopback)
        XCTAssertTrue(AppEndpointConfig(host: "localhost", port: 8765).isLoopback)
        XCTAssertTrue(AppEndpointConfig.parse("http://[::1]:8765")?.isLoopback == true)
        XCTAssertFalse(AppEndpointConfig(host: "127.example.com", port: 8765).isLoopback)

        // Invalid inputs rejected
        XCTAssertNil(AppEndpointConfig.parse(""))
        XCTAssertNil(AppEndpointConfig.parse("ftp://192.168.1.100:8765"))
        XCTAssertNil(AppEndpointConfig.parse("http://192.168.1.100:99999"))
        XCTAssertNil(AppEndpointConfig.parse("not a valid url"))
    }

    @MainActor
    func testEndpointResolutionPrecedenceAndPersistence() {
        let suiteName = "com.duplexvoice.endpoint.tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defaults.removePersistentDomain(forName: suiteName)

        // Default local when nothing configured
        let store1 = CompanionStore(defaults: defaults, environment: [:])
        XCTAssertEqual(store1.serverEndpoint, .defaultLocal)

        // Persisting remote endpoint in store survives reload
        let remote = AppEndpointConfig(host: "192.168.1.100", port: 8765)
        store1.serverEndpoint = remote
        let store2 = CompanionStore(defaults: defaults, environment: [:])
        XCTAssertEqual(store2.serverEndpoint, remote)

        // DUPLEX_SERVER_URL overrides UserDefaults without erasing saved value
        let envOverride = AppEndpointConfig.resolve(
            defaults: defaults,
            environment: ["DUPLEX_SERVER_URL": "http://10.0.0.5:9000"]
        )
        XCTAssertEqual(envOverride, AppEndpointConfig(host: "10.0.0.5", port: 9000))
        XCTAssertEqual(defaults.string(forKey: AppEndpointConfig.defaultServerURLDefaultsKey), "http://192.168.1.100:8765")
    }

    @MainActor
    func testMicListeningIntentPersistsAcrossRestartsAndSurvivesPermissionDenial() {
        let suiteName = "com.duplexvoice.micintent.tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defaults.removePersistentDomain(forName: suiteName)

        // 1. Default always-on mode starts listening on cold launch and survives transient permission denial
        let store1 = CompanionStore(defaults: defaults, environment: [:])
        store1.backendPhase = .ready
        XCTAssertEqual(store1.standbyMode, .alwaysOn)
        XCTAssertTrue(store1.isMicActive)
        XCTAssertTrue(store1.shouldAutoRestoreListening)

        // 2. Transient mic permission denial in-session does NOT erase listening intent
        store1.handleMicrophonePermissionDenied()
        XCTAssertTrue(store1.isMicrophonePermissionDenied)
        XCTAssertFalse(store1.isMicActive)
        XCTAssertFalse(store1.userExplicitlyMuted)
        XCTAssertTrue(store1.shouldAutoRestoreListening)

        // Cold relaunch in default alwaysOn auto-restores listening
        let relaunchedAlwaysOn = CompanionStore(defaults: defaults, environment: [:])
        XCTAssertEqual(relaunchedAlwaysOn.standbyMode, .alwaysOn)
        XCTAssertTrue(relaunchedAlwaysOn.isMicActive)
        XCTAssertTrue(relaunchedAlwaysOn.shouldAutoRestoreListening)

        // Explicit mute in always-on persists across cold launches
        relaunchedAlwaysOn.toggleMicrophoneListening()
        XCTAssertFalse(relaunchedAlwaysOn.isMicActive)
        XCTAssertTrue(relaunchedAlwaysOn.userExplicitlyMuted)
        XCTAssertFalse(relaunchedAlwaysOn.shouldAutoRestoreListening)

        let relaunchedAfterExplicitMute = CompanionStore(defaults: defaults, environment: [:])
        XCTAssertEqual(relaunchedAfterExplicitMute.standbyMode, .alwaysOn)
        XCTAssertFalse(relaunchedAfterExplicitMute.isMicActive)
        XCTAssertTrue(relaunchedAfterExplicitMute.userExplicitlyMuted)
        XCTAssertFalse(relaunchedAfterExplicitMute.shouldAutoRestoreListening)

        // 3. Optional hotkey standby: starts muted on cold launch, wakes via hotkey once ready,
        //    and starts muted again on next cold launch ("开机静音 · 按热键开/关麦")
        relaunchedAfterExplicitMute.setStandbyMode(.hotkeyStandby, announce: false)
        relaunchedAfterExplicitMute.backendPhase = .ready
        XCTAssertFalse(relaunchedAfterExplicitMute.isMicActive)
        XCTAssertFalse(relaunchedAfterExplicitMute.shouldAutoRestoreListening)

        relaunchedAfterExplicitMute.toggleMicrophoneListening()
        XCTAssertTrue(relaunchedAfterExplicitMute.isMicActive)
        XCTAssertTrue(relaunchedAfterExplicitMute.shouldAutoRestoreListening)

        let relaunchedHotkey = CompanionStore(defaults: defaults, environment: [:])
        XCTAssertEqual(relaunchedHotkey.standbyMode, .hotkeyStandby)
        XCTAssertFalse(relaunchedHotkey.isMicActive)
        XCTAssertFalse(relaunchedHotkey.shouldAutoRestoreListening)
    }

    @MainActor
    func testAdditiveHealthDiagnosticsLoadingProgressAndPersistentError() throws {
        let store = makeIsolatedStore()

        // Loading stage + partial model_status
        let loadingJSON = """
        {
            "ok": true,
            "ready": false,
            "phase": "loading",
            "version": "1",
            "audio": { "in_hz": 16000, "out_hz": 24000 },
            "tts_speed": 1.2,
            "active_sessions": 0,
            "active_tasks": 0,
            "models": { "asr": "qwen3-mlx", "turn_detector": "unloaded", "tts": "unloaded", "agent": "unloaded" },
            "loading_stage": "asr",
            "model_status": { "asr": "loading", "turn_detector": "unloaded", "tts": "unloaded", "agent": "unloaded" },
            "model_errors": {}
        }
        """
        let loadingHealth = try JSONDecoder().decode(BackendHealthResponse.self, from: Data(loadingJSON.utf8))
        XCTAssertEqual(loadingHealth.loadingStage, "asr")
        XCTAssertEqual(loadingHealth.modelStatus?["asr"], "loading")
        store.applyHealthResponse(loadingHealth)
        XCTAssertEqual(store.backendPhase, .loadingModels)
        XCTAssertEqual(store.loadingProgressText, "加载语音模型 · ASR (1/3)…")

        // Stage progression to turn_detector / tts / agent
        store.applyHealthResponse(
            BackendHealthResponse(
                ok: true, ready: false, phase: .loading,
                loadingStage: "turn_detector",
                modelStatus: ["asr": "ready", "turn_detector": "loading", "tts": "unloaded", "agent": "unloaded"]
            )
        )
        XCTAssertEqual(store.loadingProgressText, "加载语音模型 · 停顿检测 (2/3)…")

        store.applyHealthResponse(
            BackendHealthResponse(
                ok: true, ready: false, phase: .loading,
                loadingStage: "tts",
                modelStatus: ["asr": "ready", "turn_detector": "ready", "tts": "loading", "agent": "unloaded"]
            )
        )
        XCTAssertEqual(store.loadingProgressText, "加载语音模型 · TTS (3/3)…")

        // Error phase with per-slot model_errors and top-level error
        let errorJSON = """
        {
            "ok": false,
            "ready": false,
            "phase": "error",
            "version": "1",
            "audio": { "in_hz": 16000, "out_hz": 24000 },
            "tts_speed": 1.2,
            "active_sessions": 0,
            "active_tasks": 0,
            "models": { "asr": "qwen3-mlx", "turn_detector": "qwen-jev-mlx", "tts": "qwen3-mlx", "agent": "openai-compatible" },
            "error": "OPENAI_API_KEY not set",
            "loading_stage": "agent",
            "model_status": { "asr": "ready", "turn_detector": "ready", "tts": "ready", "agent": "error" },
            "model_errors": { "agent": "Missing OPENAI_API_KEY" }
        }
        """
        let errHealth = try JSONDecoder().decode(BackendHealthResponse.self, from: Data(errorJSON.utf8))
        store.applyHealthResponse(errHealth)
        XCTAssertEqual(store.backendPhase, .error("OPENAI_API_KEY not set"))
        XCTAssertEqual(store.modelStatus["asr"], "ready")
        XCTAssertEqual(store.modelStatus["agent"], "error")
        XCTAssertEqual(store.modelErrors["agent"], "Missing OPENAI_API_KEY")
        XCTAssertEqual(store.displayLastError, "OPENAI_API_KEY not set")

        // Recovery to .ready clears backend startup error
        store.applyHealthResponse(
            BackendHealthResponse(
                ok: true, ready: true, phase: .ready,
                modelStatus: ["asr": "ready", "turn_detector": "ready", "tts": "ready", "agent": "ready"]
            )
        )
        XCTAssertEqual(store.backendPhase, .ready)
        XCTAssertNil(store.loadingProgressText)
        XCTAssertNil(store.displayLastError)

        // Recoverable runtime error persists across periodic healthy /health polls until explicitly cleared
        store.applyServerError(code: "AGENT_STREAM_ERROR", message: "HTTP 401 Invalid API key", recoverable: true, nowUptime: 100)
        XCTAssertEqual(store.displayLastError, "HTTP 401 Invalid API key")
        store.applyHealthResponse(BackendHealthResponse(ok: true, ready: true, phase: .ready))
        XCTAssertEqual(store.displayLastError, "HTTP 401 Invalid API key")

        store.clearLastError()
        XCTAssertNil(store.displayLastError)
    }

    @MainActor
    func testFirstLaunchPromptPersistsCompletionAndPreferencesPersist() {
        let suiteName = "com.duplexvoice.firstlaunch.tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defaults.removePersistentDomain(forName: suiteName)

        let store = CompanionStore(defaults: defaults, environment: [:])
        XCTAssertFalse(store.hasCompletedFirstHotkey)
        // Default always-on mode is already listening, so it does not prompt to press ⌥Space
        store.backendPhase = .ready
        XCTAssertTrue(store.isMicActive)
        XCTAssertFalse(store.shouldShowFirstLaunchReadyPrompt)

        // In hotkey standby mode (muted), show whisper-light first-launch prompt until first hotkey press
        store.setStandbyMode(.hotkeyStandby, announce: false)
        XCTAssertTrue(store.shouldShowFirstLaunchReadyPrompt)
        XCTAssertEqual(store.firstLaunchReadyPromptText, "After Slowly 已就绪 · 按 ⌥Space 开口")

        // Pressing ⌥Space once marks first hotkey completed forever
        store.toggleMicrophoneListening()
        XCTAssertTrue(store.hasCompletedFirstHotkey)
        XCTAssertTrue(defaults.bool(forKey: "afterslowly.hasCompletedFirstHotkey"))
        XCTAssertFalse(store.shouldShowFirstLaunchReadyPrompt)

        // Headphone mode & hotkey preset persist across relaunch
        store.headphoneModeEnabled = true
        store.toggleHotkeyPreset = .controlOptionSpace

        let relaunched = CompanionStore(defaults: defaults, environment: [:])
        relaunched.backendPhase = .ready
        XCTAssertTrue(relaunched.hasCompletedFirstHotkey)
        XCTAssertFalse(relaunched.shouldShowFirstLaunchReadyPrompt)
        XCTAssertTrue(relaunched.headphoneModeEnabled)
        XCTAssertEqual(relaunched.toggleHotkeyPreset, .controlOptionSpace)
    }

    @MainActor
    func testSilentStateReasonEmitsWhisperAndEmptyTranscriptStaysSilent() {
        let store = makeIsolatedStore()
        store.applyDuplexState(.idle, reason: "empty_transcript")
        XCTAssertNil(store.ephemeralNotice)

        store.applyDuplexState(.idle, reason: "silent")
        XCTAssertEqual(store.ephemeralNotice?.text, "已保持静默")

        store.applyDuplexState(.idle, reason: "empty_transcript")
        XCTAssertEqual(store.ephemeralNotice?.text, "已保持静默")
    }
}
