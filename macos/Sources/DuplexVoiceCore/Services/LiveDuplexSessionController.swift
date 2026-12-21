import Foundation
import os

// MARK: - WebSocket Transport Abstraction

/// WebSocket frame payload sent or received over `/ws/duplex`.
public enum DuplexWebSocketMessage: Equatable, Sendable {
    case text(String)
    case binary(Data)
}

/// Abstract bidirectional WebSocket connection for production (`URLSessionWebSocketTask`) and tests.
public protocol DuplexWebSocketConnection: AnyObject, Sendable {
    func open() async throws
    func send(_ message: DuplexWebSocketMessage) async throws
    func sendPing() async throws
    func receive() async throws -> DuplexWebSocketMessage
    func close()
}

/// Factory creating fresh WebSocket connections (one per connect / reconnect attempt).
public protocol DuplexWebSocketTransportFactory: Sendable {
    func makeConnection(url: URL) -> DuplexWebSocketConnection
}

/// Production `URLSessionWebSocketTask` connection with clean handshake detection and zero retain leaks.
public final class URLSessionDuplexWebSocketConnection: DuplexWebSocketConnection, @unchecked Sendable {
    private final class OpenDelegate: NSObject, URLSessionWebSocketDelegate, @unchecked Sendable {
        private let lock = OSAllocatedUnfairLock<CheckedContinuation<Void, Error>?>(initialState: nil)
        private let stateLock = OSAllocatedUnfairLock<Result<Void, Error>?>(initialState: nil)

        func waitForOpen() async throws {
            if let existing = stateLock.withLock({ $0 }) {
                try existing.get()
                return
            }
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                let resolved: Result<Void, Error>? = stateLock.withLock { result in
                    if let result {
                        return result
                    }
                    lock.withLock { $0 = continuation }
                    return nil
                }
                if let resolved {
                    continuation.resume(with: resolved)
                }
            }
        }

        func resolve(_ result: Result<Void, Error>) {
            let continuation: CheckedContinuation<Void, Error>? = stateLock.withLock { existing in
                guard existing == nil else { return nil }
                existing = result
                return lock.withLock { cont in
                    let c = cont
                    cont = nil
                    return c
                }
            }
            continuation?.resume(with: result)
        }

        func urlSession(
            _ session: URLSession,
            webSocketTask: URLSessionWebSocketTask,
            didOpenWithProtocol protocol: String?
        ) {
            resolve(.success(()))
        }

        func urlSession(
            _ session: URLSession,
            webSocketTask: URLSessionWebSocketTask,
            didCloseWith closeCode: URLSessionWebSocketTask.CloseCode,
            reason: Data?
        ) {
            resolve(.failure(URLError(.networkConnectionLost)))
        }

        func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
            resolve(.failure(error ?? URLError(.networkConnectionLost)))
        }
    }

    private let url: URL
    private let delegate = OpenDelegate()
    private let lock = OSAllocatedUnfairLock<(session: URLSession?, task: URLSessionWebSocketTask?, closed: Bool)>(
        initialState: (nil, nil, false)
    )

    public init(url: URL) {
        self.url = url
    }

    public func open() async throws {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.waitsForConnectivity = false
        cfg.timeoutIntervalForRequest = 10.0

        let session = URLSession(configuration: cfg, delegate: delegate, delegateQueue: nil)
        let wsTask = session.webSocketTask(with: url)
        wsTask.maximumMessageSize = 8 * 1024 * 1024

        let alreadyClosed: Bool = lock.withLock { state in
            if state.closed {
                return true
            }
            state.session = session
            state.task = wsTask
            return false
        }

        if alreadyClosed {
            session.invalidateAndCancel()
            throw CancellationError()
        }

        wsTask.resume()
        try await delegate.waitForOpen()
    }

    public func send(_ message: DuplexWebSocketMessage) async throws {
        guard let wsTask = lock.withLock({ $0.task }) else {
            throw URLError(.networkConnectionLost)
        }
        switch message {
        case .text(let string):
            try await wsTask.send(.string(string))
        case .binary(let data):
            try await wsTask.send(.data(data))
        }
    }

    public func sendPing() async throws {
        guard let wsTask = lock.withLock({ $0.task }) else {
            throw URLError(.networkConnectionLost)
        }
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            wsTask.sendPing { error in
                if let error {
                    continuation.resume(throwing: error)
                } else {
                    continuation.resume(returning: ())
                }
            }
        }
    }

    public func receive() async throws -> DuplexWebSocketMessage {
        guard let wsTask = lock.withLock({ $0.task }) else {
            throw URLError(.networkConnectionLost)
        }
        let msg = try await wsTask.receive()
        switch msg {
        case .string(let text):
            return .text(text)
        case .data(let data):
            return .binary(data)
        @unknown default:
            return .binary(Data())
        }
    }

    public func close() {
        let (session, wsTask): (URLSession?, URLSessionWebSocketTask?) = lock.withLock { state in
            state.closed = true
            let pair = (state.session, state.task)
            state.session = nil
            state.task = nil
            return pair
        }
        delegate.resolve(.failure(CancellationError()))
        wsTask?.cancel(with: .goingAway, reason: nil)
        session?.invalidateAndCancel()
    }
}

public struct URLSessionDuplexWebSocketFactory: DuplexWebSocketTransportFactory {
    public init() {}

    public func makeConnection(url: URL) -> DuplexWebSocketConnection {
        URLSessionDuplexWebSocketConnection(url: url)
    }
}

// MARK: - Live Full-Duplex Session Controller

/// Native macOS full-duplex session controller wiring `AVAudioEngine`
/// and `URLSessionWebSocketTask` (Wire Contract v1 `/ws/duplex`) into `CompanionStore`.
@MainActor
public final class LiveDuplexSessionController: DuplexSessionControlling {
    public private(set) var isConnected: Bool = false
    public private(set) var isCapturingAudio: Bool = false
    public private(set) var isSessionReady: Bool = false
    public private(set) var activeSessionID: String?
    public private(set) var lastPongTimestamp: Double?
    public private(set) var consecutiveReconnectAttempts: Int = 0
    public private(set) var consecutiveBackendLoadFailures: Int = 0

    /// True when the server announced a planned self-restart (`state.reason == "restarting"`)
    /// and the expiry window has not yet elapsed.
    public var isAwaitingPlannedRestart: Bool {
        guard let started = plannedRestartStartedUptime else { return false }
        return (ProcessInfo.processInfo.systemUptime - started) < plannedRestartTimeoutSeconds
    }

    /// Invoked whenever the server signals a planned self-restart (`state.reason == "restarting"`),
    /// allowing `BackendProcessManager` to enter an external-restart grace window without spawning
    /// a duplicate local backend process.
    public var onPlannedRestartStarted: (() -> Void)?

    public var hasActivePlayback: Bool {
        playbackTracker.hasActivePlayback
    }

    public var microphoneAuthorizationStatus: MicrophoneAuthorizationStatus {
        audioEngine.microphoneAuthorizationStatus
    }

    private let store: CompanionStore
    private let audioEngine: DuplexAudioEngineControlling
    private let transportFactory: DuplexWebSocketTransportFactory
    private let pingIntervalSeconds: Double
    private let maxBackoffSeconds: Double
    private let stableConnectionResetSeconds: Double
    private let backendLoadFailedBackoffSeconds: [Double]
    private let disconnectNoticeCooldownSeconds: Double
    private let micStartRetryDelaySeconds: Double
    private let micStartMaxAttempts: Int
    private let plannedRestartTimeoutSeconds: Double
    private let plannedRestartFastReconnectDelaySeconds: Double
    private let plannedRestartFastReconnectAttempts: Int

    private var endpoint: AppEndpointConfig?
    private var shouldStayConnected: Bool = false
    private var desiredMicActive: Bool = false
    private var sawBackendLoadFailedOnCurrentConnection: Bool = false
    private var currentConnectionBecameReady: Bool = false
    private var currentConnectionOpenedUptime: TimeInterval = 0
    private var lastDisconnectNoticeUptime: TimeInterval = -.infinity
    private var plannedRestartStartedUptime: TimeInterval?

    private var playbackTracker = DuplexTurnPlaybackTracker()
    private var activeConnection: DuplexWebSocketConnection?
    private var connectionLoopTask: Task<Void, Never>?
    private var pingTask: Task<Void, Never>?
    private var micPermissionTask: Task<Void, Never>?
    private var micRecoveryTask: Task<Void, Never>?
    private var micActivationGeneration: UInt64 = 0

    private struct SendPipelineState: @unchecked Sendable {
        var continuation: AsyncStream<DuplexWebSocketMessage>.Continuation?
        var queuedMicFrames: Int = 0
        var desiredMicActive: Bool = false
        var canSendMicAudio: Bool = false
        var wantsFullRateEnergyUpdates: Bool = false
        var wantsIdleAmbientEnergyUpdates: Bool = false
        var lastDispatchedIdleEnergy: Double = 0
        var lastEnergyDispatchUptime: TimeInterval = 0
    }

    private let sendStateLock = OSAllocatedUnfairLock(initialState: SendPipelineState())
    private var sendWriterTask: Task<Void, Never>?
    private let maxQueuedMicFrames: Int = 12

    public init(
        store: CompanionStore,
        audioEngine: DuplexAudioEngineControlling? = nil,
        transportFactory: DuplexWebSocketTransportFactory = URLSessionDuplexWebSocketFactory(),
        pingIntervalSeconds: Double = 20.0,
        maxBackoffSeconds: Double = 5.0,
        stableConnectionResetSeconds: Double = 5.0,
        backendLoadFailedBackoffSeconds: [Double] = [5.0, 15.0, 30.0],
        disconnectNoticeCooldownSeconds: Double = 10.0,
        micStartRetryDelaySeconds: Double = 0.2,
        micStartMaxAttempts: Int = 3,
        plannedRestartTimeoutSeconds: Double = 30.0,
        plannedRestartFastReconnectDelaySeconds: Double = 0.35,
        plannedRestartFastReconnectAttempts: Int = 8
    ) {
        self.store = store
        self.audioEngine = audioEngine ?? AVDuplexAudioEngine()
        self.transportFactory = transportFactory
        self.pingIntervalSeconds = pingIntervalSeconds
        self.maxBackoffSeconds = maxBackoffSeconds
        self.stableConnectionResetSeconds = max(0.0, stableConnectionResetSeconds)
        self.backendLoadFailedBackoffSeconds = backendLoadFailedBackoffSeconds.isEmpty
            ? [5.0, 15.0, 30.0]
            : backendLoadFailedBackoffSeconds
        self.disconnectNoticeCooldownSeconds = max(0.0, disconnectNoticeCooldownSeconds)
        self.micStartRetryDelaySeconds = max(0.0, micStartRetryDelaySeconds)
        self.micStartMaxAttempts = max(1, micStartMaxAttempts)
        self.plannedRestartTimeoutSeconds = max(0.0, plannedRestartTimeoutSeconds)
        self.plannedRestartFastReconnectDelaySeconds = max(0.0, plannedRestartFastReconnectDelaySeconds)
        self.plannedRestartFastReconnectAttempts = max(0, plannedRestartFastReconnectAttempts)

        self.audioEngine.headphoneModeEnabled = store.headphoneModeEnabled
        wireAudioEngineCallbacks()
    }

    // MARK: - DuplexSessionControlling

    public func connect(to endpoint: AppEndpointConfig) {
        let hadActiveConnection = (activeConnection != nil || isConnected)
        if let previousEndpoint = self.endpoint, previousEndpoint != endpoint {
            clearPlannedRestart()
        }
        self.endpoint = endpoint
        shouldStayConnected = true

        connectionLoopTask?.cancel()
        if hadActiveConnection {
            teardownActiveConnection()
            handleWebSocketClosed(wasUnexpected: false)
        }
        consecutiveReconnectAttempts = 0
        consecutiveBackendLoadFailures = 0

        connectionLoopTask = Task { @MainActor [weak self] in
            await self?.runConnectionLoop(endpoint: endpoint)
        }
    }

    public func disconnect() {
        shouldStayConnected = false
        clearPlannedRestart()
        connectionLoopTask?.cancel()
        connectionLoopTask = nil
        micActivationGeneration &+= 1
        micPermissionTask?.cancel()
        micPermissionTask = nil
        micRecoveryTask?.cancel()
        micRecoveryTask = nil

        teardownActiveConnection()

        let gen = playbackTracker.clearPlayback(newMinTurnId: 0, forceResetMin: true)
        audioEngine.clearPlayback(generation: gen)
        audioEngine.stopAll()
        store.resetSessionTurnTracking()
        store.clearActiveTasks()

        desiredMicActive = false
        isCapturingAudio = false
        isConnected = false
        isSessionReady = false
        activeSessionID = nil
        syncSendPipelineGate()
        store.isWebSocketConnected = false
        store.micEnergy = 0
        store.outputEnergy = 0
    }

    public func setMicrophoneActive(_ active: Bool) {
        desiredMicActive = active
        syncSendPipelineGate()

        if !active {
            micActivationGeneration &+= 1
            micPermissionTask?.cancel()
            micPermissionTask = nil
            micRecoveryTask?.cancel()
            micRecoveryTask = nil
            isCapturingAudio = false
            audioEngine.stopMicCapture()
            store.micEnergy = 0
            store.syncMicActiveFromSession(false)
            return
        }

        // Already actively capturing: keep store & send pipeline gate aligned without restarting CoreAudio.
        if isCapturingAudio && audioEngine.isMicCapturing {
            store.isMicrophonePermissionDenied = false
            store.syncMicActiveFromSession(true)
            syncSendPipelineGate()
            return
        }

        // Preserve an in-flight permission/startup task (e.g., user still clicking Allow on TCC dialog)
        // so reconnects or v1 `session` events never cancel and drop the pending approval.
        if micPermissionTask != nil {
            return
        }

        micRecoveryTask?.cancel()
        micRecoveryTask = nil

        micActivationGeneration &+= 1
        let token = micActivationGeneration
        micPermissionTask = Task { @MainActor [weak self] in
            guard let self else { return }
            defer {
                if self.micActivationGeneration == token {
                    self.micPermissionTask = nil
                }
            }

            let granted = await self.audioEngine.requestMicrophonePermission()
            guard !Task.isCancelled, self.micActivationGeneration == token, self.desiredMicActive else {
                return
            }

            guard granted else {
                self.desiredMicActive = false
                self.isCapturingAudio = false
                self.audioEngine.stopMicCapture()
                self.syncSendPipelineGate()
                self.store.handleMicrophonePermissionDenied()
                return
            }

            self.store.isMicrophonePermissionDenied = false
            self.store.syncMicActiveFromSession(true)
            await self.startMicCaptureWithRetries(token: token)
        }
    }

    public func reconcileMicrophoneState(allowPermissionPrompt: Bool) {
        let authStatus = audioEngine.microphoneAuthorizationStatus

        // Clear stale permission-denied UI as soon as macOS reports authorized.
        if authStatus == .authorized && store.isMicrophonePermissionDenied {
            store.isMicrophonePermissionDenied = false
        }

        guard store.shouldAutoRestoreListening else {
            return
        }

        switch authStatus {
        case .authorized:
            if !desiredMicActive || !isCapturingAudio || !audioEngine.isMicCapturing || !store.isMicActive {
                setMicrophoneActive(true)
            } else {
                syncSendPipelineGate()
            }

        case .notDetermined:
            if allowPermissionPrompt && micPermissionTask == nil {
                setMicrophoneActive(true)
            }

        case .denied:
            if !store.isMicrophonePermissionDenied {
                desiredMicActive = false
                isCapturingAudio = false
                audioEngine.stopMicCapture()
                syncSendPipelineGate()
                store.handleMicrophonePermissionDenied()
            }
        }
    }

    private func startMicCaptureWithRetries(token: UInt64) async {
        let attempts = max(1, micStartMaxAttempts)
        var lastError: Error?

        for attempt in 0..<attempts {
            guard !Task.isCancelled, micActivationGeneration == token, desiredMicActive else {
                return
            }
            do {
                try audioEngine.startMicCapture()
                isCapturingAudio = true
                store.isMicrophonePermissionDenied = false
                store.syncMicActiveFromSession(true)
                syncSendPipelineGate()
                return
            } catch {
                lastError = error
                isCapturingAudio = false
                syncSendPipelineGate()
                if attempt + 1 < attempts && micStartRetryDelaySeconds > 0 {
                    let delay = micStartRetryDelaySeconds * Double(attempt + 1)
                    try? await Task.sleep(for: .seconds(delay))
                }
            }
        }

        guard !Task.isCancelled, micActivationGeneration == token, desiredMicActive else {
            return
        }
        isCapturingAudio = false
        syncSendPipelineGate()
        if let lastError {
            store.showEphemeralNotice(
                "音频输入启动失败：\(lastError.localizedDescription)",
                symbolName: "exclamationmark.triangle",
                durationSeconds: 3.5
            )
        }
    }

    private func scheduleMicCaptureRecovery() {
        micRecoveryTask?.cancel()
        let delay = max(0.05, micStartRetryDelaySeconds * 2.0)
        micRecoveryTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: .seconds(delay))
            guard !Task.isCancelled, let self else { return }
            self.micRecoveryTask = nil
            self.reconcileMicrophoneState(allowPermissionPrompt: false)
        }
    }

    public func updateTTSSpeed(_ speed: Double) {
        let clamped = CompanionStore.clampSpeed(speed)
        enqueueControlMessage(.config(ttsSpeed: clamped))
    }

    public func resetConversation() {
        let nextMin = max(playbackTracker.currentTurnId + 1, playbackTracker.minAllowedTurnId)
        let gen = playbackTracker.clearPlayback(newMinTurnId: nextMin)
        audioEngine.clearPlayback(generation: gen)
        store.outputEnergy = 0
        enqueueControlMessage(.reset(resetHistory: true))
    }

    /// Immediately stops local audio playback (bumping playback generation) and sends v1 `{"type":"cancel"}`
    /// so the server stops thinking/speaking WITHOUT clearing conversation history.
    public func cancelCurrentTurn() {
        let nextMin: Int? = playbackTracker.currentTurnId > 0
            ? max(playbackTracker.currentTurnId + 1, playbackTracker.minAllowedTurnId)
            : nil
        let gen = playbackTracker.clearPlayback(newMinTurnId: nextMin)
        audioEngine.clearPlayback(generation: gen)
        store.outputEnergy = 0
        enqueueControlMessage(.cancel)
    }

    public func setHeadphoneMode(_ enabled: Bool) {
        audioEngine.headphoneModeEnabled = enabled
        if enabled {
            store.hardwareAECUnavailable = false
        }
    }

    public func sendText(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        enqueueControlMessage(.text(trimmed))
    }

    @discardableResult
    public func setSystemAECEnabled(_ enabled: Bool) async -> SystemAudioEchoCanceller.Status {
        guard let avEngine = audioEngine as? AVDuplexAudioEngine else {
            return .disabled
        }
        return await avEngine.systemEchoCanceller.setEnabled(enabled)
    }

    // MARK: - Audio Engine Wiring

    private func wireAudioEngineCallbacks() {
        audioEngine.onMicPCMFrame = Self.makeMicFrameHandler(controller: self)

        audioEngine.onChunkPlaybackStarted = { [weak self] turnId, seq, generation, chunkEnergy in
            guard let self, generation == self.playbackTracker.generation else { return }
            self.store.notifyAudioChunkStarted(turnId: turnId, seq: seq)
            self.store.updateLocalOutputEnergy(max(0.14, chunkEnergy))
        }

        audioEngine.onChunkPlaybackFinished = { [weak self] turnId, seq, generation in
            self?.handleChunkPlaybackFinished(turnId: turnId, seq: seq, generation: generation)
        }

        audioEngine.onAudioEngineError = { [weak self] message in
            self?.store.showEphemeralNotice(message, symbolName: "exclamationmark.triangle", durationSeconds: 3.5)
        }

        audioEngine.onMicCaptureStateChanged = { [weak self] capturing in
            guard let self else { return }
            self.isCapturingAudio = capturing
            self.syncSendPipelineGate()
            if !capturing && self.desiredMicActive && self.micPermissionTask == nil {
                self.scheduleMicCaptureRecovery()
            }
        }

        audioEngine.onHardwareAECStatusChanged = { [weak self] unavailable in
            guard let self else { return }
            self.store.hardwareAECUnavailable = unavailable && !self.store.headphoneModeEnabled
        }
    }

    nonisolated internal static func makeMicFrameHandler(
        controller: LiveDuplexSessionController
    ) -> @Sendable (Data, Double) -> Void {
        let stateLock = controller.sendStateLock
        let maxQueued = controller.maxQueuedMicFrames
        return { [weak controller] pcmData, normalizedEnergy in
            let now = ProcessInfo.processInfo.systemUptime
            let (continuation, shouldNotifyEnergy): (AsyncStream<DuplexWebSocketMessage>.Continuation?, Bool) = stateLock.withLock { state in
                guard state.desiredMicActive else { return (nil, false) }
                var sendCont: AsyncStream<DuplexWebSocketMessage>.Continuation?
                if state.canSendMicAudio, let cont = state.continuation, state.queuedMicFrames < maxQueued {
                    state.queuedMicFrames += 1
                    sendCont = cont
                }
                // Dispatch energy at 20 Hz while actively listening, and at a gentle 12 Hz when
                // mic is open in idle whenever voice energy is present (0 MainActor hops in silence).
                let notify: Bool
                if state.wantsFullRateEnergyUpdates, (now - state.lastEnergyDispatchUptime) >= 0.05 {
                    state.lastEnergyDispatchUptime = now
                    notify = true
                } else if state.wantsIdleAmbientEnergyUpdates,
                          (now - state.lastEnergyDispatchUptime) >= 0.08,
                          (normalizedEnergy > 0.02 || state.lastDispatchedIdleEnergy > 0.02)
                {
                    state.lastEnergyDispatchUptime = now
                    state.lastDispatchedIdleEnergy = normalizedEnergy > 0.02 ? normalizedEnergy : 0
                    notify = true
                } else {
                    notify = false
                }
                return (sendCont, notify)
            }

            // Enqueue binary audio off-MainActor to avoid waking the UI thread 12.5x/sec while idle
            if let continuation {
                continuation.yield(.binary(pcmData))
            }

            if shouldNotifyEnergy, let controller {
                Task { @MainActor [weak controller] in
                    controller?.handleLocalMicEnergyUpdate(normalizedEnergy)
                }
            }
        }
    }

    private func handleLocalMicEnergyUpdate(_ normalizedEnergy: Double) {
        guard desiredMicActive else { return }
        store.updateLocalMicEnergy(normalizedEnergy)
    }

    private func syncSendPipelineGate() {
        let desired = desiredMicActive
        let canSend = desiredMicActive && isConnected && isSessionReady
        let wantsFull = desiredMicActive && store.duplexState == .listening
        let wantsIdle = desiredMicActive && store.duplexState == .idle
        sendStateLock.withLock { state in
            state.desiredMicActive = desired
            state.canSendMicAudio = canSend
            state.wantsFullRateEnergyUpdates = wantsFull
            state.wantsIdleAmbientEnergyUpdates = wantsIdle
            if !wantsIdle {
                state.lastDispatchedIdleEnergy = 0
            }
        }
    }

    private func handleChunkPlaybackFinished(turnId: Int, seq: Int, generation: UInt64) {
        if let completedTurnId = playbackTracker.markChunkPlaybackFinished(
            turnId: turnId,
            seq: seq,
            generation: generation
        ) {
            finalizeTurnPlayback(turnId: completedTurnId)
        } else if !playbackTracker.hasActivePlayback {
            store.updateLocalOutputEnergy(0)
            audioEngine.suspendIfIdle()
        }
    }

    private func finalizeTurnPlayback(turnId: Int) {
        enqueueControlMessage(.playbackDone(turnId: turnId))
        store.updateLocalOutputEnergy(0)
        store.handlePlaybackFinished(turnId: turnId)
        audioEngine.suspendIfIdle()
    }

    // MARK: - WebSocket Lifecycle & Reconnect Loop

    private func runConnectionLoop(endpoint: AppEndpointConfig) async {
        consecutiveReconnectAttempts = 0
        consecutiveBackendLoadFailures = 0

        while !Task.isCancelled && shouldStayConnected {
            let connection = transportFactory.makeConnection(url: endpoint.webSocketURL)
            activeConnection = connection
            sawBackendLoadFailedOnCurrentConnection = false
            currentConnectionBecameReady = false
            currentConnectionOpenedUptime = 0

            do {
                try await connection.open()
                guard !Task.isCancelled && shouldStayConnected else {
                    connection.close()
                    break
                }

                // Do NOT reset reconnect attempt inside open()/didOpenWithProtocol:
                // a backend that immediately closes with BACKEND_LOAD_FAILED would otherwise
                // hammer reconnects at 0.75s forever.
                currentConnectionOpenedUptime = ProcessInfo.processInfo.systemUptime
                handleWebSocketOpened(connection: connection)
                await runReceiveLoop(on: connection)
            } catch {
                // Connection refused, closed, or timed out — fall through to cleanup & backoff
            }

            let connectionDuration = currentConnectionOpenedUptime > 0
                ? (ProcessInfo.processInfo.systemUptime - currentConnectionOpenedUptime)
                : 0
            let hadLoadFailure = sawBackendLoadFailedOnCurrentConnection
            let wasStableConnection = currentConnectionBecameReady
                || (!hadLoadFailure && currentConnectionOpenedUptime > 0 && connectionDuration > stableConnectionResetSeconds)

            let isCurrentConnection = (activeConnection === connection)
            if isCurrentConnection {
                teardownActiveConnection()
                handleWebSocketClosed(wasUnexpected: shouldStayConnected)
            } else {
                connection.close()
            }

            guard !Task.isCancelled && shouldStayConnected else { break }

            if wasStableConnection {
                consecutiveReconnectAttempts = 0
                consecutiveBackendLoadFailures = 0
            }

            let delaySeconds: Double
            if hadLoadFailure {
                consecutiveBackendLoadFailures += 1
                consecutiveReconnectAttempts += 1
                delaySeconds = reconnectDelaySeconds(
                    forAttempt: consecutiveReconnectAttempts,
                    backendLoadFailedAttempt: consecutiveBackendLoadFailures
                )
            } else {
                consecutiveBackendLoadFailures = 0
                consecutiveReconnectAttempts += 1
                delaySeconds = reconnectDelaySeconds(
                    forAttempt: consecutiveReconnectAttempts,
                    backendLoadFailedAttempt: 0
                )
            }
            try? await Task.sleep(for: .seconds(delaySeconds))
        }
    }

    private func handleWebSocketOpened(connection: DuplexWebSocketConnection) {
        isConnected = true
        isSessionReady = false
        activeSessionID = nil
        syncSendPipelineGate()
        store.isWebSocketConnected = true

        startSendWriter(for: connection)
        startPingLoop(for: connection)
    }

    private func handleWebSocketClosed(wasUnexpected: Bool = false) {
        let wasConnected = isConnected
        let wasReady = isSessionReady
        let hadLoadFailure = sawBackendLoadFailedOnCurrentConnection
        isConnected = false
        isSessionReady = false
        activeSessionID = nil
        syncSendPipelineGate()
        store.isWebSocketConnected = false

        let gen = playbackTracker.clearPlayback(newMinTurnId: 0, forceResetMin: true)
        audioEngine.clearPlayback(generation: gen)
        store.resetSessionTurnTracking()
        store.clearActiveTasks()
        store.outputEnergy = 0
        if wasConnected {
            store.applyDuplexState(.idle)
        }

        let awaitingPlannedRestart = isPlannedRestartActive()
        if wasUnexpected && wasReady && !hadLoadFailure && !awaitingPlannedRestart {
            let now = ProcessInfo.processInfo.systemUptime
            if now - lastDisconnectNoticeUptime >= disconnectNoticeCooldownSeconds {
                lastDisconnectNoticeUptime = now
                store.showEphemeralNotice(
                    "与语音服务连接已断开，正在重连…",
                    symbolName: "wifi.slash",
                    durationSeconds: 3.0
                )
            }
        }
    }

    private func teardownActiveConnection() {
        pingTask?.cancel()
        pingTask = nil

        let oldContinuation: AsyncStream<DuplexWebSocketMessage>.Continuation? = sendStateLock.withLock { state in
            let prev = state.continuation
            state.continuation = nil
            state.queuedMicFrames = 0
            state.canSendMicAudio = false
            return prev
        }
        oldContinuation?.finish()
        sendWriterTask?.cancel()
        sendWriterTask = nil

        activeConnection?.close()
        activeConnection = nil
    }

    private func startSendWriter(for connection: DuplexWebSocketConnection) {
        sendWriterTask?.cancel()

        let (stream, continuation) = AsyncStream<DuplexWebSocketMessage>.makeStream()
        let oldContinuation: AsyncStream<DuplexWebSocketMessage>.Continuation? = sendStateLock.withLock { state in
            let prev = state.continuation
            state.continuation = continuation
            state.queuedMicFrames = 0
            return prev
        }
        oldContinuation?.finish()

        let stateLock = sendStateLock
        self.sendWriterTask = Task {
            for await message in stream {
                if Task.isCancelled { break }
                if case .binary = message {
                    stateLock.withLock { state in
                        if state.queuedMicFrames > 0 {
                            state.queuedMicFrames -= 1
                        }
                    }
                }
                do {
                    try await connection.send(message)
                } catch {
                    connection.close()
                    break
                }
            }
        }
    }

    private func startPingLoop(for connection: DuplexWebSocketConnection) {
        pingTask?.cancel()
        let interval = pingIntervalSeconds
        guard interval > 0 else { return }

        pingTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(interval))
                guard !Task.isCancelled, let self, self.isConnected, self.activeConnection === connection else { break }
                do {
                    try await connection.sendPing()
                    self.lastPongTimestamp = Date().timeIntervalSince1970
                } catch {
                    if self.activeConnection === connection {
                        connection.close()
                    }
                    break
                }
            }
        }
    }

    private func runReceiveLoop(on connection: DuplexWebSocketConnection) async {
        while !Task.isCancelled && shouldStayConnected {
            do {
                let message = try await connection.receive()
                switch message {
                case .text(let jsonText):
                    handleServerTextMessage(jsonText)
                case .binary(let data):
                    handleServerBinaryMessage(data)
                }
            } catch {
                break
            }
        }
    }

    private func enqueueControlMessage(_ message: DuplexClientMessage) {
        guard isConnected, let continuation = sendStateLock.withLock({ $0.continuation }) else { return }
        guard let jsonString = try? message.encodeJSONString() else { return }
        continuation.yield(.text(jsonString))
    }

    private func enterPlannedRestart(now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        plannedRestartStartedUptime = now
        onPlannedRestartStarted?()
        store.showEphemeralNotice(
            "正在应用配置并重启服务…",
            symbolName: "arrow.triangle.2.circlepath",
            durationSeconds: 6.0
        )
    }

    private func clearPlannedRestart() {
        plannedRestartStartedUptime = nil
    }

    private func isPlannedRestartActive(now: TimeInterval = ProcessInfo.processInfo.systemUptime) -> Bool {
        guard let started = plannedRestartStartedUptime else { return false }
        if (now - started) >= plannedRestartTimeoutSeconds {
            plannedRestartStartedUptime = nil
            return false
        }
        return true
    }

    private func consumePlannedRestartIfActive(now: TimeInterval = ProcessInfo.processInfo.systemUptime) -> Bool {
        guard isPlannedRestartActive(now: now) else { return false }
        plannedRestartStartedUptime = nil
        return true
    }

    internal func reconnectDelaySeconds(forAttempt attempt: Int, backendLoadFailedAttempt: Int = 0) -> Double {
        if backendLoadFailedAttempt > 0 {
            let idx = min(backendLoadFailedBackoffSeconds.count - 1, max(0, backendLoadFailedAttempt - 1))
            return backendLoadFailedBackoffSeconds[idx]
        }
        if isPlannedRestartActive() {
            if attempt <= plannedRestartFastReconnectAttempts {
                return plannedRestartFastReconnectDelaySeconds
            }
            let backoffAttempt = attempt - plannedRestartFastReconnectAttempts
            let exponent = Double(max(0, backoffAttempt - 1))
            return min(maxBackoffSeconds, 0.75 * pow(1.8, exponent))
        }
        let exponent = Double(max(0, attempt - 1))
        return min(maxBackoffSeconds, 0.75 * pow(1.8, exponent))
    }

    // MARK: - Server Event & Binary Audio Dispatch

    /// Exposed internally so unit tests can drive protocol events directly if desired.
    internal func handleServerTextMessage(_ jsonText: String) {
        guard let event = try? DuplexServerEvent.decode(fromJSONString: jsonText) else {
            return
        }

        switch event {
        case .session(let payload):
            let wasSessionReady = isSessionReady
            // Respect the backend's persisted TTS speed instead of overwriting it with stale local defaults.
            store.applySessionSnapshot(
                ready: payload.ready,
                phase: payload.phase,
                models: payload.models,
                ttsSpeed: payload.ttsSpeed
            )

            let completedPlannedRestart: Bool
            if payload.ready {
                currentConnectionBecameReady = true
                consecutiveReconnectAttempts = 0
                consecutiveBackendLoadFailures = 0
                lastDisconnectNoticeUptime = -.infinity
                completedPlannedRestart = consumePlannedRestartIfActive()
            } else {
                completedPlannedRestart = false
            }

            if let sessionId = payload.sessionId, !sessionId.isEmpty {
                let isNewSession = (activeSessionID != sessionId)
                activeSessionID = sessionId
                isSessionReady = payload.ready
                if isNewSession {
                    let gen = playbackTracker.resetForNewSession()
                    audioEngine.clearPlayback(generation: gen)
                    store.resetSessionTurnTracking()
                    store.applyDuplexState(payload.state)
                    syncSendPipelineGate()
                    // Reliably attach/re-attach microphone capture whenever Always-On or user listening is active.
                    reconcileMicrophoneState(allowPermissionPrompt: true)
                } else {
                    // Mid-session `session` reply (e.g. after updating `tts_speed`): preserve active
                    // playback tracker, speaker buffers, and displayed subtitles without interruption.
                    if payload.state != store.duplexState {
                        store.applyDuplexState(payload.state)
                    }
                    syncSendPipelineGate()
                    if payload.ready && !wasSessionReady {
                        reconcileMicrophoneState(allowPermissionPrompt: true)
                    }
                }
            } else {
                // Pre-session handshake while runtime models are loading (no `session_id` yet).
                isSessionReady = false
                syncSendPipelineGate()
            }

            if completedPlannedRestart {
                store.showEphemeralNotice(
                    "服务已重启就绪",
                    symbolName: "checkmark.circle",
                    durationSeconds: 2.2
                )
            }

        case .state(let payload):
            if let turnId = payload.turnId {
                playbackTracker.currentTurnId = turnId
            }
            store.applyDuplexState(payload.state, reason: payload.reason)
            if payload.reason == "restarting" {
                enterPlannedRestart()
            }
            syncSendPipelineGate()

        case .subtitle(let payload):
            guard playbackTracker.shouldAccept(turnId: payload.turnId) else { return }
            store.registerSubtitle(payload)

        case .transcript(let payload):
            switch payload.role {
            case .user:
                if payload.isFinal {
                    store.finalizeUserTranscript(payload.text)
                } else {
                    store.updatePartialUserTranscript(payload.text)
                }
            case .assistant:
                store.updateAssistantReply(
                    turnId: payload.turnId,
                    text: payload.text,
                    isFinal: payload.isFinal,
                    cancelled: payload.cancelled ?? false
                )
            }

        case .ttsDone(let payload):
            if let completedTurnId = playbackTracker.markTTSDone(
                turnId: payload.turnId,
                cancelled: payload.cancelled ?? false
            ) {
                finalizeTurnPlayback(turnId: completedTurnId)
            }

        case .audioClear(let payload):
            let newTurnId = payload.resolvedNewTurnId
            let gen = playbackTracker.clearPlayback(newMinTurnId: newTurnId)
            audioEngine.clearPlayback(generation: gen)
            store.outputEnergy = 0
            store.handleAudioClear(newTurnId: newTurnId, reason: payload.reason)
            if payload.reason == "reset" || payload.reason == "cancel" {
                store.applyDuplexState(.idle)
                syncSendPipelineGate()
            }

        case .task(let payload):
            store.applyTaskEvent(payload)

        case .error(let payload):
            if payload.code == "BACKEND_LOAD_FAILED" {
                sawBackendLoadFailedOnCurrentConnection = true
                clearPlannedRestart()
            }
            store.applyServerError(
                code: payload.code,
                message: payload.message,
                recoverable: payload.recoverable
            )

        case .unknown:
            break
        }
    }

    internal func handleServerBinaryMessage(_ data: Data) {
        guard let frame = try? DuplexBinaryProtocol.decodeTTSAudioFrame(data) else {
            return
        }

        let registration = playbackTracker.registerScheduledChunk(turnId: frame.turnId, seq: frame.seq)
        guard registration.accepted else {
            return
        }

        let chunkEnergy = DuplexBinaryProtocol.computeEnergy(pcm16Data: frame.pcm16Data).normalized
        do {
            try audioEngine.scheduleTTSAudio(
                frame: frame,
                generation: registration.generation,
                chunkEnergy: chunkEnergy
            )
        } catch {
            // Remove failed chunk from tracker so playback_done isn't deadlocked
            if let completedTurnId = playbackTracker.markChunkPlaybackFinished(
                turnId: frame.turnId,
                seq: frame.seq,
                generation: registration.generation
            ) {
                finalizeTurnPlayback(turnId: completedTurnId)
            }
            store.showEphemeralNotice(
                "语音播放缓冲失败：\(error.localizedDescription)",
                symbolName: "exclamationmark.triangle",
                durationSeconds: 3.0
            )
        }
    }
}
