@preconcurrency import AVFoundation
import Foundation
import os
import XCTest
@testable import DuplexVoiceCore

// MARK: - Test Doubles (No Hardware / No Network)

private final class MockWebSocketConnection: DuplexWebSocketConnection, @unchecked Sendable {
    private struct State {
        var openError: Error?
        var incomingQueue: [Result<DuplexWebSocketMessage, Error>] = []
        var receiveWaiter: CheckedContinuation<DuplexWebSocketMessage, Error>?
        var sentMessages: [DuplexWebSocketMessage] = []
        var pingCount: Int = 0
        var pingError: Error?
        var closed: Bool = false
    }

    private let lock = OSAllocatedUnfairLock(initialState: State())

    init(openError: Error? = nil) {
        if let openError {
            lock.withLock { $0.openError = openError }
        }
    }

    var sentMessages: [DuplexWebSocketMessage] {
        lock.withLock { $0.sentMessages }
    }

    var pingCount: Int {
        lock.withLock { $0.pingCount }
    }

    var isClosed: Bool {
        lock.withLock { $0.closed }
    }

    func enqueueIncoming(_ message: DuplexWebSocketMessage) {
        let waiter: CheckedContinuation<DuplexWebSocketMessage, Error>? = lock.withLock { state in
            if let cont = state.receiveWaiter {
                state.receiveWaiter = nil
                return cont
            }
            state.incomingQueue.append(.success(message))
            return nil
        }
        waiter?.resume(returning: message)
    }

    func failIncoming(_ error: Error) {
        let waiter: CheckedContinuation<DuplexWebSocketMessage, Error>? = lock.withLock { state in
            if let cont = state.receiveWaiter {
                state.receiveWaiter = nil
                return cont
            }
            state.incomingQueue.append(.failure(error))
            return nil
        }
        waiter?.resume(throwing: error)
    }

    func open() async throws {
        if let err = lock.withLock({ $0.openError }) {
            throw err
        }
    }

    func send(_ message: DuplexWebSocketMessage) async throws {
        let closed = lock.withLock { state -> Bool in
            if state.closed { return true }
            state.sentMessages.append(message)
            return false
        }
        if closed {
            throw URLError(.networkConnectionLost)
        }
    }

    func sendPing() async throws {
        let err: Error? = lock.withLock { state in
            if state.closed {
                return URLError(.networkConnectionLost)
            }
            state.pingCount += 1
            return state.pingError
        }
        if let err {
            throw err
        }
    }

    func receive() async throws -> DuplexWebSocketMessage {
        try await withCheckedThrowingContinuation { continuation in
            let immediate: Result<DuplexWebSocketMessage, Error>? = lock.withLock { state in
                if !state.incomingQueue.isEmpty {
                    return state.incomingQueue.removeFirst()
                }
                if state.closed {
                    return .failure(CancellationError())
                }
                state.receiveWaiter = continuation
                return nil
            }
            if let immediate {
                continuation.resume(with: immediate)
            }
        }
    }

    func close() {
        let waiter: CheckedContinuation<DuplexWebSocketMessage, Error>? = lock.withLock { state in
            state.closed = true
            let w = state.receiveWaiter
            state.receiveWaiter = nil
            return w
        }
        waiter?.resume(throwing: CancellationError())
    }
}

private final class MockWebSocketFactory: DuplexWebSocketTransportFactory, @unchecked Sendable {
    private struct State {
        var connections: [MockWebSocketConnection]
        var requestedURLs: [URL] = []
    }

    private let lock: OSAllocatedUnfairLock<State>

    init(connections: [MockWebSocketConnection]) {
        self.lock = OSAllocatedUnfairLock(initialState: State(connections: connections))
    }

    var requestedURLs: [URL] {
        lock.withLock { $0.requestedURLs }
    }

    func makeConnection(url: URL) -> DuplexWebSocketConnection {
        lock.withLock { state in
            state.requestedURLs.append(url)
            if !state.connections.isEmpty {
                return state.connections.removeFirst()
            }
            return MockWebSocketConnection(openError: URLError(.cannotConnectToHost))
        }
    }
}

@MainActor
private final class MockAudioEngine: DuplexAudioEngineControlling {
    var onMicPCMFrame: (@Sendable (Data, Double) -> Void)?
    var onChunkPlaybackStarted: ((Int, Int, UInt64, Double) -> Void)?
    var onChunkPlaybackFinished: ((Int, Int, UInt64) -> Void)?
    var onAudioEngineError: ((String) -> Void)?
    var onMicCaptureStateChanged: ((Bool) -> Void)?
    var onHardwareAECStatusChanged: ((Bool) -> Void)?

    var permissionGranted: Bool = true
    var authorizationStatusOverride: MicrophoneAuthorizationStatus?
    var deferPermissionPrompt: Bool = false
    var headphoneModeEnabled: Bool = false {
        didSet {
            headphoneModeUpdates.append(headphoneModeEnabled)
        }
    }
    var startMicError: Error?
    var startMicErrors: [Error] = []

    private var pendingPermissionContinuation: CheckedContinuation<Bool, Never>?
    private(set) var headphoneModeUpdates: [Bool] = []
    private(set) var permissionRequestCount: Int = 0
    private(set) var startMicAttemptCount: Int = 0
    private(set) var isMicStarted: Bool = false
    private(set) var scheduledFrames: [(frame: TTSAudioFrame, generation: UInt64, energy: Double)] = []
    private(set) var clearedGenerations: [UInt64] = []
    private(set) var stopAllCount: Int = 0
    private(set) var suspendIfIdleCount: Int = 0

    var microphoneAuthorizationStatus: MicrophoneAuthorizationStatus {
        if let override = authorizationStatusOverride {
            return override
        }
        return permissionGranted ? .authorized : .denied
    }

    var isMicCapturing: Bool {
        isMicStarted
    }

    func requestMicrophonePermission() async -> Bool {
        permissionRequestCount += 1
        if deferPermissionPrompt {
            return await withCheckedContinuation { cont in
                pendingPermissionContinuation = cont
            }
        }
        return permissionGranted
    }

    func resolveDeferredPermission(_ granted: Bool) {
        permissionGranted = granted
        authorizationStatusOverride = granted ? .authorized : .denied
        deferPermissionPrompt = false
        let cont = pendingPermissionContinuation
        pendingPermissionContinuation = nil
        cont?.resume(returning: granted)
    }

    func startMicCapture() throws {
        startMicAttemptCount += 1
        if !startMicErrors.isEmpty {
            let err = startMicErrors.removeFirst()
            isMicStarted = false
            onMicCaptureStateChanged?(false)
            throw err
        }
        if let startMicError {
            isMicStarted = false
            onMicCaptureStateChanged?(false)
            throw startMicError
        }
        isMicStarted = true
        onMicCaptureStateChanged?(true)
    }

    func stopMicCapture() {
        isMicStarted = false
        onMicCaptureStateChanged?(false)
    }

    func simulateCaptureDroppedExternally() {
        isMicStarted = false
        onMicCaptureStateChanged?(false)
    }

    func scheduleTTSAudio(frame: TTSAudioFrame, generation: UInt64, chunkEnergy: Double) throws {
        scheduledFrames.append((frame, generation, chunkEnergy))
    }

    func clearPlayback(generation: UInt64) {
        clearedGenerations.append(generation)
    }

    func suspendIfIdle() {
        suspendIfIdleCount += 1
    }

    func stopAll() {
        isMicStarted = false
        stopAllCount += 1
    }

    func simulateMicFrame(_ pcm: Data, energy: Double = 0.5) {
        onMicPCMFrame?(pcm, energy)
    }

    func simulateChunkStarted(turnId: Int, seq: Int, generation: UInt64, energy: Double = 0.6) {
        onChunkPlaybackStarted?(turnId, seq, generation, energy)
    }

    func simulateChunkFinished(turnId: Int, seq: Int, generation: UInt64) {
        onChunkPlaybackFinished?(turnId, seq, generation)
    }
}

// MARK: - Phase 2 Unit Tests

final class DuplexPhase2Tests: XCTestCase {

    @MainActor
    private func makeIsolatedStore() -> CompanionStore {
        let suiteName = "com.duplexvoice.phase2.tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defaults.removePersistentDomain(forName: suiteName)
        return CompanionStore(defaults: defaults)
    }

    @MainActor
    private func waitUntil(timeoutSeconds: Double = 2.5, _ condition: () -> Bool) async {
        let deadline = Date().addingTimeInterval(timeoutSeconds)
        while !condition() && Date() < deadline {
            try? await Task.sleep(for: .milliseconds(10))
        }
    }

    // MARK: - 1. Binary Protocol & PCM16 Helpers

    func testDecodeValidBinaryTTSFrame() throws {
        let pcm = DuplexBinaryProtocol.float32ToPCM16Data([0.0, 0.5, -0.5, 1.0])
        let wire = DuplexBinaryProtocol.encodeTTSAudioFrame(
            turnId: 7,
            seq: 42,
            sampleRate: 24_000,
            pcm16Data: pcm
        )
        XCTAssertEqual(wire.count, 12 + 8)

        let decoded = try DuplexBinaryProtocol.decodeTTSAudioFrame(wire)
        XCTAssertEqual(decoded.turnId, 7)
        XCTAssertEqual(decoded.seq, 42)
        XCTAssertEqual(decoded.sampleRate, 24_000)
        XCTAssertEqual(decoded.sampleCount, 4)
        XCTAssertEqual(decoded.pcm16Data, pcm)
        XCTAssertEqual(decoded.durationSeconds, 4.0 / 24_000.0, accuracy: 1e-9)
    }

    func testDecodeBinaryTTSFrameRejectsTruncatedAndInvalidFrames() {
        // Truncated header (< 12 bytes)
        XCTAssertThrowsError(try DuplexBinaryProtocol.decodeTTSAudioFrame(Data([1, 2, 3, 4]))) { err in
            XCTAssertEqual(err as? DuplexProtocolError, .truncatedHeader(actualBytes: 4))
        }

        // Empty payload (exactly 12 bytes)
        let headerOnly = DuplexBinaryProtocol.encodeTTSAudioFrame(
            turnId: 1, seq: 1, sampleRate: 24_000, pcm16Data: Data()
        )
        XCTAssertThrowsError(try DuplexBinaryProtocol.decodeTTSAudioFrame(headerOnly)) { err in
            XCTAssertEqual(err as? DuplexProtocolError, .emptyPayload)
        }

        // Misaligned PCM16 payload (odd number of payload bytes)
        let oddPayload = DuplexBinaryProtocol.encodeTTSAudioFrame(
            turnId: 1, seq: 1, sampleRate: 24_000, pcm16Data: Data([0x01, 0x02, 0x03])
        )
        XCTAssertThrowsError(try DuplexBinaryProtocol.decodeTTSAudioFrame(oddPayload)) { err in
            XCTAssertEqual(err as? DuplexProtocolError, .misalignedPCM16Payload(payloadBytes: 3))
        }

        // Zero sample rate
        let zeroSR = DuplexBinaryProtocol.encodeTTSAudioFrame(
            turnId: 1, seq: 1, sampleRate: 0, pcm16Data: Data([0x00, 0x00])
        )
        XCTAssertThrowsError(try DuplexBinaryProtocol.decodeTTSAudioFrame(zeroSR)) { err in
            XCTAssertEqual(err as? DuplexProtocolError, .invalidSampleRate(0))
        }
    }

    func testPCM16RoundTripAndEnergyMetrics() {
        let input: [Float] = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, .nan]
        let pcm = DuplexBinaryProtocol.float32ToPCM16Data(input)
        XCTAssertEqual(pcm.count, input.count * 2)

        let roundTripped = DuplexBinaryProtocol.pcm16DataToFloat32(pcm)
        XCTAssertEqual(roundTripped.count, input.count)
        XCTAssertEqual(roundTripped[0], -1.0, accuracy: 1e-4)
        XCTAssertEqual(roundTripped[1], -1.0, accuracy: 1e-4)
        XCTAssertEqual(roundTripped[2], -0.5, accuracy: 1e-4)
        XCTAssertEqual(roundTripped[3], 0.0, accuracy: 1e-4)
        XCTAssertEqual(roundTripped[4], 0.5, accuracy: 1e-4)
        XCTAssertEqual(roundTripped[5], 32767.0 / 32768.0, accuracy: 1e-4)
        XCTAssertEqual(roundTripped[6], 32767.0 / 32768.0, accuracy: 1e-4)
        XCTAssertEqual(roundTripped[7], 0.0, accuracy: 1e-4)

        let silenceEnergy = DuplexBinaryProtocol.computeEnergy(pcm16Data: Data(repeating: 0, count: 64))
        XCTAssertEqual(silenceEnergy.normalized, 0.0)

        let loudSamples = [Float](repeating: 0.5, count: 160)
        let loudPCM = DuplexBinaryProtocol.float32ToPCM16Data(loudSamples)
        let loudEnergy = DuplexBinaryProtocol.computeEnergy(pcm16Data: loudPCM)
        XCTAssertGreaterThan(loudEnergy.normalized, 0.9)
        XCTAssertEqual(loudEnergy.rms, 0.5, accuracy: 0.01)
    }

    func testPCM16MicResamplerDownsamples48kStereoTo16kMonoFrames() throws {
        // 160 ms of 48 kHz stereo audio = 7680 frames -> should produce ~2560 mono 16 kHz samples = 2 frames of 80ms (2560 bytes each)
        let srcFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 48_000,
            channels: 2,
            interleaved: false
        )!
        let frameCount: AVAudioFrameCount = 7_680
        let buffer = AVAudioPCMBuffer(pcmFormat: srcFormat, frameCapacity: frameCount)!
        buffer.frameLength = frameCount
        let ch0 = buffer.floatChannelData![0]
        let ch1 = buffer.floatChannelData![1]
        for i in 0..<Int(frameCount) {
            let v = sinf(2.0 * .pi * 440.0 * Float(i) / 48_000.0) * 0.4
            ch0[i] = v
            ch1[i] = v
        }

        let resampler = PCM16MicResampler(targetSampleRate: 16_000, targetFrameSamples: 1_280)
        let frames = resampler.process(buffer)
        XCTAssertGreaterThanOrEqual(frames.count, 1)
        for frame in frames {
            XCTAssertEqual(frame.count, 1_280 * 2)
            let energy = DuplexBinaryProtocol.computeEnergy(pcm16Data: frame)
            XCTAssertGreaterThan(energy.rms, 0.1)
        }
    }

    func testPCM16MicResamplerAccumulatorMemoryRemainsBoundedOverContinuousCapture() throws {
        // Regression test for unbounded `Data.removeFirst` backing storage growth (~1.16 GB / 10h):
        // Simulate 2,000 consecutive 40 ms 16 kHz mono Int16 buffers (~80 seconds = 2.56 MB streamed).
        let format = AVAudioFormat(
            commonFormat: .pcmFormatInt16,
            sampleRate: 16_000,
            channels: 1,
            interleaved: true
        )!
        let frameCount: AVAudioFrameCount = 640 // 40 ms @ 16 kHz = 1280 bytes (half an 80 ms wire frame)
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount)!
        buffer.frameLength = frameCount
        if let ptr = buffer.int16ChannelData?[0] {
            for i in 0..<Int(frameCount) {
                ptr[i] = Int16((i % 200) * 50)
            }
        }

        let resampler = PCM16MicResampler(targetSampleRate: 16_000, targetFrameSamples: 1_280)
        var emittedFrames = 0
        for _ in 0..<2_000 {
            emittedFrames += resampler.process(buffer).count
        }
        XCTAssertEqual(emittedFrames, 1_000)
        // Accumulator backing capacity must remain tiny (< 64 KB), never growing with total streamed bytes (2.56 MB).
        XCTAssertLessThan(resampler.accumulatorCapacityBytes, 64 * 1024)
    }

    func testTTSAudioBufferBuilderFastPathAndResamplePath() throws {
        let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 24_000,
            channels: 1,
            interleaved: false
        )!

        // 24 kHz direct path
        let samples24k = [Float](repeating: 0.25, count: 480)
        let frame24k = TTSAudioFrame(
            turnId: 1,
            seq: 1,
            sampleRate: 24_000,
            pcm16Data: DuplexBinaryProtocol.float32ToPCM16Data(samples24k)
        )
        let buf24k = try TTSAudioBufferBuilder.makePlaybackBuffer(from: frame24k, targetFormat: targetFormat)
        XCTAssertEqual(buf24k.frameLength, 480)
        XCTAssertEqual(buf24k.floatChannelData![0][10], 0.25, accuracy: 1e-3)

        // 16 kHz -> 24 kHz resampled path
        let samples16k = (0..<320).map { sinf(2.0 * .pi * 300.0 * Float($0) / 16_000.0) * 0.3 }
        let frame16k = TTSAudioFrame(
            turnId: 1,
            seq: 2,
            sampleRate: 16_000,
            pcm16Data: DuplexBinaryProtocol.float32ToPCM16Data(samples16k)
        )
        let buf16k = try TTSAudioBufferBuilder.makePlaybackBuffer(from: frame16k, targetFormat: targetFormat)
        XCTAssertEqual(buf16k.format.sampleRate, 24_000)
        XCTAssertGreaterThan(buf16k.frameLength, 400)
    }

    // MARK: - 2. Wire Contract v1 Control Messages (4 C->S) & Server Events (8 S->C)

    func testClientControlMessageJSONFormatting() throws {
        let playbackJSON = try DuplexClientMessage.playbackDone(turnId: 9).encodeJSONString()
        let playbackObj = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(playbackJSON.utf8)) as? [String: Any])
        XCTAssertEqual(playbackObj["type"] as? String, "playback_done")
        XCTAssertEqual(playbackObj["turn_id"] as? Int, 9)

        let speedJSON = try DuplexClientMessage.config(ttsSpeed: 2.5).encodeJSONString()
        let speedObj = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(speedJSON.utf8)) as? [String: Any])
        XCTAssertEqual(speedObj["type"] as? String, "config")
        XCTAssertEqual(speedObj["tts_speed"] as? Double, 2.0)

        let resetJSON = try DuplexClientMessage.reset(resetHistory: true).encodeJSONString()
        let resetObj = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(resetJSON.utf8)) as? [String: Any])
        XCTAssertEqual(resetObj["type"] as? String, "reset")
        XCTAssertEqual(resetObj["reset_history"] as? Bool, true)

        let cancelJSON = try DuplexClientMessage.cancel.encodeJSONString()
        let cancelObj = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(cancelJSON.utf8)) as? [String: Any])
        XCTAssertEqual(cancelObj["type"] as? String, "cancel")
        XCTAssertEqual(cancelObj.count, 1)

        let textJSON = try DuplexClientMessage.text("帮我检查测试").encodeJSONString()
        let textObj = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(textJSON.utf8)) as? [String: Any])
        XCTAssertEqual(textObj["type"] as? String, "text")
        XCTAssertEqual(textObj["text"] as? String, "帮我检查测试")
    }

    func testServerEventDecodingCoversAll8V1ProtocolTypesAndIgnoresDeletedLegacyEvents() throws {
        let sessionEv = try DuplexServerEvent.decode(fromJSONString: """
        {"type":"session","session_id":"abc123","ready":true,"phase":"ready","state":"idle","audio":{"in_hz":16000,"out_hz":24000},"tts_speed":1.2,"models":{"asr":"qwen3-mlx","turn_detector":"qwen-jev-mlx","tts":"qwen3-mlx","agent":"openai-compatible"}}
        """)
        if case .session(let p) = sessionEv {
            XCTAssertEqual(p.sessionId, "abc123")
            XCTAssertTrue(p.ready)
            XCTAssertEqual(p.phase, .ready)
            XCTAssertEqual(p.state, .idle)
            XCTAssertEqual(p.audio, AudioConfigPayload(inHz: 16_000, outHz: 24_000))
            XCTAssertEqual(p.ttsSpeed, 1.2)
            XCTAssertEqual(p.models?["turn_detector"], "qwen-jev-mlx")
        } else {
            XCTFail("Expected .session")
        }

        let stateEv = try DuplexServerEvent.decode(fromJSONString: """
        {"type":"state","state":"speaking","turn_id":4,"reason":"tts_first_audio"}
        """)
        if case .state(let p) = stateEv {
            XCTAssertEqual(p.state, .speaking)
            XCTAssertEqual(p.turnId, 4)
            XCTAssertEqual(p.reason, "tts_first_audio")
        } else {
            XCTFail("Expected .state")
        }

        let subtitleEv = try DuplexServerEvent.decode(fromJSONString: """
        {"type":"subtitle","turn_id":4,"seq":2,"clause_id":1,"text":"你好呀，我在这儿。"}
        """)
        if case .subtitle(let p) = subtitleEv {
            XCTAssertEqual(p.turnId, 4)
            XCTAssertEqual(p.seq, 2)
            XCTAssertEqual(p.clauseId, 1)
            XCTAssertEqual(p.text, "你好呀，我在这儿。")
        } else {
            XCTFail("Expected .subtitle")
        }

        let transcriptEv = try DuplexServerEvent.decode(fromJSONString: """
        {"type":"transcript","turn_id":4,"role":"assistant","text":"你好呀","final":true,"cancelled":false}
        """)
        if case .transcript(let p) = transcriptEv {
            XCTAssertEqual(p.turnId, 4)
            XCTAssertEqual(p.role, .assistant)
            XCTAssertEqual(p.text, "你好呀")
            XCTAssertTrue(p.isFinal)
            XCTAssertEqual(p.cancelled, false)
        } else {
            XCTFail("Expected .transcript")
        }

        let ttsDoneEv = try DuplexServerEvent.decode(fromJSONString: """
        {"type":"tts_done","turn_id":4,"cancelled":false}
        """)
        if case .ttsDone(let p) = ttsDoneEv {
            XCTAssertEqual(p.turnId, 4)
            XCTAssertEqual(p.cancelled, false)
        } else {
            XCTFail("Expected .ttsDone")
        }

        let clearEv = try DuplexServerEvent.decode(fromJSONString: """
        {"type":"audio_clear","turn_id":4,"new_turn_id":5,"reason":"reset"}
        """)
        if case .audioClear(let p) = clearEv {
            XCTAssertEqual(p.turnId, 4)
            XCTAssertEqual(p.resolvedNewTurnId, 5)
            XCTAssertEqual(p.reason, "reset")
        } else {
            XCTFail("Expected .audioClear")
        }

        let taskEv = try DuplexServerEvent.decode(fromJSONString: """
        {"type":"task","task_id":"t-42","title":"编译 Swift 包","status":"needs_input","summary":"等待确认","turn_id":5}
        """)
        if case .task(let p) = taskEv {
            XCTAssertEqual(p.taskId, "t-42")
            XCTAssertEqual(p.title, "编译 Swift 包")
            XCTAssertEqual(p.status, .needsInput)
            XCTAssertEqual(p.summary, "等待确认")
            XCTAssertEqual(p.turnId, 5)
        } else {
            XCTFail("Expected .task")
        }

        let errEv = try DuplexServerEvent.decode(fromJSONString: """
        {"type":"error","code":"TTS_STREAM_ERROR","message":"synthesis timeout","recoverable":true,"turn_id":4}
        """)
        if case .error(let p) = errEv {
            XCTAssertEqual(p.code, "TTS_STREAM_ERROR")
            XCTAssertEqual(p.message, "synthesis timeout")
            XCTAssertTrue(p.recoverable)
            XCTAssertEqual(p.turnId, 4)
        } else {
            XCTFail("Expected .error")
        }

        // Every deleted legacy WS event type must decode as `.unknown` (no dead legacy decoding paths)
        let deletedLegacyTypes = [
            "hello", "models_status", "session_ready", "config_updated", "jev", "metrics",
            "barge_in", "interrupted", "agent_delta", "agent_chunk", "agent_final",
            "asr_partial", "asr_final", "tts_meta", "proactive_start", "pong",
        ]
        for legacyType in deletedLegacyTypes {
            let decoded = try DuplexServerEvent.decode(fromJSONString: #"{"type":"\#(legacyType)"}"#)
            XCTAssertEqual(decoded, .unknown(legacyType), "Legacy type '\(legacyType)' must not be decoded in v1")
        }
    }

    // MARK: - 3. Turn / Barge-In / PlaybackDone State Machine

    func testPlaybackTrackerNormalAndReverseCompletionOrder() {
        var tracker = DuplexTurnPlaybackTracker()
        tracker.resetForNewSession()

        // Normal order: tts_done arrives while chunk 2 is still playing
        let r1 = tracker.registerScheduledChunk(turnId: 1, seq: 1)
        let r2 = tracker.registerScheduledChunk(turnId: 1, seq: 2)
        XCTAssertTrue(r1.accepted && r2.accepted)
        XCTAssertNil(tracker.markTTSDone(turnId: 1, cancelled: false))
        XCTAssertNil(tracker.markChunkPlaybackFinished(turnId: 1, seq: 1, generation: r1.generation))
        XCTAssertEqual(tracker.markChunkPlaybackFinished(turnId: 1, seq: 2, generation: r2.generation), 1)
        // Duplicate completion never double-emits
        XCTAssertNil(tracker.markChunkPlaybackFinished(turnId: 1, seq: 2, generation: r2.generation))

        // Reverse order: only chunk finishes before tts_done arrives
        let r3 = tracker.registerScheduledChunk(turnId: 2, seq: 1)
        XCTAssertNil(tracker.markChunkPlaybackFinished(turnId: 2, seq: 1, generation: r3.generation))
        XCTAssertEqual(tracker.markTTSDone(turnId: 2, cancelled: false), 2)
    }

    func testPlaybackTrackerBargeInRejectsStaleFramesAndFlushedCallbacks() {
        var tracker = DuplexTurnPlaybackTracker()
        tracker.resetForNewSession()

        let oldReg = tracker.registerScheduledChunk(turnId: 3, seq: 1)
        XCTAssertTrue(oldReg.accepted)

        // Barge-in clears turn 3 -> advances generation & minAllowedTurnId = 4
        let newGen = tracker.clearPlayback(newMinTurnId: 4)
        XCTAssertNotEqual(newGen, oldReg.generation)
        XCTAssertFalse(tracker.hasActivePlayback)

        // Flushed AVAudioPlayerNode completion callback from old generation must be ignored
        XCTAssertNil(tracker.markChunkPlaybackFinished(turnId: 3, seq: 1, generation: oldReg.generation))

        // Late-arriving binary frame from turn 3 must be rejected
        XCTAssertFalse(tracker.registerScheduledChunk(turnId: 3, seq: 2).accepted)

        // Cancelled tts_done for turn 3 must never trigger playback_done
        XCTAssertNil(tracker.markTTSDone(turnId: 3, cancelled: true))

        // New turn 4 is accepted cleanly
        let turn4Reg = tracker.registerScheduledChunk(turnId: 4, seq: 1)
        XCTAssertTrue(turn4Reg.accepted)
        XCTAssertEqual(turn4Reg.generation, newGen)
    }

    // MARK: - 4. LiveDuplexSessionController End-to-End Integration (Mock WS + Mock Audio)

    @MainActor
    func testLiveSessionControllerFullTurnAndPlaybackDone() async throws {
        let store = makeIsolatedStore()
        store.ttsSpeed = 1.4
        let mockWS = MockWebSocketConnection()
        let mockAudio = MockAudioEngine()
        let controller = LiveDuplexSessionController(
            store: store,
            audioEngine: mockAudio,
            transportFactory: MockWebSocketFactory(connections: [mockWS]),
            pingIntervalSeconds: 0.03
        )
        store.sessionController = controller

        controller.connect(to: AppEndpointConfig(host: "127.0.0.1", port: 8765))
        // Allow connection loop to open & native ping to fire at least once (tolerant of CI VM timer coalescing)
        await waitUntil(timeoutSeconds: 2.5) {
            controller.isConnected && mockWS.pingCount >= 1 && controller.lastPongTimestamp != nil
        }
        XCTAssertTrue(controller.isConnected)
        XCTAssertTrue(store.isWebSocketConnected)
        XCTAssertGreaterThanOrEqual(mockWS.pingCount, 1, "Expected native WebSocket sendPing instead of JSON ping")
        XCTAssertNotNil(controller.lastPongTimestamp)
        let sentLegacyJSONPing = mockWS.sentMessages.contains { msg in
            if case .text(let s) = msg { return s.contains("\"ping\"") }
            return false
        }
        XCTAssertFalse(sentLegacyJSONPing, "Must never emit legacy JSON ping in v1")

        // Server sends pre-ready `session` (no session_id) then ready `session` (with session_id & tts_speed=1.25)
        mockWS.enqueueIncoming(.text("""
        {"type":"session","ready":false,"phase":"loading","state":"idle","audio":{"in_hz":16000,"out_hz":24000},"tts_speed":1.25,"models":{"asr":"qwen3-mlx","turn_detector":"qwen-jev-mlx","tts":"qwen3-mlx","agent":"openai-compatible"}}
        """))
        try await Task.sleep(for: .milliseconds(25))
        XCTAssertFalse(controller.isSessionReady)
        XCTAssertNil(controller.activeSessionID)
        XCTAssertEqual(store.backendPhase, .loadingModels)

        mockWS.enqueueIncoming(.text("""
        {"type":"session","session_id":"s1","ready":true,"phase":"ready","state":"idle","audio":{"in_hz":16000,"out_hz":24000},"tts_speed":1.25,"models":{"asr":"qwen3-mlx","turn_detector":"qwen-jev-mlx","tts":"qwen3-mlx","agent":"openai-compatible"}}
        """))
        try await Task.sleep(for: .milliseconds(40))
        XCTAssertTrue(controller.isSessionReady)
        XCTAssertEqual(controller.activeSessionID, "s1")
        XCTAssertEqual(store.backendPhase, .ready)
        XCTAssertEqual(store.ttsSpeed, 1.25, accuracy: 0.001)

        // Verify no automatic config overwrite was sent on handshake
        let sentOverwrite = mockWS.sentMessages.contains { msg in
            guard case .text(let s) = msg,
                  let obj = try? JSONSerialization.jsonObject(with: Data(s.utf8)) as? [String: Any]
            else { return false }
            return (obj["type"] as? String) == "config"
        }
        XCTAssertFalse(sentOverwrite)

        // Enable mic -> sends binary audio; mute -> stops sending while WS stays connected
        controller.setMicrophoneActive(true)
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertTrue(controller.isCapturingAudio)
        XCTAssertTrue(mockAudio.isMicStarted)

        let micChunk = Data(repeating: 0x10, count: 2560)
        mockAudio.simulateMicFrame(micChunk, energy: 0.72)
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertTrue(mockWS.sentMessages.contains(.binary(micChunk)))

        controller.setMicrophoneActive(false)
        XCTAssertFalse(controller.isCapturingAudio)
        XCTAssertTrue(controller.isConnected, "Muting mic must not tear down the WebSocket")

        // v1 `text` control message
        controller.sendText("今天天气怎么样")
        try await Task.sleep(for: .milliseconds(30))
        let sentText = mockWS.sentMessages.contains { msg in
            guard case .text(let s) = msg,
                  let obj = try? JSONSerialization.jsonObject(with: Data(s.utf8)) as? [String: Any]
            else { return false }
            return (obj["type"] as? String) == "text" && (obj["text"] as? String) == "今天天气怎么样"
        }
        XCTAssertTrue(sentText)

        // Full v1 assistant turn: state -> user/assistant transcript -> subtitle + binary audio -> tts_done -> playback_done
        mockWS.enqueueIncoming(.text(#"{"type":"state","state":"listening","turn_id":1,"reason":"speech_start"}"#))
        mockWS.enqueueIncoming(.text(#"{"type":"transcript","turn_id":1,"role":"user","text":"今天天气","final":false}"#))
        mockWS.enqueueIncoming(.text(#"{"type":"transcript","turn_id":1,"role":"user","text":"今天天气怎么样","final":true}"#))
        mockWS.enqueueIncoming(.text(#"{"type":"transcript","turn_id":1,"role":"assistant","text":"今天天气很好。","final":true,"cancelled":false}"#))
        mockWS.enqueueIncoming(.text(#"{"type":"state","state":"speaking","turn_id":1,"reason":"tts_first_audio"}"#))
        mockWS.enqueueIncoming(.text(#"{"type":"subtitle","turn_id":1,"seq":1,"clause_id":1,"text":"今天天气很好。"}"#))
        let ttsWire = DuplexBinaryProtocol.encodeTTSAudioFrame(
            turnId: 1,
            seq: 1,
            sampleRate: 24_000,
            pcm16Data: DuplexBinaryProtocol.float32ToPCM16Data([Float](repeating: 0.3, count: 480))
        )
        mockWS.enqueueIncoming(.binary(ttsWire))
        mockWS.enqueueIncoming(.text(#"{"type":"tts_done","turn_id":1,"cancelled":false}"#))

        try await Task.sleep(for: .milliseconds(60))
        XCTAssertEqual(store.lastFinalUserTranscript, "今天天气怎么样")
        XCTAssertEqual(store.activeAssistantReplyText, "今天天气很好。")
        XCTAssertEqual(mockAudio.scheduledFrames.count, 1)

        // Simulate speaker starting & finishing chunk (1, 1)
        let scheduledGen = mockAudio.scheduledFrames[0].generation
        mockAudio.simulateChunkStarted(turnId: 1, seq: 1, generation: scheduledGen, energy: 0.65)
        XCTAssertTrue(store.isSubtitleVisible)
        XCTAssertEqual(store.currentSubtitle?.text, "今天天气很好。")
        XCTAssertGreaterThan(store.outputEnergy, 0.1)

        mockAudio.simulateChunkFinished(turnId: 1, seq: 1, generation: scheduledGen)
        try await Task.sleep(for: .milliseconds(40))

        let sentPlaybackDone = mockWS.sentMessages.contains { msg in
            guard case .text(let s) = msg,
                  let obj = try? JSONSerialization.jsonObject(with: Data(s.utf8)) as? [String: Any]
            else { return false }
            return (obj["type"] as? String) == "playback_done" && (obj["turn_id"] as? Int) == 1
        }
        XCTAssertTrue(sentPlaybackDone, "Expected playback_done for turn 1 after final chunk completed")
        XCTAssertEqual(store.outputEnergy, 0)

        controller.disconnect()
        XCTAssertFalse(controller.isConnected)
        XCTAssertNil(controller.activeSessionID)
        XCTAssertTrue(mockWS.isClosed)
    }

    @MainActor
    func testMidSessionConfigSessionReplyPreservesPlaybackTrackerAudioAndSubtitles() async throws {
        let store = makeIsolatedStore()
        let mockWS = MockWebSocketConnection()
        let mockAudio = MockAudioEngine()
        let controller = LiveDuplexSessionController(
            store: store,
            audioEngine: mockAudio,
            transportFactory: MockWebSocketFactory(connections: [mockWS]),
            pingIntervalSeconds: 0
        )
        store.sessionController = controller

        controller.connect(to: AppEndpointConfig())
        try await Task.sleep(for: .milliseconds(30))

        // Establish initial session "s-live"
        mockWS.enqueueIncoming(.text("""
        {"type":"session","session_id":"s-live","ready":true,"phase":"ready","state":"idle","audio":{"in_hz":16000,"out_hz":24000},"tts_speed":1.2,"models":{"asr":"qwen3-mlx","turn_detector":"qwen-jev-mlx","tts":"qwen3-mlx","agent":"openai-compatible"}}
        """))
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertEqual(controller.activeSessionID, "s-live")

        // Begin active turn playback with two clauses queued
        mockWS.enqueueIncoming(.text(#"{"type":"state","state":"speaking","turn_id":1,"reason":"tts_first_audio"}"#))
        mockWS.enqueueIncoming(.text(#"{"type":"subtitle","turn_id":1,"seq":1,"clause_id":1,"text":"正在流畅播报中。"}"#))
        let chunk1 = DuplexBinaryProtocol.encodeTTSAudioFrame(
            turnId: 1, seq: 1, sampleRate: 24_000,
            pcm16Data: DuplexBinaryProtocol.float32ToPCM16Data([Float](repeating: 0.3, count: 480))
        )
        mockWS.enqueueIncoming(.binary(chunk1))
        mockWS.enqueueIncoming(.text(#"{"type":"subtitle","turn_id":1,"seq":2,"clause_id":2,"text":"调语速也不会打断。"}"#))
        let chunk2 = DuplexBinaryProtocol.encodeTTSAudioFrame(
            turnId: 1, seq: 2, sampleRate: 24_000,
            pcm16Data: DuplexBinaryProtocol.float32ToPCM16Data([Float](repeating: 0.3, count: 480))
        )
        mockWS.enqueueIncoming(.binary(chunk2))
        try await Task.sleep(for: .milliseconds(40))

        XCTAssertEqual(mockAudio.scheduledFrames.count, 2)
        let activeGen = mockAudio.scheduledFrames[0].generation
        mockAudio.simulateChunkStarted(turnId: 1, seq: 1, generation: activeGen, energy: 0.6)
        XCTAssertTrue(store.isSubtitleVisible)
        XCTAssertEqual(store.currentSubtitle?.text, "正在流畅播报中。")

        let clearsBeforeConfig = mockAudio.clearedGenerations.count

        // User changes TTS speed mid-speech -> server replies with v1 `session` carrying the SAME `session_id`
        controller.updateTTSSpeed(1.5)
        mockWS.enqueueIncoming(.text("""
        {"type":"session","session_id":"s-live","ready":true,"phase":"ready","state":"speaking","audio":{"in_hz":16000,"out_hz":24000},"tts_speed":1.5,"models":{"asr":"qwen3-mlx","turn_detector":"qwen-jev-mlx","tts":"qwen3-mlx","agent":"openai-compatible"}}
        """))
        try await Task.sleep(for: .milliseconds(40))

        // Speed updated, but playback was NOT cut, tracker was NOT reset, and subtitles were NOT wiped!
        XCTAssertEqual(store.ttsSpeed, 1.5, accuracy: 0.001)
        XCTAssertEqual(mockAudio.clearedGenerations.count, clearsBeforeConfig)
        XCTAssertTrue(store.isSubtitleVisible)
        XCTAssertEqual(store.currentSubtitle?.text, "正在流畅播报中。")
        XCTAssertEqual(store.duplexState, .speaking)

        // Chunk 2 still advances subtitle cleanly under the preserved generation and finishes with playback_done
        mockAudio.simulateChunkFinished(turnId: 1, seq: 1, generation: activeGen)
        mockAudio.simulateChunkStarted(turnId: 1, seq: 2, generation: activeGen, energy: 0.55)
        XCTAssertEqual(store.previousSubtitle?.text, "正在流畅播报中。")
        XCTAssertEqual(store.currentSubtitle?.text, "调语速也不会打断。")

        mockWS.enqueueIncoming(.text(#"{"type":"tts_done","turn_id":1,"cancelled":false}"#))
        try await Task.sleep(for: .milliseconds(30))
        mockAudio.simulateChunkFinished(turnId: 1, seq: 2, generation: activeGen)
        try await Task.sleep(for: .milliseconds(40))

        let sentPlaybackDone = mockWS.sentMessages.contains { msg in
            guard case .text(let s) = msg,
                  let obj = try? JSONSerialization.jsonObject(with: Data(s.utf8)) as? [String: Any]
            else { return false }
            return (obj["type"] as? String) == "playback_done" && (obj["turn_id"] as? Int) == 1
        }
        XCTAssertTrue(sentPlaybackDone, "Preserved TurnPlaybackTracker must emit playback_done after mid-session config reply")

        controller.disconnect()
    }

    @MainActor
    func testLiveSessionControllerBargeInResetAudioClearAndMicPermissionDenied() async throws {
        let store = makeIsolatedStore()
        let mockWS = MockWebSocketConnection()
        let mockAudio = MockAudioEngine()
        mockAudio.permissionGranted = false

        let controller = LiveDuplexSessionController(
            store: store,
            audioEngine: mockAudio,
            transportFactory: MockWebSocketFactory(connections: [mockWS]),
            pingIntervalSeconds: 0
        )
        store.sessionController = controller
        controller.connect(to: AppEndpointConfig())
        try await Task.sleep(for: .milliseconds(30))

        // Mic permission denied surfaces notice cleanly
        controller.setMicrophoneActive(true)
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertFalse(controller.isCapturingAudio)
        XCTAssertTrue(store.isMicrophonePermissionDenied)
        XCTAssertNotNil(store.ephemeralNotice)

        // Ready session + audio chunk + barge-in audio_clear
        mockWS.enqueueIncoming(.text(#"{"type":"session","session_id":"s2","ready":true,"phase":"ready","state":"idle","tts_speed":1.0,"models":{}}"#))
        let chunkWire = DuplexBinaryProtocol.encodeTTSAudioFrame(
            turnId: 1, seq: 1, sampleRate: 24_000, pcm16Data: Data(repeating: 0x05, count: 100)
        )
        mockWS.enqueueIncoming(.binary(chunkWire))
        try await Task.sleep(for: .milliseconds(40))
        XCTAssertEqual(mockAudio.scheduledFrames.count, 1)
        let oldGen = mockAudio.scheduledFrames[0].generation

        let pulsesBeforeBargeIn = store.interruptPulseCount
        mockWS.enqueueIncoming(.text(#"{"type":"audio_clear","turn_id":1,"new_turn_id":2,"reason":"jev_barge_in"}"#))
        try await Task.sleep(for: .milliseconds(40))
        XCTAssertEqual(store.interruptPulseCount, pulsesBeforeBargeIn + 1)

        // Stale completion callback after barge-in must not emit playback_done
        mockAudio.simulateChunkFinished(turnId: 1, seq: 1, generation: oldGen)
        try await Task.sleep(for: .milliseconds(30))
        let sentFalsePlaybackDone = mockWS.sentMessages.contains { msg in
            if case .text(let s) = msg { return s.contains("playback_done") }
            return false
        }
        XCTAssertFalse(sentFalsePlaybackDone)

        // audio_clear(reason: "reset") while speaking transitions cleanly to .idle (NOT .interrupted)
        mockWS.enqueueIncoming(.text(#"{"type":"state","state":"speaking","turn_id":2,"reason":"tts_first_audio"}"#))
        mockWS.enqueueIncoming(.text(#"{"type":"subtitle","turn_id":2,"seq":1,"clause_id":1,"text":"正在回复。"}"#))
        let turn2Wire = DuplexBinaryProtocol.encodeTTSAudioFrame(
            turnId: 2, seq: 1, sampleRate: 24_000, pcm16Data: Data(repeating: 0x05, count: 100)
        )
        mockWS.enqueueIncoming(.binary(turn2Wire))
        try await Task.sleep(for: .milliseconds(35))
        let turn2Gen = try XCTUnwrap(mockAudio.scheduledFrames.last?.generation)
        mockAudio.simulateChunkStarted(turnId: 2, seq: 1, generation: turn2Gen)
        XCTAssertEqual(store.duplexState, .speaking)
        XCTAssertTrue(store.isSubtitleVisible)

        let pulsesBeforeReset = store.interruptPulseCount
        mockWS.enqueueIncoming(.text(#"{"type":"audio_clear","turn_id":2,"new_turn_id":3,"reason":"reset"}"#))
        try await Task.sleep(for: .milliseconds(35))
        XCTAssertEqual(store.duplexState, .idle, "audio_clear(reason: reset) must transition cleanly to .idle")
        XCTAssertEqual(store.interruptPulseCount, pulsesBeforeReset, "reset must not pulse interrupted animation")
        XCTAssertFalse(store.isSubtitleVisible)
        XCTAssertEqual(store.outputEnergy, 0)

        // Reset & TTS speed v1 control messages (`config`, `reset`)
        controller.updateTTSSpeed(1.6)
        controller.resetConversation()
        try await Task.sleep(for: .milliseconds(40))

        let sentReset = mockWS.sentMessages.contains { msg in
            guard case .text(let s) = msg,
                  let obj = try? JSONSerialization.jsonObject(with: Data(s.utf8)) as? [String: Any]
            else { return false }
            return (obj["type"] as? String) == "reset" && (obj["reset_history"] as? Bool) == true
        }
        let sentSpeed = mockWS.sentMessages.contains { msg in
            guard case .text(let s) = msg,
                  let obj = try? JSONSerialization.jsonObject(with: Data(s.utf8)) as? [String: Any]
            else { return false }
            return (obj["type"] as? String) == "config" && (obj["tts_speed"] as? Double) == 1.6
        }
        XCTAssertTrue(sentReset)
        XCTAssertTrue(sentSpeed)

        controller.disconnect()
    }

    @MainActor
    func testLiveSessionControllerTaskEventsAutoDismissAndClearOnDisconnect() async throws {
        let store = makeIsolatedStore()
        store.terminalTaskDismissSeconds = 0.08
        let mockWS = MockWebSocketConnection()
        let mockAudio = MockAudioEngine()
        let controller = LiveDuplexSessionController(
            store: store,
            audioEngine: mockAudio,
            transportFactory: MockWebSocketFactory(connections: [mockWS]),
            pingIntervalSeconds: 0
        )
        store.sessionController = controller
        controller.connect(to: AppEndpointConfig())
        try await Task.sleep(for: .milliseconds(30))

        mockWS.enqueueIncoming(.text(#"{"type":"session","session_id":"s-task","ready":true,"phase":"ready","state":"idle","tts_speed":1.2,"models":{}}"#))
        mockWS.enqueueIncoming(.text(#"{"type":"task","task_id":"task-1","title":"重构协议测试","status":"running","summary":"运行 swift test"}"#))
        try await Task.sleep(for: .milliseconds(30))

        XCTAssertEqual(store.activeTasks.count, 1)
        XCTAssertEqual(store.activeTasks[0].taskID, "task-1")
        XCTAssertEqual(store.activeTasks[0].status, .running)

        mockWS.enqueueIncoming(.text(#"{"type":"task","task_id":"task-1","title":"重构协议测试","status":"needs_input","summary":"确认迁移"}"#))
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertEqual(store.activeTasks.count, 1)
        XCTAssertEqual(store.activeTasks[0].status, .needsInput)

        mockWS.enqueueIncoming(.text(#"{"type":"task","task_id":"task-1","title":"重构协议测试","status":"done","summary":"全部通过"}"#))
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertEqual(store.activeTasks.first?.status, .done)

        // Auto-dismisses cleanly leaving zero clutter
        try await Task.sleep(for: .milliseconds(150))
        XCTAssertTrue(store.activeTasks.isEmpty)

        // Disconnect clears lingering active tasks so stale running indicators never remain
        mockWS.enqueueIncoming(.text(#"{"type":"task","task_id":"task-2","title":"长任务","status":"running"}"#))
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertEqual(store.activeTasks.count, 1)

        controller.disconnect()
        XCTAssertTrue(store.activeTasks.isEmpty)
    }

    @MainActor
    func testLiveSessionControllerReconnectsAfterDrop() async throws {
        let store = makeIsolatedStore()
        let firstWS = MockWebSocketConnection()
        let secondWS = MockWebSocketConnection()
        let mockAudio = MockAudioEngine()

        let controller = LiveDuplexSessionController(
            store: store,
            audioEngine: mockAudio,
            transportFactory: MockWebSocketFactory(connections: [firstWS, secondWS]),
            pingIntervalSeconds: 0,
            maxBackoffSeconds: 0.1
        )
        store.sessionController = controller
        controller.connect(to: AppEndpointConfig())

        try await Task.sleep(for: .milliseconds(30))
        XCTAssertTrue(controller.isConnected)

        // Drop first connection -> controller should reconnect automatically to secondWS
        firstWS.failIncoming(URLError(.networkConnectionLost))
        try await Task.sleep(for: .milliseconds(250))

        secondWS.enqueueIncoming(.text(#"{"type":"session","session_id":"reconnected","ready":true,"phase":"ready","state":"idle","tts_speed":1.0,"models":{}}"#))
        try await Task.sleep(for: .milliseconds(50))

        XCTAssertTrue(controller.isConnected)
        XCTAssertTrue(controller.isSessionReady)
        XCTAssertEqual(controller.activeSessionID, "reconnected")
        XCTAssertTrue(firstWS.isClosed)

        controller.disconnect()
    }

    @MainActor
    func testReconnectAfterBargeInResetsSubtitleTurnFloorAndHandlesTaskProactiveTurn() async throws {
        let store = makeIsolatedStore()
        let firstWS = MockWebSocketConnection()
        let secondWS = MockWebSocketConnection()
        let mockAudio = MockAudioEngine()

        let controller = LiveDuplexSessionController(
            store: store,
            audioEngine: mockAudio,
            transportFactory: MockWebSocketFactory(connections: [firstWS, secondWS]),
            pingIntervalSeconds: 0,
            maxBackoffSeconds: 0.1
        )
        store.sessionController = controller
        controller.connect(to: AppEndpointConfig())

        try await Task.sleep(for: .milliseconds(30))
        firstWS.enqueueIncoming(.text(#"{"type":"session","session_id":"s1","ready":true,"phase":"ready","state":"idle","tts_speed":1.0,"models":{}}"#))
        // Raise CompanionStore.minAllowedTurnId to 5 via audio_clear before reconnect
        firstWS.enqueueIncoming(.text(#"{"type":"audio_clear","turn_id":4,"new_turn_id":5,"reason":"jev_barge_in"}"#))
        try await Task.sleep(for: .milliseconds(40))

        // Drop WS -> reconnect to fresh server session starting again at turn_id = 1
        firstWS.failIncoming(URLError(.networkConnectionLost))
        try await Task.sleep(for: .milliseconds(250))

        secondWS.enqueueIncoming(.text(#"{"type":"session","session_id":"s2","ready":true,"phase":"ready","state":"idle","tts_speed":1.0,"models":{}}"#))
        // Unsolicited task completion + proactive speech on turn_id = 1
        secondWS.enqueueIncoming(.text(#"{"type":"task","task_id":"ord-3","title":"Neon 构建","status":"done","summary":"测试全部通过","turn_id":1}"#))
        secondWS.enqueueIncoming(.text(#"{"type":"state","state":"speaking","turn_id":1,"reason":"tts_first_audio"}"#))
        secondWS.enqueueIncoming(.text(#"{"type":"transcript","turn_id":1,"role":"assistant","text":"构建已完成，测试全部通过。","final":true}"#))
        secondWS.enqueueIncoming(.text(#"{"type":"subtitle","turn_id":1,"seq":1,"clause_id":1,"text":"构建已完成，测试全部通过。"}"#))
        let pcm = DuplexBinaryProtocol.float32ToPCM16Data([Float](repeating: 0.25, count: 480))
        let frameData = DuplexBinaryProtocol.encodeTTSAudioFrame(turnId: 1, seq: 1, sampleRate: 24_000, pcm16Data: pcm)
        secondWS.enqueueIncoming(.binary(frameData))
        secondWS.enqueueIncoming(.text(#"{"type":"tts_done","turn_id":1,"cancelled":false}"#))

        try await Task.sleep(for: .milliseconds(80))

        XCTAssertEqual(store.activeTasks.first?.title, "Neon 构建")
        XCTAssertEqual(store.activeTasks.first?.status, .done)
        XCTAssertEqual(store.duplexState, .speaking)
        // Audio scheduled for turn_id = 1 despite pre-reconnect minAllowedTurnId = 5
        XCTAssertEqual(mockAudio.scheduledFrames.count, 1)
        XCTAssertEqual(mockAudio.scheduledFrames[0].frame.turnId, 1)

        // Simulate playback starting -> right-edge subtitle MUST appear (not dropped by stale minAllowedTurnId!)
        let gen = mockAudio.scheduledFrames[0].generation
        mockAudio.simulateChunkStarted(turnId: 1, seq: 1, generation: gen)
        XCTAssertEqual(store.currentSubtitle?.text, "构建已完成，测试全部通过。")
        XCTAssertTrue(store.isSubtitleVisible)

        // Simulate playback finishing -> sends playback_done for turn 1
        mockAudio.simulateChunkFinished(turnId: 1, seq: 1, generation: gen)
        try await Task.sleep(for: .milliseconds(40))
        let sentPlaybackDone = secondWS.sentMessages.contains { msg in
            guard case .text(let s) = msg,
                  let obj = try? JSONSerialization.jsonObject(with: Data(s.utf8)) as? [String: Any]
            else { return false }
            return (obj["type"] as? String) == "playback_done" && (obj["turn_id"] as? Int) == 1
        }
        XCTAssertTrue(sentPlaybackDone)

        controller.disconnect()
    }

    @MainActor
    func testNonisolatedBackgroundAudioAndProcessCallbacksExecuteWithoutMainActorTrap() async throws {
        // Regression test for Swift 6 EXC_BREAKPOINT (_dispatch_assert_queue_fail):
        // CoreAudio calls installTap & scheduleBuffer completions on background real-time queues,
        // and Foundation calls Process.terminationHandler on a background GCD queue.
        let engine = AVDuplexAudioEngine()
        let finishExp = expectation(description: "buffer completion hopped back to MainActor")
        var finishedArgs: (Int, Int, UInt64)?
        engine.onChunkPlaybackFinished = { turnId, seq, gen in
            finishedArgs = (turnId, seq, gen)
            finishExp.fulfill()
        }

        let tapBlock = engine.makeLiveInputTapBlock()
        let completionBlock = AVDuplexAudioEngine.makeBufferCompletionHandler(
            engine: engine,
            turnId: 7,
            seq: 3,
            generation: 1
        )

        let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 48_000,
            channels: 1,
            interleaved: false
        )!
        let pcmBuffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 1024)!
        pcmBuffer.frameLength = 1024
        let dummyTime = AVAudioTime(sampleTime: 0, atRate: 48_000)

        let tapDone = expectation(description: "tap block executed on background queue")
        let bgQueue = DispatchQueue.global(qos: .userInteractive)
        bgQueue.async {
            // Must NOT crash with _dispatch_assert_queue_fail on background queue!
            tapBlock(pcmBuffer, dummyTime)
            completionBlock(.dataPlayedBack)
            tapDone.fulfill()
        }

        await fulfillment(of: [tapDone, finishExp], timeout: 2.0)
        XCTAssertEqual(finishedArgs?.0, 7)
        XCTAssertEqual(finishedArgs?.1, 3)
        XCTAssertEqual(finishedArgs?.2, 1)

        // Verify Process.terminationHandler and onMicPCMFrame callbacks also execute safely off-MainActor
        let store = makeIsolatedStore()
        let backendManager = BackendProcessManager(store: store)
        let termHandler = BackendProcessManager.makeTerminationHandler(manager: backendManager)

        let controller = LiveDuplexSessionController(
            store: store,
            audioEngine: MockAudioEngine(),
            transportFactory: MockWebSocketFactory(connections: []),
            pingIntervalSeconds: 0
        )
        let micHandler = LiveDuplexSessionController.makeMicFrameHandler(controller: controller)

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/true")
        let procDone = expectation(description: "process termination handler ran on background queue")
        proc.terminationHandler = { terminated in
            termHandler(terminated)
            micHandler(Data(repeating: 0, count: 160), 0.1)
            procDone.fulfill()
        }
        try proc.run()
        await fulfillment(of: [procDone], timeout: 2.0)
        proc.waitUntilExit()
    }

    @MainActor
    func testRemoteEndpointSkipsLocalBackendAndSwitchesWebSocketCleanly() async throws {
        let store = makeIsolatedStore()
        let localEndpoint = AppEndpointConfig(host: "127.0.0.1", port: 8765)
        let remoteEndpoint = AppEndpointConfig(host: "192.168.1.100", port: 8765)

        // BackendProcessManager must never manage a local backend for non-loopback hosts
        let backendManager = BackendProcessManager(endpoint: remoteEndpoint, store: store)
        XCTAssertFalse(backendManager.shouldManageLocalBackend)
        backendManager.restartManagedBackend()
        XCTAssertFalse(store.backendManagedByApp)
        backendManager.stopMonitoring()

        // Switching endpoints on LiveDuplexSessionController cleanly closes old WS and connects to remote URL
        let localWS = MockWebSocketConnection()
        let remoteWS = MockWebSocketConnection()
        let factory = MockWebSocketFactory(connections: [localWS, remoteWS])
        let mockAudio = MockAudioEngine()
        let controller = LiveDuplexSessionController(
            store: store,
            audioEngine: mockAudio,
            transportFactory: factory,
            pingIntervalSeconds: 0,
            maxBackoffSeconds: 0.1
        )
        store.sessionController = controller

        controller.connect(to: localEndpoint)
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertTrue(controller.isConnected)
        XCTAssertEqual(factory.requestedURLs.last?.absoluteString, "ws://127.0.0.1:8765/ws/duplex")

        controller.connect(to: remoteEndpoint)
        try await Task.sleep(for: .milliseconds(40))
        XCTAssertTrue(localWS.isClosed)
        XCTAssertTrue(controller.isConnected)
        XCTAssertEqual(factory.requestedURLs.last?.absoluteString, "ws://192.168.1.100:8765/ws/duplex")

        remoteWS.enqueueIncoming(.text(#"{"type":"session","session_id":"remote-1","ready":true,"phase":"ready","state":"idle","tts_speed":1.35,"models":{}}"#))
        try await Task.sleep(for: .milliseconds(40))
        XCTAssertTrue(controller.isSessionReady)
        XCTAssertEqual(store.ttsSpeed, 1.35, accuracy: 0.001)

        controller.disconnect()
    }

    @MainActor
    func testAlwaysOnAutoRestoresMicOnSessionReadyAndReconnectButRespectsExplicitMute() async throws {
        let store = makeIsolatedStore()
        store.setStandbyMode(.alwaysOn, announce: false)
        XCTAssertTrue(store.isMicActive)

        let ws1 = MockWebSocketConnection()
        let ws2 = MockWebSocketConnection()
        let ws3 = MockWebSocketConnection()
        let mockAudio = MockAudioEngine()
        let controller = LiveDuplexSessionController(
            store: store,
            audioEngine: mockAudio,
            transportFactory: MockWebSocketFactory(connections: [ws1, ws2, ws3]),
            pingIntervalSeconds: 0,
            maxBackoffSeconds: 0.08,
            micStartRetryDelaySeconds: 0.01
        )
        store.sessionController = controller

        // Connect without pre-calling setMicrophoneActive -> v1 `session` with `session_id` must auto-attach mic capture
        controller.connect(to: AppEndpointConfig())
        try await Task.sleep(for: .milliseconds(30))
        ws1.enqueueIncoming(.text(#"{"type":"session","session_id":"s1","ready":true,"phase":"ready","state":"idle","tts_speed":1.0,"models":{}}"#))
        try await Task.sleep(for: .milliseconds(50))

        XCTAssertTrue(controller.isCapturingAudio)
        XCTAssertTrue(mockAudio.isMicStarted)
        XCTAssertTrue(store.isMicActive)

        let chunk1 = Data(repeating: 0x22, count: 640)
        mockAudio.simulateMicFrame(chunk1, energy: 0.4)
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertTrue(ws1.sentMessages.contains(.binary(chunk1)))

        // Simulate capture dropping + WS disconnecting -> reconnect must re-attach mic and stream to ws2
        mockAudio.stopMicCapture()
        XCTAssertFalse(controller.isCapturingAudio)
        ws1.failIncoming(URLError(.networkConnectionLost))
        try await Task.sleep(for: .milliseconds(160))

        ws2.enqueueIncoming(.text(#"{"type":"session","session_id":"s2","ready":true,"phase":"ready","state":"idle","tts_speed":1.0,"models":{}}"#))
        try await Task.sleep(for: .milliseconds(50))
        XCTAssertTrue(controller.isCapturingAudio)
        XCTAssertTrue(mockAudio.isMicStarted)

        let chunk2 = Data(repeating: 0x33, count: 640)
        mockAudio.simulateMicFrame(chunk2, energy: 0.5)
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertTrue(ws2.sentMessages.contains(.binary(chunk2)))

        // Explicit user mute in Always-On mode must NOT be overridden on subsequent reconnect
        store.toggleMicrophoneListening()
        XCTAssertFalse(store.isMicActive)
        XCTAssertTrue(store.userExplicitlyMuted)
        XCTAssertFalse(controller.isCapturingAudio)

        ws2.failIncoming(URLError(.networkConnectionLost))
        try await Task.sleep(for: .milliseconds(160))
        ws3.enqueueIncoming(.text(#"{"type":"session","session_id":"s3","ready":true,"phase":"ready","state":"idle","tts_speed":1.0,"models":{}}"#))
        try await Task.sleep(for: .milliseconds(50))

        XCTAssertFalse(store.isMicActive)
        XCTAssertFalse(controller.isCapturingAudio)
        XCTAssertFalse(mockAudio.isMicStarted)

        controller.disconnect()
    }

    @MainActor
    func testUndeterminedPermissionPromptSurvivesSessionReadyAndRecoversOnAllow() async throws {
        let store = makeIsolatedStore()
        store.setStandbyMode(.alwaysOn, announce: false)

        let ws = MockWebSocketConnection()
        let mockAudio = MockAudioEngine()
        mockAudio.authorizationStatusOverride = .notDetermined
        mockAudio.deferPermissionPrompt = true

        let controller = LiveDuplexSessionController(
            store: store,
            audioEngine: mockAudio,
            transportFactory: MockWebSocketFactory(connections: [ws]),
            pingIntervalSeconds: 0,
            micStartRetryDelaySeconds: 0.01
        )
        store.sessionController = controller

        controller.connect(to: AppEndpointConfig())
        controller.setMicrophoneActive(true)
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertEqual(mockAudio.permissionRequestCount, 1)
        XCTAssertFalse(controller.isCapturingAudio)

        // v1 `session` arrives while user has not clicked Allow yet -> must not cancel or double-prompt
        ws.enqueueIncoming(.text(#"{"type":"session","session_id":"perm-1","ready":true,"phase":"ready","state":"idle","tts_speed":1.0,"models":{}}"#))
        try await Task.sleep(for: .milliseconds(40))
        XCTAssertEqual(mockAudio.permissionRequestCount, 1)
        XCTAssertFalse(controller.isCapturingAudio)

        // User clicks Allow -> mic capture attaches immediately and frames stream to WS
        mockAudio.resolveDeferredPermission(true)
        try await Task.sleep(for: .milliseconds(50))

        XCTAssertTrue(controller.isCapturingAudio)
        XCTAssertTrue(mockAudio.isMicStarted)
        XCTAssertTrue(store.isMicActive)
        XCTAssertFalse(store.isMicrophonePermissionDenied)

        let chunk = Data(repeating: 0x44, count: 640)
        mockAudio.simulateMicFrame(chunk, energy: 0.6)
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertTrue(ws.sentMessages.contains(.binary(chunk)))

        controller.disconnect()
    }

    @MainActor
    func testTransientStartFailureRetriesAndLaterPermissionGrantAutoRecovers() async throws {
        let store = makeIsolatedStore()
        store.setStandbyMode(.alwaysOn, announce: false)

        let ws = MockWebSocketConnection()
        let mockAudio = MockAudioEngine()
        mockAudio.permissionGranted = false

        let controller = LiveDuplexSessionController(
            store: store,
            audioEngine: mockAudio,
            transportFactory: MockWebSocketFactory(connections: [ws]),
            pingIntervalSeconds: 0,
            micStartRetryDelaySeconds: 0.01,
            micStartMaxAttempts: 3
        )
        store.sessionController = controller
        controller.connect(to: AppEndpointConfig())
        controller.setMicrophoneActive(true)
        try await Task.sleep(for: .milliseconds(40))

        XCTAssertTrue(store.isMicrophonePermissionDenied)
        XCTAssertFalse(store.isMicActive)
        XCTAssertTrue(store.shouldAutoRestoreListening)
        XCTAssertFalse(controller.isCapturingAudio)

        // v1 `session` while still denied stays quiet without looping permission requests
        let requestsBeforeReady = mockAudio.permissionRequestCount
        ws.enqueueIncoming(.text(#"{"type":"session","session_id":"perm-2","ready":true,"phase":"ready","state":"idle","tts_speed":1.0,"models":{}}"#))
        try await Task.sleep(for: .milliseconds(40))
        XCTAssertEqual(mockAudio.permissionRequestCount, requestsBeforeReady)
        XCTAssertTrue(store.isMicrophonePermissionDenied)

        // User grants permission in System Settings, and first CoreAudio start transiently fails
        mockAudio.permissionGranted = true
        mockAudio.startMicErrors = [DuplexAudioEngineError.noInputDevice]
        controller.reconcileMicrophoneState(allowPermissionPrompt: false)
        try await Task.sleep(for: .milliseconds(80))

        // Retried automatically and recovered both store.isMicActive and audio capture
        XCTAssertFalse(store.isMicrophonePermissionDenied)
        XCTAssertTrue(store.isMicActive)
        XCTAssertTrue(controller.isCapturingAudio)
        XCTAssertTrue(mockAudio.isMicStarted)
        XCTAssertEqual(mockAudio.startMicAttemptCount, 2)

        controller.disconnect()
    }

    // MARK: - 5. BackendProcessManager v1 GET /health & `afterslowly start` Fallback

    @MainActor
    func testBackendProcessManagerPollsV1HealthEndpointAndResolvesAfterslowlyStartFallback() async throws {
        final class MockHealthURLProtocol: URLProtocol, @unchecked Sendable {
            nonisolated(unsafe) static var requestedPaths: [String] = []
            nonisolated(unsafe) static var responseJSON: Data = Data()

            override class func canInit(with request: URLRequest) -> Bool { true }
            override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

            override func startLoading() {
                if let path = request.url?.path {
                    Self.requestedPaths.append(path)
                }
                let http = HTTPURLResponse(
                    url: request.url!,
                    statusCode: 200,
                    httpVersion: "HTTP/1.1",
                    headerFields: ["Content-Type": "application/json"]
                )!
                client?.urlProtocol(self, didReceive: http, cacheStoragePolicy: .notAllowed)
                client?.urlProtocol(self, didLoad: Self.responseJSON)
                client?.urlProtocolDidFinishLoading(self)
            }

            override func stopLoading() {}
        }

        MockHealthURLProtocol.requestedPaths = []
        MockHealthURLProtocol.responseJSON = Data("""
        {
          "ok": true,
          "ready": true,
          "phase": "ready",
          "version": "1",
          "audio": { "in_hz": 16000, "out_hz": 24000 },
          "tts_speed": 1.3,
          "active_sessions": 1,
          "active_tasks": 2,
          "models": {
            "asr": "remote-http",
            "turn_detector": "remote-http",
            "tts": "remote-http",
            "agent": "openai-compatible"
          }
        }
        """.utf8)

        let cfg = URLSessionConfiguration.ephemeral
        cfg.protocolClasses = [MockHealthURLProtocol.self]
        let mockSession = URLSession(configuration: cfg)

        let store = makeIsolatedStore()
        let manager = BackendProcessManager(
            endpoint: AppEndpointConfig(host: "127.0.0.1", port: 8765),
            store: store,
            session: mockSession
        )
        let ok = await manager.pollHealthOnce()
        XCTAssertTrue(ok)
        XCTAssertEqual(MockHealthURLProtocol.requestedPaths, ["/health"])
        XCTAssertEqual(store.backendPhase, .ready)
        XCTAssertEqual(store.models["turn_detector"], "remote-http")
        XCTAssertEqual(store.activeSessions, 1)
        XCTAssertEqual(store.reportedActiveTasks, 2)
        XCTAssertEqual(store.ttsSpeed, 1.3, accuracy: 0.001)

        // Verify fallback launch command resolves `afterslowly start` (never legacy backend.server / run_server.sh)
        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("afterslowly-launch-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let venvBin = tempRoot.appendingPathComponent(".venv/bin", isDirectory: true)
        let instanceDir = tempRoot.appendingPathComponent(".duplex-voice", isDirectory: true)
        try FileManager.default.createDirectory(at: venvBin, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: instanceDir, withIntermediateDirectories: true)

        let fakeCLI = venvBin.appendingPathComponent("afterslowly")
        try "#!/bin/sh\nexit 0\n".write(to: fakeCLI, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: fakeCLI.path)
        try "{}".write(to: instanceDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)

        let isolatedSuite = "com.duplexvoice.launchcmd.tests.\(UUID().uuidString)"
        let isolatedDefaults = UserDefaults(suiteName: isolatedSuite)!
        isolatedDefaults.removePersistentDomain(forName: isolatedSuite)
        let isolatedHome = tempRoot.appendingPathComponent("empty-home", isDirectory: true)
        try FileManager.default.createDirectory(at: isolatedHome, withIntermediateDirectories: true)

        let cmd = try XCTUnwrap(
            BackendProcessManager.resolveLaunchCommand(
                endpoint: AppEndpointConfig(host: "127.0.0.1", port: 8765),
                projectRoot: tempRoot,
                defaults: isolatedDefaults,
                environment: ["XDG_CONFIG_HOME": tempRoot.appendingPathComponent("empty-xdg").path],
                homeDirectory: isolatedHome
            )
        )
        XCTAssertEqual(cmd.executableURL.lastPathComponent, "afterslowly")
        XCTAssertEqual(cmd.arguments, ["start", "--host", "127.0.0.1", "--port", "8765"])
        XCTAssertEqual(cmd.workingDirectory?.standardizedFileURL, instanceDir.standardizedFileURL)
        XCTAssertFalse(cmd.arguments.joined(separator: " ").contains("backend.server"))
        XCTAssertFalse(cmd.executableURL.path.contains("run_server.sh"))
    }

    @MainActor
    func testMuteWhileSpeakingImmediatelyStopsPlaybackAndSendsCancelWithoutResettingHistory() async throws {
        let store = makeIsolatedStore()
        let mockWS = MockWebSocketConnection()
        let mockAudio = MockAudioEngine()
        let controller = LiveDuplexSessionController(
            store: store,
            audioEngine: mockAudio,
            transportFactory: MockWebSocketFactory(connections: [mockWS]),
            pingIntervalSeconds: 0
        )
        store.sessionController = controller
        controller.connect(to: AppEndpointConfig())
        try await Task.sleep(for: .milliseconds(30))

        mockWS.enqueueIncoming(.text(#"{"type":"session","session_id":"s-cancel","ready":true,"phase":"ready","state":"idle","tts_speed":1.2,"models":{}}"#))
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertEqual(store.backendPhase, .ready)

        // Default always-on mode is already listening and capturing audio once ready
        XCTAssertTrue(store.isMicActive)
        XCTAssertTrue(controller.isCapturingAudio)

        // Assistant starts speaking turn 1 with audio scheduled + subtitle displayed
        mockWS.enqueueIncoming(.text(#"{"type":"transcript","turn_id":1,"role":"user","text":"帮我介绍一下今天安排","final":true}"#))
        mockWS.enqueueIncoming(.text(#"{"type":"state","state":"speaking","turn_id":1,"reason":"tts_first_audio"}"#))
        mockWS.enqueueIncoming(.text(#"{"type":"subtitle","turn_id":1,"seq":1,"clause_id":1,"text":"今天上午有两个会议。"}"#))
        let chunk = DuplexBinaryProtocol.encodeTTSAudioFrame(
            turnId: 1, seq: 1, sampleRate: 24_000,
            pcm16Data: DuplexBinaryProtocol.float32ToPCM16Data([Float](repeating: 0.3, count: 480))
        )
        mockWS.enqueueIncoming(.binary(chunk))
        try await Task.sleep(for: .milliseconds(40))

        let activeGen = try XCTUnwrap(mockAudio.scheduledFrames.first?.generation)
        mockAudio.simulateChunkStarted(turnId: 1, seq: 1, generation: activeGen)
        XCTAssertEqual(store.duplexState, .speaking)
        XCTAssertTrue(store.isSubtitleVisible)
        XCTAssertTrue(controller.hasActivePlayback)
        let clearsBeforeMute = mockAudio.clearedGenerations.count

        // Press ⌥Space to mute mid-speech -> must stop playback immediately & send {"type":"cancel"} (NOT reset!)
        store.toggleMicrophoneListening()
        try await Task.sleep(for: .milliseconds(40))

        XCTAssertFalse(store.isMicActive)
        XCTAssertFalse(controller.isCapturingAudio)
        XCTAssertFalse(controller.hasActivePlayback)
        XCTAssertEqual(store.duplexState, .idle)
        XCTAssertEqual(store.outputEnergy, 0)
        XCTAssertFalse(store.isSubtitleVisible)
        XCTAssertGreaterThan(mockAudio.clearedGenerations.count, clearsBeforeMute)
        XCTAssertNotEqual(mockAudio.clearedGenerations.last, activeGen, "Playback generation must advance on mute cancel")

        // Conversation history must NOT be wiped
        XCTAssertEqual(store.lastFinalUserTranscript, "帮我介绍一下今天安排")

        let sentCancel = mockWS.sentMessages.contains { msg in
            guard case .text(let s) = msg,
                  let obj = try? JSONSerialization.jsonObject(with: Data(s.utf8)) as? [String: Any]
            else { return false }
            return (obj["type"] as? String) == "cancel"
        }
        let sentReset = mockWS.sentMessages.contains { msg in
            guard case .text(let s) = msg,
                  let obj = try? JSONSerialization.jsonObject(with: Data(s.utf8)) as? [String: Any]
            else { return false }
            return (obj["type"] as? String) == "reset"
        }
        XCTAssertTrue(sentCancel, "Muting while speaking must emit v1 {\"type\":\"cancel\"}")
        XCTAssertFalse(sentReset, "Muting must NOT reset conversation history")

        // Flushed completion callback from old generation must NOT emit playback_done
        mockAudio.simulateChunkFinished(turnId: 1, seq: 1, generation: activeGen)
        try await Task.sleep(for: .milliseconds(30))
        let sentPlaybackDone = mockWS.sentMessages.contains { msg in
            if case .text(let s) = msg { return s.contains("playback_done") }
            return false
        }
        XCTAssertFalse(sentPlaybackDone)

        controller.disconnect()
    }

    @MainActor
    func testReconnectBackoffPreservedOnBackendLoadFailedAndThrottlesToastStorm() async throws {
        let store = makeIsolatedStore()
        store.backendLoadFailedToastThrottleSeconds = 30.0

        // 1. Verify exact default steep backoff schedule: 5s -> 15s -> 30s -> 30s
        let defaultBackoffController = LiveDuplexSessionController(
            store: store,
            audioEngine: MockAudioEngine(),
            transportFactory: MockWebSocketFactory(connections: []),
            pingIntervalSeconds: 0
        )
        XCTAssertEqual(defaultBackoffController.reconnectDelaySeconds(forAttempt: 1, backendLoadFailedAttempt: 1), 5.0, accuracy: 0.001)
        XCTAssertEqual(defaultBackoffController.reconnectDelaySeconds(forAttempt: 2, backendLoadFailedAttempt: 2), 15.0, accuracy: 0.001)
        XCTAssertEqual(defaultBackoffController.reconnectDelaySeconds(forAttempt: 3, backendLoadFailedAttempt: 3), 30.0, accuracy: 0.001)
        XCTAssertEqual(defaultBackoffController.reconnectDelaySeconds(forAttempt: 4, backendLoadFailedAttempt: 4), 30.0, accuracy: 0.001)

        // 2. End-to-end: WS opens successfully, sends BACKEND_LOAD_FAILED, closes immediately -> attempt MUST NOT reset to 0!
        let ws1 = MockWebSocketConnection()
        let ws2 = MockWebSocketConnection()
        let ws3 = MockWebSocketConnection()
        ws1.enqueueIncoming(.text(#"{"type":"error","code":"BACKEND_LOAD_FAILED","message":"Missing API key","recoverable":false}"#))
        ws1.failIncoming(URLError(.networkConnectionLost))
        ws2.enqueueIncoming(.text(#"{"type":"error","code":"BACKEND_LOAD_FAILED","message":"Missing API key","recoverable":false}"#))
        ws2.failIncoming(URLError(.networkConnectionLost))

        let controller = LiveDuplexSessionController(
            store: store,
            audioEngine: MockAudioEngine(),
            transportFactory: MockWebSocketFactory(connections: [ws1, ws2, ws3]),
            pingIntervalSeconds: 0,
            maxBackoffSeconds: 0.08,
            backendLoadFailedBackoffSeconds: [0.03, 0.06, 0.12]
        )
        store.sessionController = controller
        controller.connect(to: AppEndpointConfig())

        // After ws1 fails and backs off, ws2 fails and increments consecutiveBackendLoadFailures -> 2, then opens ws3
        await waitUntil(timeoutSeconds: 3.0) {
            controller.consecutiveBackendLoadFailures >= 2
                && controller.consecutiveReconnectAttempts >= 2
                && controller.isConnected
                && store.ephemeralNotice != nil
        }
        XCTAssertGreaterThanOrEqual(controller.consecutiveBackendLoadFailures, 2)
        XCTAssertGreaterThanOrEqual(controller.consecutiveReconnectAttempts, 2)

        // Repeated BACKEND_LOAD_FAILED must keep a single throttled notice (same UUID, no toast storm)
        let firstNoticeID = store.ephemeralNotice?.id
        XCTAssertNotNil(firstNoticeID)
        store.applyServerError(code: "BACKEND_LOAD_FAILED", message: "Missing API key", recoverable: false)
        XCTAssertEqual(store.ephemeralNotice?.id, firstNoticeID, "Repeated BACKEND_LOAD_FAILED must be throttled")

        // Once ws3 receives session(ready: true), backoff counters reset cleanly to 0
        ws3.enqueueIncoming(.text(#"{"type":"session","session_id":"recovered","ready":true,"phase":"ready","state":"idle","tts_speed":1.2,"models":{}}"#))
        await waitUntil(timeoutSeconds: 2.5) {
            controller.isSessionReady
                && controller.consecutiveReconnectAttempts == 0
                && controller.consecutiveBackendLoadFailures == 0
        }
        XCTAssertTrue(controller.isSessionReady)
        XCTAssertEqual(controller.consecutiveReconnectAttempts, 0)
        XCTAssertEqual(controller.consecutiveBackendLoadFailures, 0)

        controller.disconnect()
    }

    @MainActor
    func testMarkOfflineIfNotStartingPreservesExistingErrorUntilHealthSucceeds() async throws {
        final class ToggleHealthURLProtocol: URLProtocol, @unchecked Sendable {
            nonisolated(unsafe) static var shouldSucceed: Bool = false
            nonisolated(unsafe) static var responseJSON: Data = Data()

            override class func canInit(with request: URLRequest) -> Bool { true }
            override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

            override func startLoading() {
                if !Self.shouldSucceed {
                    client?.urlProtocol(self, didFailWithError: URLError(.cannotConnectToHost))
                    return
                }
                let http = HTTPURLResponse(
                    url: request.url!,
                    statusCode: 200,
                    httpVersion: "HTTP/1.1",
                    headerFields: ["Content-Type": "application/json"]
                )!
                client?.urlProtocol(self, didReceive: http, cacheStoragePolicy: .notAllowed)
                client?.urlProtocol(self, didLoad: Self.responseJSON)
                client?.urlProtocolDidFinishLoading(self)
            }

            override func stopLoading() {}
        }

        ToggleHealthURLProtocol.shouldSucceed = false
        ToggleHealthURLProtocol.responseJSON = Data("""
        {
          "ok": true,
          "ready": true,
          "phase": "ready",
          "version": "1",
          "audio": { "in_hz": 16000, "out_hz": 24000 },
          "tts_speed": 1.2,
          "active_sessions": 0,
          "active_tasks": 0,
          "models": {}
        }
        """.utf8)

        let cfg = URLSessionConfiguration.ephemeral
        cfg.protocolClasses = [ToggleHealthURLProtocol.self]
        let mockSession = URLSession(configuration: cfg)

        let store = makeIsolatedStore()
        store.backendPhase = .error("服务异常退出 (code 2)")
        let manager = BackendProcessManager(endpoint: .defaultLocal, store: store, session: mockSession)

        // Failed /health poll MUST NOT swallow .error back into .disconnected
        let ok1 = await manager.pollHealthOnce()
        XCTAssertFalse(ok1)
        XCTAssertEqual(store.backendPhase, .error("服务异常退出 (code 2)"))

        // Direct call to markOfflineIfNotStarting also preserves .error
        manager.markOfflineIfNotStarting()
        XCTAssertEqual(store.backendPhase, .error("服务异常退出 (code 2)"))

        // Successful /health recovery clears .error -> .ready
        ToggleHealthURLProtocol.shouldSucceed = true
        let ok2 = await manager.pollHealthOnce()
        XCTAssertTrue(ok2)
        XCTAssertEqual(store.backendPhase, .ready)
    }

    @MainActor
    func testActiveInstanceDiscoveryPriorityBinaryResolutionAndRuntimeLogFallback() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("afterslowly-discovery-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: root) }

        let envDir = root.appendingPathComponent("env-instance", isDirectory: true)
        let defaultsDir = root.appendingPathComponent("defaults-instance", isDirectory: true)
        let pointerDir = root.appendingPathComponent("pointer-instance", isDirectory: true)
        let repoDir = root.appendingPathComponent("repo", isDirectory: true)
        let dotDuplexDir = repoDir.appendingPathComponent(".duplex-voice", isDirectory: true)
        let fakeHome = root.appendingPathComponent("home", isDirectory: true)
        let xdgDir = root.appendingPathComponent("xdg", isDirectory: true)
        let pointerFile = xdgDir.appendingPathComponent("afterslowly/active-instance", isDirectory: false)
        let localBinDir = fakeHome.appendingPathComponent(".local/bin", isDirectory: true)
        let pointerLogsDir = pointerDir.appendingPathComponent("logs", isDirectory: true)

        for dir in [envDir, defaultsDir, pointerDir, dotDuplexDir, localBinDir, pointerLogsDir, pointerFile.deletingLastPathComponent()] {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        try "{}".write(to: dotDuplexDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "\(pointerDir.path)\n".write(to: pointerFile, atomically: true, encoding: .utf8)
        let runtimeLog = pointerLogsDir.appendingPathComponent("runtime.log")
        try "started\n".write(to: runtimeLog, atomically: true, encoding: .utf8)

        let localCLI = localBinDir.appendingPathComponent("afterslowly")
        try "#!/bin/sh\nexit 0\n".write(to: localCLI, atomically: true, encoding: .utf8)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: localCLI.path)

        let suiteName = "com.duplexvoice.discovery.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defaults.removePersistentDomain(forName: suiteName)

        // 1. AFTERSLOWLY_INSTANCE_DIR beats DUPLEX_INSTANCE_DIR, defaults, pointer, and repo
        defaults.set(defaultsDir.path, forKey: BackendProcessManager.instanceDirDefaultsKey)
        let resolved1 = BackendProcessManager.resolveInstanceDirectory(
            projectRoot: repoDir,
            defaults: defaults,
            environment: [
                "AFTERSLOWLY_INSTANCE_DIR": envDir.path,
                "DUPLEX_INSTANCE_DIR": pointerDir.path,
                "XDG_CONFIG_HOME": xdgDir.path,
            ],
            homeDirectory: fakeHome
        )
        XCTAssertEqual(resolved1?.standardizedFileURL, envDir.standardizedFileURL)

        // 2. UserDefaults override beats active-instance pointer
        let resolved2 = BackendProcessManager.resolveInstanceDirectory(
            projectRoot: repoDir,
            defaults: defaults,
            environment: ["XDG_CONFIG_HOME": xdgDir.path],
            homeDirectory: fakeHome
        )
        XCTAssertEqual(resolved2?.standardizedFileURL, defaultsDir.standardizedFileURL)

        // 3. active-instance pointer (respecting XDG_CONFIG_HOME) beats <repo>/.duplex-voice
        defaults.removeObject(forKey: BackendProcessManager.instanceDirDefaultsKey)
        let resolved3 = BackendProcessManager.resolveInstanceDirectory(
            projectRoot: repoDir,
            defaults: defaults,
            environment: ["XDG_CONFIG_HOME": xdgDir.path],
            homeDirectory: fakeHome
        )
        XCTAssertEqual(resolved3?.standardizedFileURL, pointerDir.standardizedFileURL)

        // 4. ~/.local/bin/afterslowly resolved cleanly when no .venv exists
        let launchCmd = try XCTUnwrap(
            BackendProcessManager.resolveLaunchCommand(
                endpoint: .defaultLocal,
                projectRoot: repoDir,
                defaults: defaults,
                environment: ["XDG_CONFIG_HOME": xdgDir.path, "PATH": "/usr/bin:/bin"],
                homeDirectory: fakeHome
            )
        )
        XCTAssertEqual(launchCmd.executableURL.standardizedFileURL, localCLI.standardizedFileURL)
        XCTAssertEqual(launchCmd.workingDirectory?.standardizedFileURL, pointerDir.standardizedFileURL)

        // 5. CLI-started daemon falls back to <active-instance>/logs/runtime.log
        let resolvedLog = BackendProcessManager.resolveRuntimeLogURL(
            appManagedLogPath: nil,
            backendManagedByApp: false,
            projectRoot: repoDir,
            defaults: defaults,
            environment: ["XDG_CONFIG_HOME": xdgDir.path],
            homeDirectory: fakeHome
        )
        XCTAssertEqual(resolvedLog?.standardizedFileURL, runtimeLog.standardizedFileURL)
    }

    @MainActor
    func testHeadphoneModeSyncsToAudioEngineAndClearsHardwareAECWarning() {
        let store = makeIsolatedStore()
        let mockAudio = MockAudioEngine()
        let controller = LiveDuplexSessionController(
            store: store,
            audioEngine: mockAudio,
            transportFactory: MockWebSocketFactory(connections: []),
            pingIntervalSeconds: 0
        )
        store.sessionController = controller

        // Speakerphone mode: VPIO failure surfaces menu bar warning
        XCTAssertFalse(store.headphoneModeEnabled)
        XCTAssertEqual(mockAudio.headphoneModeEnabled, false)
        mockAudio.onHardwareAECStatusChanged?(true)
        XCTAssertTrue(store.hardwareAECUnavailable)

        // Enabling headphone mode propagates to audio engine and clears hardware AEC warning
        store.headphoneModeEnabled = true
        XCTAssertTrue(mockAudio.headphoneModeEnabled)
        XCTAssertFalse(store.hardwareAECUnavailable)

        // Even if callback fires while headphone mode is on, warning remains suppressed
        mockAudio.onHardwareAECStatusChanged?(true)
        XCTAssertFalse(store.hardwareAECUnavailable)

        // Disabling headphone mode propagates back to audio engine
        store.headphoneModeEnabled = false
        XCTAssertFalse(mockAudio.headphoneModeEnabled)
    }

    @MainActor
    func testHotkeyManagerConflictDetectionAndPresetSwitching() {
        var registeredCalls: [(GlobalHotkeyAction, UInt32, UInt32)] = []

        // Simulate conflict specifically on Option+Space (kVK_Space + optionKey)
        let manager = GlobalHotkeyManager { action, keyCode, modifiers, _ in
            registeredCalls.append((action, keyCode, modifiers))
            if action == .toggleListening
                && keyCode == ToggleListeningHotkeyPreset.optionSpace.carbonKeyCode
                && modifiers == ToggleListeningHotkeyPreset.optionSpace.carbonModifiers
            {
                return (OSStatus(-9868), nil) // eventHotKeyExistsErr
            }
            return (noErr, nil)
        }

        let conflictResult = manager.register(togglePreset: .optionSpace) { _ in }
        XCTAssertFalse(conflictResult.toggleListeningRegistered)
        XCTAssertTrue(conflictResult.toggleStandbyModeRegistered)
        XCTAssertTrue(conflictResult.resetConversationRegistered)

        // Switching to ⌃⌥Space succeeds with updated modifiers
        let altResult = manager.register(togglePreset: .controlOptionSpace) { _ in }
        XCTAssertTrue(altResult.toggleListeningRegistered)
        XCTAssertEqual(manager.activeTogglePreset, .controlOptionSpace)

        // Switching to ⌥A succeeds with kVK_ANSI_A
        let optAResult = manager.register(togglePreset: .optionA) { _ in }
        XCTAssertTrue(optAResult.toggleListeningRegistered)
        XCTAssertEqual(manager.activeTogglePreset, .optionA)
        XCTAssertTrue(
            registeredCalls.contains(where: {
                $0.0 == .toggleListening
                    && $0.1 == ToggleListeningHotkeyPreset.optionA.carbonKeyCode
                    && $0.2 == ToggleListeningHotkeyPreset.optionA.carbonModifiers
            })
        )
    }

    @MainActor
    func testMicPermissionPreCheckAndIdleAmbientEnergyFeedback() async throws {
        let store = makeIsolatedStore()
        store.setStandbyMode(.hotkeyStandby, announce: false)
        store.backendPhase = .ready

        let ws = MockWebSocketConnection()
        let mockAudio = MockAudioEngine()
        mockAudio.authorizationStatusOverride = .denied
        mockAudio.permissionGranted = false

        let controller = LiveDuplexSessionController(
            store: store,
            audioEngine: mockAudio,
            transportFactory: MockWebSocketFactory(connections: [ws]),
            pingIntervalSeconds: 0
        )
        store.sessionController = controller

        // Denied mic permission refuses to flash "随时聆听中"
        store.toggleMicrophoneListening()
        XCTAssertFalse(store.isMicActive)
        XCTAssertTrue(store.isMicrophonePermissionDenied)
        XCTAssertNotEqual(store.ephemeralNotice?.text, "随时聆听中")

        // Authorized mic open in `.idle` still receives local mic RMS energy for ambient breathing
        mockAudio.authorizationStatusOverride = .authorized
        mockAudio.permissionGranted = true
        store.isMicrophonePermissionDenied = false
        store.toggleMicrophoneListening()
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertTrue(store.isMicActive)
        XCTAssertEqual(store.duplexState, .idle)
        XCTAssertEqual(store.ephemeralNotice?.text, "随时聆听中")

        mockAudio.simulateMicFrame(Data(repeating: 0x10, count: 640), energy: 0.65)
        try await Task.sleep(for: .milliseconds(50))
        XCTAssertGreaterThan(store.micEnergy, 0.1, "Local mic RMS should drive ambient breathing while mic is open in .idle")

        controller.disconnect()
    }

    // MARK: - 6. Planned Self-Restart UX & External Daemon Restart Request

    @MainActor
    func testPlannedRestartSuppressesDisconnectNoticeUsesFastReconnectAndAnnouncesReady() async throws {
        // 1. Verify default fast reconnect delay schedule: 0.35s for attempts 1..8, then exponential backoff
        let scheduleStore = makeIsolatedStore()
        let scheduleController = LiveDuplexSessionController(
            store: scheduleStore,
            audioEngine: MockAudioEngine(),
            transportFactory: MockWebSocketFactory(connections: []),
            pingIntervalSeconds: 0
        )
        XCTAssertFalse(scheduleController.isAwaitingPlannedRestart)
        XCTAssertEqual(scheduleController.reconnectDelaySeconds(forAttempt: 1), 0.75, accuracy: 0.001)
        XCTAssertEqual(scheduleController.reconnectDelaySeconds(forAttempt: 2), 1.35, accuracy: 0.001)

        scheduleController.handleServerTextMessage(#"{"type":"state","state":"idle","reason":"restarting"}"#)
        XCTAssertTrue(scheduleController.isAwaitingPlannedRestart)
        XCTAssertEqual(scheduleStore.ephemeralNotice?.text, "正在应用配置并重启服务…")
        XCTAssertEqual(scheduleStore.ephemeralNotice?.symbolName, "arrow.triangle.2.circlepath")
        for attempt in 1...8 {
            XCTAssertEqual(
                scheduleController.reconnectDelaySeconds(forAttempt: attempt),
                0.35,
                accuracy: 0.001,
                "Planned restart attempt \(attempt) must use fast 0.35s delay"
            )
        }
        XCTAssertEqual(scheduleController.reconnectDelaySeconds(forAttempt: 9), 0.75, accuracy: 0.001)
        XCTAssertEqual(scheduleController.reconnectDelaySeconds(forAttempt: 10), 1.35, accuracy: 0.001)

        // 2. End-to-end planned restart across WS close, transient connect refused, loading, and ready
        let store = makeIsolatedStore()
        store.setStandbyMode(.alwaysOn, announce: false)
        let ws1 = MockWebSocketConnection()
        let ws2Refused = MockWebSocketConnection(openError: URLError(.cannotConnectToHost))
        let ws3 = MockWebSocketConnection()
        let mockAudio = MockAudioEngine()
        let controller = LiveDuplexSessionController(
            store: store,
            audioEngine: mockAudio,
            transportFactory: MockWebSocketFactory(connections: [ws1, ws2Refused, ws3]),
            pingIntervalSeconds: 0,
            maxBackoffSeconds: 5.0,
            disconnectNoticeCooldownSeconds: 0.0,
            micStartRetryDelaySeconds: 0.01,
            plannedRestartFastReconnectDelaySeconds: 0.04
        )
        store.sessionController = controller

        controller.connect(to: AppEndpointConfig())
        await waitUntil(timeoutSeconds: 2.5) { controller.isConnected }
        ws1.enqueueIncoming(.text(#"{"type":"session","session_id":"before-restart","ready":true,"phase":"ready","state":"idle","tts_speed":1.2,"models":{}}"#))
        await waitUntil(timeoutSeconds: 2.5) { controller.isSessionReady && controller.isCapturingAudio }
        XCTAssertTrue(controller.isSessionReady)
        XCTAssertTrue(controller.isCapturingAudio)

        // Server signals planned restart before exiting to os.execv
        ws1.enqueueIncoming(.text(#"{"type":"state","state":"idle","reason":"restarting"}"#))
        await waitUntil(timeoutSeconds: 2.5) { controller.isAwaitingPlannedRestart }
        XCTAssertTrue(controller.isAwaitingPlannedRestart)
        XCTAssertEqual(store.ephemeralNotice?.text, "正在应用配置并重启服务…")
        XCTAssertEqual(store.ephemeralNotice?.symbolName, "arrow.triangle.2.circlepath")

        // WS drops -> alarming disconnect notice must be suppressed while planned restart is active
        ws1.failIncoming(URLError(.networkConnectionLost))
        await waitUntil(timeoutSeconds: 2.5) { !controller.isConnected }
        XCTAssertNotEqual(store.ephemeralNotice?.text, "与语音服务连接已断开，正在重连…")
        XCTAssertNotEqual(store.ephemeralNotice?.symbolName, "wifi.slash")
        XCTAssertEqual(store.ephemeralNotice?.text, "正在应用配置并重启服务…")
        XCTAssertTrue(controller.isAwaitingPlannedRestart)

        // Wait for fast reconnect past ws2Refused onto ws3
        await waitUntil(timeoutSeconds: 3.0) { controller.isConnected }
        XCTAssertTrue(controller.isConnected)

        // Loading snapshot keeps planned restart active until ready == true
        ws3.enqueueIncoming(.text(#"{"type":"session","ready":false,"phase":"loading","state":"idle","tts_speed":1.4,"models":{}}"#))
        await waitUntil(timeoutSeconds: 2.5) { abs(store.ttsSpeed - 1.4) < 0.001 }
        XCTAssertTrue(controller.isAwaitingPlannedRestart)
        XCTAssertNotEqual(store.ephemeralNotice?.text, "服务已重启就绪")

        // New session ready clears planned restart, announces ready, and auto-restores mic streaming
        mockAudio.stopMicCapture()
        XCTAssertFalse(controller.isCapturingAudio)
        ws3.enqueueIncoming(.text(#"{"type":"session","session_id":"after-restart","ready":true,"phase":"ready","state":"idle","tts_speed":1.4,"models":{}}"#))
        await waitUntil(timeoutSeconds: 2.5) {
            !controller.isAwaitingPlannedRestart && controller.isSessionReady && controller.isCapturingAudio
        }

        XCTAssertFalse(controller.isAwaitingPlannedRestart)
        XCTAssertTrue(controller.isSessionReady)
        XCTAssertEqual(store.ephemeralNotice?.text, "服务已重启就绪")
        XCTAssertEqual(store.ephemeralNotice?.symbolName, "checkmark.circle")
        XCTAssertEqual(store.ttsSpeed, 1.4, accuracy: 0.001)
        XCTAssertTrue(controller.isCapturingAudio)
        XCTAssertTrue(mockAudio.isMicStarted)
        XCTAssertTrue(store.isMicActive)

        let postRestartPCM = Data(repeating: 0x55, count: 640)
        mockAudio.simulateMicFrame(postRestartPCM, energy: 0.5)
        await waitUntil(timeoutSeconds: 2.5) { ws3.sentMessages.contains(.binary(postRestartPCM)) }
        XCTAssertTrue(ws3.sentMessages.contains(.binary(postRestartPCM)))

        controller.disconnect()
    }

    @MainActor
    func testPlannedRestartClearsOnBackendLoadFailedDisconnectAndExpiry() async throws {
        let store = makeIsolatedStore()
        let controller = LiveDuplexSessionController(
            store: store,
            audioEngine: MockAudioEngine(),
            transportFactory: MockWebSocketFactory(connections: []),
            pingIntervalSeconds: 0,
            plannedRestartTimeoutSeconds: 0.06
        )

        // 1. Clears on BACKEND_LOAD_FAILED
        controller.handleServerTextMessage(#"{"type":"state","state":"idle","reason":"restarting"}"#)
        XCTAssertTrue(controller.isAwaitingPlannedRestart)
        XCTAssertEqual(controller.reconnectDelaySeconds(forAttempt: 1), 0.35, accuracy: 0.001)

        controller.handleServerTextMessage(#"{"type":"error","code":"BACKEND_LOAD_FAILED","message":"Invalid config","recoverable":false}"#)
        XCTAssertFalse(controller.isAwaitingPlannedRestart)
        XCTAssertEqual(controller.reconnectDelaySeconds(forAttempt: 1), 0.75, accuracy: 0.001)
        XCTAssertEqual(controller.reconnectDelaySeconds(forAttempt: 1, backendLoadFailedAttempt: 1), 5.0, accuracy: 0.001)

        // 2. Clears on explicit disconnect()
        controller.handleServerTextMessage(#"{"type":"state","state":"idle","reason":"restarting"}"#)
        XCTAssertTrue(controller.isAwaitingPlannedRestart)
        controller.disconnect()
        XCTAssertFalse(controller.isAwaitingPlannedRestart)

        // 3. Auto-clears after expiry timeout if server never returns
        controller.handleServerTextMessage(#"{"type":"state","state":"idle","reason":"restarting"}"#)
        XCTAssertTrue(controller.isAwaitingPlannedRestart)
        XCTAssertEqual(controller.reconnectDelaySeconds(forAttempt: 1), 0.35, accuracy: 0.001)

        try await Task.sleep(for: .milliseconds(90))
        XCTAssertFalse(controller.isAwaitingPlannedRestart)
        XCTAssertEqual(controller.reconnectDelaySeconds(forAttempt: 1), 0.75, accuracy: 0.001)
    }

    func testBackendProcessManagerWriteRestartRequestCreatesValidAtomicJSON() throws {
        let fm = FileManager.default
        let tempDir = fm.temporaryDirectory
            .appendingPathComponent("afterslowly-restart-req-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tempDir) }

        let beforeTimestamp = Date().timeIntervalSince1970 - 1.0
        let writtenURL = try BackendProcessManager.writeRestartRequest(in: tempDir)
        let afterTimestamp = Date().timeIntervalSince1970 + 1.0

        let expectedURL = tempDir.appendingPathComponent("logs/.restart-request.json", isDirectory: false)
        XCTAssertEqual(writtenURL.standardizedFileURL, expectedURL.standardizedFileURL)
        XCTAssertTrue(fm.fileExists(atPath: expectedURL.path))

        let rawData = try Data(contentsOf: expectedURL)
        let decoded = try JSONDecoder().decode(BackendProcessManager.RestartRequestPayload.self, from: rawData)
        XCTAssertEqual(decoded.version, 1)
        XCTAssertEqual(decoded.source, "macos_app")
        XCTAssertEqual(decoded.reason, "desktop_restart")
        XCTAssertGreaterThan(decoded.requestedAt, 0)
        XCTAssertGreaterThanOrEqual(decoded.requestedAt, beforeTimestamp)
        XCTAssertLessThanOrEqual(decoded.requestedAt, afterTimestamp)

        // Verify exact wire JSON keys expected by the Python watcher
        let obj = try XCTUnwrap(try JSONSerialization.jsonObject(with: rawData) as? [String: Any])
        XCTAssertEqual(obj["version"] as? Int, 1)
        XCTAssertEqual(obj["source"] as? String, "macos_app")
        XCTAssertEqual(obj["reason"] as? String, "desktop_restart")
        XCTAssertGreaterThan(try XCTUnwrap(obj["requested_at"] as? Double), 0)

        // Overwriting atomically succeeds cleanly
        let secondURL = try BackendProcessManager.writeRestartRequest(in: tempDir, requestedAt: 1_700_000_000.25)
        let secondDecoded = try JSONDecoder().decode(
            BackendProcessManager.RestartRequestPayload.self,
            from: try Data(contentsOf: secondURL)
        )
        XCTAssertEqual(secondDecoded.requestedAt, 1_700_000_000.25, accuracy: 0.0001)
    }

    @MainActor
    func testRestartManagedBackendWritesRestartRequestForReachableExternalCLIDaemon() async throws {
        final class ExternalHealthURLProtocol: URLProtocol, @unchecked Sendable {
            nonisolated(unsafe) static var responseJSON: Data = Data()

            override class func canInit(with request: URLRequest) -> Bool { true }
            override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

            override func startLoading() {
                let http = HTTPURLResponse(
                    url: request.url!,
                    statusCode: 200,
                    httpVersion: "HTTP/1.1",
                    headerFields: ["Content-Type": "application/json"]
                )!
                client?.urlProtocol(self, didReceive: http, cacheStoragePolicy: .notAllowed)
                client?.urlProtocol(self, didLoad: Self.responseJSON)
                client?.urlProtocolDidFinishLoading(self)
            }

            override func stopLoading() {}
        }

        ExternalHealthURLProtocol.responseJSON = Data("""
        {
          "ok": true,
          "ready": true,
          "phase": "ready",
          "version": "1",
          "audio": { "in_hz": 16000, "out_hz": 24000 },
          "tts_speed": 1.2,
          "active_sessions": 1,
          "active_tasks": 0,
          "models": {}
        }
        """.utf8)

        let fm = FileManager.default
        let tempInstance = fm.temporaryDirectory
            .appendingPathComponent("afterslowly-ext-restart-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tempInstance, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tempInstance) }

        let suiteName = "com.duplexvoice.extrestart.tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defaults.removePersistentDomain(forName: suiteName)
        defaults.set(tempInstance.path, forKey: BackendProcessManager.instanceDirDefaultsKey)

        let cfg = URLSessionConfiguration.ephemeral
        cfg.protocolClasses = [ExternalHealthURLProtocol.self]
        let mockSession = URLSession(configuration: cfg)

        let store = makeIsolatedStore()
        let manager = BackendProcessManager(
            endpoint: .defaultLocal,
            store: store,
            session: mockSession,
            defaults: defaults,
            environment: [:]
        )

        manager.restartManagedBackend()
        try await Task.sleep(for: .milliseconds(80))

        let triggerURL = tempInstance.appendingPathComponent("logs/.restart-request.json", isDirectory: false)
        XCTAssertTrue(fm.fileExists(atPath: triggerURL.path), "restartManagedBackend must write logs/.restart-request.json for reachable external daemon")

        let decoded = try JSONDecoder().decode(
            BackendProcessManager.RestartRequestPayload.self,
            from: try Data(contentsOf: triggerURL)
        )
        XCTAssertEqual(decoded.version, 1)
        XCTAssertEqual(decoded.source, "macos_app")
        XCTAssertEqual(decoded.reason, "desktop_restart")
        XCTAssertGreaterThan(decoded.requestedAt, 0)

        XCTAssertEqual(store.backendPhase, .starting)
        XCTAssertEqual(store.ephemeralNotice?.text, "正在重启语音服务…")
        XCTAssertEqual(store.ephemeralNotice?.symbolName, "arrow.triangle.2.circlepath")
        XCTAssertFalse(store.backendManagedByApp)

        // Brief offline gap during external os.execv keeps .starting instead of flashing .disconnected
        manager.markOfflineIfNotStarting()
        XCTAssertEqual(store.backendPhase, .starting)

        manager.stopMonitoring()
    }

    @MainActor
    func testPlannedRestartCallbackTriggersExternalRestartGraceAndPreventsDuplicateAutoLaunch() async throws {
        final class RestartGraceHealthURLProtocol: URLProtocol, @unchecked Sendable {
            nonisolated(unsafe) static var shouldSucceed: Bool = false
            nonisolated(unsafe) static var pollCount: Int = 0
            nonisolated(unsafe) static var responseJSON: Data = Data()

            override class func canInit(with request: URLRequest) -> Bool { true }
            override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

            override func startLoading() {
                Self.pollCount += 1
                if !Self.shouldSucceed {
                    client?.urlProtocol(self, didFailWithError: URLError(.cannotConnectToHost))
                    return
                }
                let http = HTTPURLResponse(
                    url: request.url!,
                    statusCode: 200,
                    httpVersion: "HTTP/1.1",
                    headerFields: ["Content-Type": "application/json"]
                )!
                client?.urlProtocol(self, didReceive: http, cacheStoragePolicy: .notAllowed)
                client?.urlProtocol(self, didLoad: Self.responseJSON)
                client?.urlProtocolDidFinishLoading(self)
            }

            override func stopLoading() {}
        }

        RestartGraceHealthURLProtocol.shouldSucceed = false
        RestartGraceHealthURLProtocol.pollCount = 0
        RestartGraceHealthURLProtocol.responseJSON = Data("""
        {
          "ok": true,
          "ready": true,
          "phase": "ready",
          "version": "1",
          "audio": { "in_hz": 16000, "out_hz": 24000 },
          "tts_speed": 1.2,
          "active_sessions": 1,
          "active_tasks": 0,
          "models": {}
        }
        """.utf8)

        let fm = FileManager.default
        let tempDir = fm.temporaryDirectory
            .appendingPathComponent("afterslowly-grace-test-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tempDir) }

        let spawnedMarker = tempDir.appendingPathComponent("spawned.marker")
        let fakeCLI = tempDir.appendingPathComponent("fake-afterslowly")
        try "#!/bin/sh\ntouch \"\(spawnedMarker.path)\"\nexit 0\n".write(to: fakeCLI, atomically: true, encoding: .utf8)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: fakeCLI.path)

        let suiteName = "com.duplexvoice.grace.tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defaults.removePersistentDomain(forName: suiteName)
        defaults.set(tempDir.path, forKey: BackendProcessManager.instanceDirDefaultsKey)

        let cfg = URLSessionConfiguration.ephemeral
        cfg.protocolClasses = [RestartGraceHealthURLProtocol.self]
        let mockSession = URLSession(configuration: cfg)

        let store = makeIsolatedStore()
        store.backendPhase = .ready

        let manager = BackendProcessManager(
            endpoint: .defaultLocal,
            store: store,
            session: mockSession,
            defaults: defaults,
            environment: ["AFTERSLOWLY_BIN": fakeCLI.path]
        )
        let controller = LiveDuplexSessionController(
            store: store,
            audioEngine: MockAudioEngine(),
            transportFactory: MockWebSocketFactory(connections: []),
            pingIntervalSeconds: 0
        )

        var plannedRestartCallbackCount = 0
        controller.onPlannedRestartStarted = { [weak manager] in
            plannedRestartCallbackCount += 1
            manager?.beginExternalRestartGrace(durationSeconds: 30.0)
        }

        // Routine state transitions must NOT trigger planned-restart callback
        controller.handleServerTextMessage(#"{"type":"state","state":"listening","turn_id":1}"#)
        controller.handleServerTextMessage(#"{"type":"state","state":"idle","reason":"silent"}"#)
        XCTAssertEqual(plannedRestartCallbackCount, 0)
        XCTAssertEqual(store.backendPhase, .ready)

        // Planned restart state fires callback -> puts BackendProcessManager into 30s grace & .starting
        controller.handleServerTextMessage(#"{"type":"state","state":"idle","reason":"restarting"}"#)
        XCTAssertEqual(plannedRestartCallbackCount, 1)
        XCTAssertEqual(store.backendPhase, .starting)

        // Background health monitoring polls while :8765 is offline mid-execv -> MUST stay .starting & NOT spawn duplicate CLI
        manager.startMonitoring(autoLaunchIfOffline: true)
        try await Task.sleep(for: .milliseconds(120))
        XCTAssertGreaterThanOrEqual(RestartGraceHealthURLProtocol.pollCount, 1)
        XCTAssertEqual(store.backendPhase, .starting)
        XCTAssertFalse(store.backendManagedByApp)
        XCTAssertFalse(fm.fileExists(atPath: spawnedMarker.path), "External restart grace must prevent duplicate local auto-launch")

        // Once restarted server responds healthy, grace completes cleanly
        manager.stopMonitoring()
        RestartGraceHealthURLProtocol.shouldSucceed = true
        let recovered = await manager.pollHealthOnce()
        XCTAssertTrue(recovered)
        XCTAssertEqual(store.backendPhase, .ready)

        // Subsequent unexpected offline transition after recovery returns to .disconnected normally
        RestartGraceHealthURLProtocol.shouldSucceed = false
        let offlineAfterRecovery = await manager.pollHealthOnce()
        XCTAssertFalse(offlineAfterRecovery)
        XCTAssertEqual(store.backendPhase, .disconnected)

        // beginExternalRestartGrace must never swallow an explicit .error phase
        store.backendPhase = .error("Missing API key")
        manager.beginExternalRestartGrace(durationSeconds: 30.0)
        XCTAssertEqual(store.backendPhase, .error("Missing API key"))

        controller.disconnect()
    }

    @MainActor
    func testRestartManagedBackendInFlightGuardAndMenuBarRestartTitle() async throws {
        final class DelayedHealthURLProtocol: URLProtocol, @unchecked Sendable {
            nonisolated(unsafe) static var requestCount: Int = 0
            nonisolated(unsafe) static var responseJSON: Data = Data()

            override class func canInit(with request: URLRequest) -> Bool { true }
            override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

            override func startLoading() {
                Self.requestCount += 1
                let reqURL = request.url!
                let clientRef = client
                let payload = Self.responseJSON
                DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + 0.04) {
                    let http = HTTPURLResponse(
                        url: reqURL,
                        statusCode: 200,
                        httpVersion: "HTTP/1.1",
                        headerFields: ["Content-Type": "application/json"]
                    )!
                    clientRef?.urlProtocol(self, didReceive: http, cacheStoragePolicy: .notAllowed)
                    clientRef?.urlProtocol(self, didLoad: payload)
                    clientRef?.urlProtocolDidFinishLoading(self)
                }
            }

            override func stopLoading() {}
        }

        DelayedHealthURLProtocol.requestCount = 0
        DelayedHealthURLProtocol.responseJSON = Data("""
        {
          "ok": true,
          "ready": true,
          "phase": "ready",
          "version": "1",
          "audio": { "in_hz": 16000, "out_hz": 24000 },
          "tts_speed": 1.2,
          "active_sessions": 1,
          "active_tasks": 0,
          "models": {}
        }
        """.utf8)

        let fm = FileManager.default
        let tempDir = fm.temporaryDirectory
            .appendingPathComponent("afterslowly-inflight-test-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tempDir) }

        let suiteName = "com.duplexvoice.inflight.tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defaults.removePersistentDomain(forName: suiteName)
        defaults.set(tempDir.path, forKey: BackendProcessManager.instanceDirDefaultsKey)

        let cfg = URLSessionConfiguration.ephemeral
        cfg.protocolClasses = [DelayedHealthURLProtocol.self]
        let mockSession = URLSession(configuration: cfg)

        let store = makeIsolatedStore()
        let manager = BackendProcessManager(
            endpoint: .defaultLocal,
            store: store,
            session: mockSession,
            defaults: defaults,
            environment: [:]
        )

        // Rapid double-click must only execute a single in-flight restart request
        manager.restartManagedBackend()
        manager.restartManagedBackend()
        try await Task.sleep(for: .milliseconds(120))
        XCTAssertEqual(DelayedHealthURLProtocol.requestCount, 1)
        XCTAssertEqual(store.backendPhase, .starting)
        manager.stopMonitoring()

        // Menu bar restart item titles across all modes
        XCTAssertEqual(
            MenuBarController.restartMenuItemTitle(
                shouldManageLocalBackend: false,
                backendManagedByApp: false,
                backendPhase: .ready
            ),
            "刷新远端后端连接"
        )
        XCTAssertEqual(
            MenuBarController.restartMenuItemTitle(
                shouldManageLocalBackend: true,
                backendManagedByApp: true,
                backendPhase: .ready
            ),
            "重启托管的本地后端"
        )
        XCTAssertEqual(
            MenuBarController.restartMenuItemTitle(
                shouldManageLocalBackend: true,
                backendManagedByApp: false,
                backendPhase: .ready
            ),
            "重启本地语音服务"
        )
        XCTAssertEqual(
            MenuBarController.restartMenuItemTitle(
                shouldManageLocalBackend: true,
                backendManagedByApp: false,
                backendPhase: .disconnected
            ),
            "启动 / 刷新本地后端连接"
        )
    }
}
