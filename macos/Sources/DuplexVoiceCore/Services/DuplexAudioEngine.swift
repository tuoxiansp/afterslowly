@preconcurrency import AVFoundation
import Foundation
import os

/// Errors surfaced by the native macOS full-duplex audio engine.
public enum DuplexAudioEngineError: LocalizedError, Sendable {
    case noInputDevice
    case converterCreationFailed
    case bufferAllocationFailed

    public var errorDescription: String? {
        switch self {
        case .noInputDevice:
            return "未检测到可用的麦克风输入设备"
        case .converterCreationFailed:
            return "音频格式转换器初始化失败"
        case .bufferAllocationFailed:
            return "音频缓冲区分配失败"
        }
    }
}

/// Resamples arbitrary microphone `AVAudioPCMBuffer` inputs to fixed-size
/// 16 kHz mono little-endian Int16 PCM frames using `AVAudioConverter`.
public final class PCM16MicResampler {
    public let targetSampleRate: Double
    public let targetFrameBytes: Int

    private let targetFormat: AVAudioFormat
    private var converter: AVAudioConverter?
    private var converterInputRate: Double = 0
    private var converterInputChannels: AVAudioChannelCount = 0
    private var converterInputCommonFormat: AVAudioCommonFormat = .otherFormat
    private var converterInputInterleaved: Bool = false

    // Reusable scratch buffers (avoid per-callback heap allocations on CoreAudio thread)
    private var monoFormatCache: AVAudioFormat?
    private var monoBufferCache: AVAudioPCMBuffer?
    private var outputBufferCache: AVAudioPCMBuffer?
    private let convertInputProvidedLock = OSAllocatedUnfairLock(initialState: false)

    // Flat byte accumulator using `[UInt8]` instead of `Foundation.Data`:
    // `Data.removeFirst(_:)` only advances `startIndex` without compacting storage,
    // causing unbounded `realloc` growth (~115 MB/hr at 16 kHz) under continuous capture.
    private var accumulatorBytes: [UInt8] = []

    public init(
        targetSampleRate: Double = Double(DuplexBinaryProtocol.inputSampleRate),
        targetFrameSamples: Int = DuplexBinaryProtocol.preferredMicFrameSamples
    ) {
        self.targetSampleRate = targetSampleRate
        self.targetFrameBytes = max(2, targetFrameSamples * MemoryLayout<Int16>.size)
        self.targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt16,
            sampleRate: targetSampleRate,
            channels: 1,
            interleaved: true
        )!
        self.accumulatorBytes.reserveCapacity(self.targetFrameBytes * 4)
    }

    public func reset() {
        accumulatorBytes.removeAll(keepingCapacity: true)
        if accumulatorBytes.capacity > targetFrameBytes * 16 {
            accumulatorBytes = []
            accumulatorBytes.reserveCapacity(targetFrameBytes * 4)
        }
        converter?.reset()
    }

    /// Exposed internally for unit tests to verify accumulator capacity remains bounded.
    internal var accumulatorCapacityBytes: Int {
        accumulatorBytes.capacity
    }

    /// Processes an incoming mic buffer and returns 0 or more complete fixed-size PCM16 frames.
    public func process(_ inputBuffer: AVAudioPCMBuffer) -> [Data] {
        guard inputBuffer.frameLength > 0 else { return [] }
        guard appendConvertedPCM16(from: inputBuffer) else {
            return []
        }

        let totalBytes = accumulatorBytes.count
        guard totalBytes >= targetFrameBytes else { return [] }

        let frameCount = totalBytes / targetFrameBytes
        var frames: [Data] = []
        frames.reserveCapacity(frameCount)

        let consumedBytes = frameCount * targetFrameBytes
        accumulatorBytes.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            for idx in 0..<frameCount {
                frames.append(Data(bytes: base.advanced(by: idx * targetFrameBytes), count: targetFrameBytes))
            }
        }

        if consumedBytes == totalBytes {
            accumulatorBytes.removeAll(keepingCapacity: true)
        } else {
            accumulatorBytes.removeFirst(consumedBytes)
        }

        // Prevent occasional huge buffers from leaving oversized capacity pinned forever
        if accumulatorBytes.capacity > targetFrameBytes * 16 && accumulatorBytes.count < targetFrameBytes * 2 {
            var compact: [UInt8] = []
            compact.reserveCapacity(targetFrameBytes * 4)
            compact.append(contentsOf: accumulatorBytes)
            accumulatorBytes = compact
        }

        return frames
    }

    /// Flushes any remaining buffered PCM16 bytes (e.g. for unit tests or clean shutdown).
    public func flushRemainder() -> Data? {
        guard accumulatorBytes.count >= 2 else {
            accumulatorBytes.removeAll(keepingCapacity: true)
            return nil
        }
        let evenCount = accumulatorBytes.count - (accumulatorBytes.count % 2)
        let remainder = Data(accumulatorBytes.prefix(evenCount))
        accumulatorBytes.removeAll(keepingCapacity: true)
        return remainder
    }

    private func appendConvertedPCM16(from inputBuffer: AVAudioPCMBuffer) -> Bool {
        let sourceBuffer: AVAudioPCMBuffer
        if inputBuffer.format.channelCount > 1,
           inputBuffer.format.commonFormat == .pcmFormatFloat32,
           let mono = downmixFloat32ToMono(inputBuffer)
        {
            sourceBuffer = mono
        } else {
            sourceBuffer = inputBuffer
        }

        let srcFormat = sourceBuffer.format

        // Fast path: already 16 kHz mono Int16
        if srcFormat.commonFormat == .pcmFormatInt16,
           srcFormat.channelCount == 1,
           abs(srcFormat.sampleRate - targetSampleRate) < 1.0,
           let int16Data = sourceBuffer.int16ChannelData?[0]
        {
            let byteCount = Int(sourceBuffer.frameLength) * MemoryLayout<Int16>.size
            guard byteCount > 0 else { return false }
            let bytePtr = UnsafeRawPointer(int16Data).assumingMemoryBound(to: UInt8.self)
            accumulatorBytes.append(contentsOf: UnsafeBufferPointer(start: bytePtr, count: byteCount))
            return true
        }

        guard let activeConverter = ensureConverter(for: srcFormat) else {
            return false
        }

        let ratio = targetSampleRate / max(1.0, srcFormat.sampleRate)
        let estimatedFrames = max(AVAudioFrameCount(64), AVAudioFrameCount(ceil(Double(sourceBuffer.frameLength) * ratio)) + 32)
        guard let outputBuffer = ensureOutputBuffer(frameCapacity: estimatedFrames) else {
            return false
        }
        outputBuffer.frameLength = 0

        var error: NSError?
        convertInputProvidedLock.withLock { $0 = false }
        let providedLock = convertInputProvidedLock
        let status = activeConverter.convert(to: outputBuffer, error: &error) { _, outStatus in
            let alreadyProvided = providedLock.withLock { flag -> Bool in
                if flag { return true }
                flag = true
                return false
            }
            if alreadyProvided {
                outStatus.pointee = .noDataNow
                return nil
            }
            outStatus.pointee = .haveData
            return sourceBuffer
        }

        guard status != .error, error == nil, outputBuffer.frameLength > 0 else {
            return false
        }

        guard let channelPtr = outputBuffer.int16ChannelData?[0] else {
            return false
        }
        let byteCount = Int(outputBuffer.frameLength) * MemoryLayout<Int16>.size
        let bytePtr = UnsafeRawPointer(channelPtr).assumingMemoryBound(to: UInt8.self)
        accumulatorBytes.append(contentsOf: UnsafeBufferPointer(start: bytePtr, count: byteCount))
        return true
    }

    private func ensureOutputBuffer(frameCapacity: AVAudioFrameCount) -> AVAudioPCMBuffer? {
        if let existing = outputBufferCache, existing.frameCapacity >= frameCapacity {
            return existing
        }
        let allocatedCapacity = max(frameCapacity, 2048)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: allocatedCapacity) else {
            return nil
        }
        outputBufferCache = buffer
        return buffer
    }

    private func ensureConverter(for format: AVAudioFormat) -> AVAudioConverter? {
        if let converter,
           abs(converterInputRate - format.sampleRate) < 0.5,
           converterInputChannels == format.channelCount,
           converterInputCommonFormat == format.commonFormat,
           converterInputInterleaved == format.isInterleaved
        {
            return converter
        }

        guard let newConverter = AVAudioConverter(from: format, to: targetFormat) else {
            return nil
        }
        newConverter.primeMethod = .none
        self.converter = newConverter
        self.converterInputRate = format.sampleRate
        self.converterInputChannels = format.channelCount
        self.converterInputCommonFormat = format.commonFormat
        self.converterInputInterleaved = format.isInterleaved
        return newConverter
    }

    private func downmixFloat32ToMono(_ buffer: AVAudioPCMBuffer) -> AVAudioPCMBuffer? {
        let channels = Int(buffer.format.channelCount)
        let frames = Int(buffer.frameLength)
        guard channels > 1, frames > 0 else { return nil }

        let sampleRate = buffer.format.sampleRate
        let monoFormat: AVAudioFormat
        if let cached = monoFormatCache, abs(cached.sampleRate - sampleRate) < 0.5 {
            monoFormat = cached
        } else {
            guard let created = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: sampleRate,
                channels: 1,
                interleaved: false
            ) else {
                return nil
            }
            monoFormatCache = created
            monoBufferCache = nil
            monoFormat = created
        }

        let monoBuffer: AVAudioPCMBuffer
        if let cached = monoBufferCache, cached.frameCapacity >= buffer.frameLength {
            monoBuffer = cached
        } else {
            let cap = max(buffer.frameLength, 4096)
            guard let created = AVAudioPCMBuffer(pcmFormat: monoFormat, frameCapacity: cap) else {
                return nil
            }
            monoBufferCache = created
            monoBuffer = created
        }

        guard let dst = monoBuffer.floatChannelData?[0] else {
            return nil
        }

        monoBuffer.frameLength = buffer.frameLength
        let invChannels = 1.0 / Float(channels)

        if buffer.format.isInterleaved {
            guard let src = buffer.floatChannelData?[0] else { return nil }
            for i in 0..<frames {
                var sum: Float = 0
                let base = i * channels
                for ch in 0..<channels {
                    sum += src[base + ch]
                }
                dst[i] = sum * invChannels
            }
        } else {
            guard let channelData = buffer.floatChannelData else { return nil }
            if channels == 2 {
                let c0 = channelData[0]
                let c1 = channelData[1]
                for i in 0..<frames {
                    dst[i] = (c0[i] + c1[i]) * 0.5
                }
            } else {
                for i in 0..<frames {
                    var sum: Float = 0
                    for ch in 0..<channels {
                        sum += channelData[ch][i]
                    }
                    dst[i] = sum * invChannels
                }
            }
        }
        return monoBuffer
    }
}

/// Converts decoded server `TTSAudioFrame` (PCM16 mono at `frame.sampleRate`) into an
/// `AVAudioPCMBuffer` matching `AVAudioPlayerNode`'s output format.
public enum TTSAudioBufferBuilder {
    public static func makePlaybackBuffer(
        from frame: TTSAudioFrame,
        targetFormat: AVAudioFormat
    ) throws -> AVAudioPCMBuffer {
        let sampleCount = frame.pcm16Data.count / 2
        guard sampleCount > 0 else {
            throw DuplexProtocolError.emptyPayload
        }

        // Fast path: incoming TTS sample rate matches player node format (24 kHz mono Float32)
        // Decode PCM16 directly into the playback buffer without allocating an intermediate `[Float]`.
        if abs(Double(frame.sampleRate) - targetFormat.sampleRate) < 1.0,
           targetFormat.channelCount == 1,
           targetFormat.commonFormat == .pcmFormatFloat32
        {
            guard let buffer = AVAudioPCMBuffer(
                pcmFormat: targetFormat,
                frameCapacity: AVAudioFrameCount(sampleCount)
            ),
                let dst = buffer.floatChannelData?[0]
            else {
                throw DuplexAudioEngineError.bufferAllocationFailed
            }
            buffer.frameLength = AVAudioFrameCount(sampleCount)
            DuplexBinaryProtocol.decodePCM16ToFloat32Buffer(frame.pcm16Data, destination: dst, sampleCount: sampleCount)
            return buffer
        }

        // General path: resample from arbitrary sample rate (e.g., 16 kHz / 22.05 kHz / 48 kHz)
        guard let sourceFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Double(frame.sampleRate),
            channels: 1,
            interleaved: false
        ),
            let sourceBuffer = AVAudioPCMBuffer(
                pcmFormat: sourceFormat,
                frameCapacity: AVAudioFrameCount(sampleCount)
            ),
            let srcDst = sourceBuffer.floatChannelData?[0]
        else {
            throw DuplexAudioEngineError.bufferAllocationFailed
        }
        sourceBuffer.frameLength = AVAudioFrameCount(sampleCount)
        DuplexBinaryProtocol.decodePCM16ToFloat32Buffer(frame.pcm16Data, destination: srcDst, sampleCount: sampleCount)

        guard let converter = AVAudioConverter(from: sourceFormat, to: targetFormat) else {
            throw DuplexAudioEngineError.converterCreationFailed
        }
        converter.primeMethod = .none

        let ratio = targetFormat.sampleRate / Double(frame.sampleRate)
        let capacity = AVAudioFrameCount(ceil(Double(sampleCount) * ratio)) + 32
        guard let outputBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: max(64, capacity)) else {
            throw DuplexAudioEngineError.bufferAllocationFailed
        }

        var convertError: NSError?
        let provided = OSAllocatedUnfairLock(initialState: false)
        let status = converter.convert(to: outputBuffer, error: &convertError) { _, outStatus in
            let alreadyProvided = provided.withLock { flag -> Bool in
                if flag { return true }
                flag = true
                return false
            }
            if alreadyProvided {
                outStatus.pointee = .endOfStream
                return nil
            }
            outStatus.pointee = .haveData
            return sourceBuffer
        }

        guard status != .error, convertError == nil, outputBuffer.frameLength > 0 else {
            throw convertError ?? DuplexAudioEngineError.converterCreationFailed
        }
        return outputBuffer
    }
}

/// Current OS-level microphone authorization status.
public enum MicrophoneAuthorizationStatus: Equatable, Sendable {
    case authorized
    case notDetermined
    case denied
}

/// Abstract audio I/O contract so `LiveDuplexSessionController` can be unit-tested
/// deterministically without physical microphone or speaker hardware.
@MainActor
public protocol DuplexAudioEngineControlling: AnyObject {
    var onMicPCMFrame: (@Sendable (Data, Double) -> Void)? { get set }
    var onChunkPlaybackStarted: ((Int, Int, UInt64, Double) -> Void)? { get set }
    var onChunkPlaybackFinished: ((Int, Int, UInt64) -> Void)? { get set }
    var onAudioEngineError: ((String) -> Void)? { get set }
    var onMicCaptureStateChanged: ((Bool) -> Void)? { get set }
    var onHardwareAECStatusChanged: ((Bool) -> Void)? { get set }

    var microphoneAuthorizationStatus: MicrophoneAuthorizationStatus { get }
    var isMicCapturing: Bool { get }
    var headphoneModeEnabled: Bool { get set }

    func requestMicrophonePermission() async -> Bool
    func startMicCapture() throws
    func stopMicCapture()
    func scheduleTTSAudio(frame: TTSAudioFrame, generation: UInt64, chunkEnergy: Double) throws
    func clearPlayback(generation: UInt64)
    func suspendIfIdle()
    func stopAll()
}

public extension DuplexAudioEngineControlling {
    var onHardwareAECStatusChanged: ((Bool) -> Void)? {
        get { nil }
        set {}
    }

    var headphoneModeEnabled: Bool {
        get { false }
        set {}
    }
}

/// Thread-safe processor invoked on CoreAudio's real-time input tap thread.
private final class MicTapProcessor: @unchecked Sendable {
    private struct State: @unchecked Sendable {
        var isSending: Bool = false
        let resampler = PCM16MicResampler()
        var onFrame: (@Sendable (Data, Double) -> Void)?
        var echoCanceller: SystemAudioEchoCanceller?
    }

    private let lock = OSAllocatedUnfairLock(initialState: State())

    func setOnFrame(_ handler: (@Sendable (Data, Double) -> Void)?) {
        lock.withLock { $0.onFrame = handler }
    }

    func setEchoCanceller(_ canceller: SystemAudioEchoCanceller?) {
        lock.withLock { $0.echoCanceller = canceller }
    }

    func setSending(_ sending: Bool) {
        lock.withLock {
            $0.isSending = sending
            if !sending {
                $0.resampler.reset()
                $0.echoCanceller?.reset()
            }
        }
    }

    func resetResampler() {
        lock.withLock {
            $0.resampler.reset()
            $0.echoCanceller?.reset()
        }
    }

    func handleTapBuffer(_ buffer: AVAudioPCMBuffer) {
        let outputs: ([Data], (@Sendable (Data, Double) -> Void)?, SystemAudioEchoCanceller?) = lock.withLock { state in
            guard state.isSending else { return ([], nil, nil) }
            let frames = state.resampler.process(buffer)
            return (frames, state.onFrame, state.echoCanceller)
        }

        guard let onFrame = outputs.1, !outputs.0.isEmpty else { return }
        let echoCanceller = outputs.2
        for rawFrame in outputs.0 {
            let pcmFrame = echoCanceller?.processMicPCM16(rawFrame) ?? rawFrame
            let energy = DuplexBinaryProtocol.computeEnergy(pcm16Data: pcmFrame).normalized
            onFrame(pcmFrame, energy)
        }
    }
}

/// Native macOS full-duplex audio engine backed by `AVAudioEngine` + `AVAudioPlayerNode`
/// with graceful Voice Processing (hardware AEC) activation and route-change recovery.
@MainActor
public final class AVDuplexAudioEngine: DuplexAudioEngineControlling {
    public var onMicPCMFrame: (@Sendable (Data, Double) -> Void)? {
        didSet {
            tapProcessor.setOnFrame(onMicPCMFrame)
        }
    }
    public var onChunkPlaybackStarted: ((Int, Int, UInt64, Double) -> Void)?
    public var onChunkPlaybackFinished: ((Int, Int, UInt64) -> Void)?
    public var onAudioEngineError: ((String) -> Void)?
    public var onMicCaptureStateChanged: ((Bool) -> Void)?
    public var onHardwareAECStatusChanged: ((Bool) -> Void)?

    public var microphoneAuthorizationStatus: MicrophoneAuthorizationStatus {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            return .authorized
        case .notDetermined:
            return .notDetermined
        case .denied, .restricted:
            return .denied
        @unknown default:
            return .denied
        }
    }

    public var isMicCapturing: Bool {
        engine.isRunning && isTapInstalled && isMicCaptureWanted
    }

    /// When enabled (headphone mode), skips `VoiceProcessingIO` to preserve stereo high-quality audio
    /// and avoid ducking system playback on AirPods / Bluetooth headsets.
    public var headphoneModeEnabled: Bool = false {
        didSet {
            guard headphoneModeEnabled != oldValue else { return }
            applyHeadphoneModeChange()
        }
    }

    public private(set) var isVoiceProcessingEnabled: Bool = false
    public private(set) var isHardwareAECUnavailable: Bool = false
    public let systemEchoCanceller = SystemAudioEchoCanceller()

    private let engine = AVAudioEngine()
    private let playerNode = AVAudioPlayerNode()
    private let playbackFormat = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: 24_000,
        channels: 1,
        interleaved: false
    )!

    private let tapProcessor = MicTapProcessor()
    private var isPlayerAttached: Bool = false
    private var isTapInstalled: Bool = false
    private var isMicCaptureWanted: Bool = false
    private var currentPlaybackGeneration: UInt64 = 1
    private var scheduledPlaybackEndUptime: TimeInterval = 0
    private var activeScheduledBuffers: Int = 0
    private var startNotificationTasks: [Task<Void, Never>] = []
    private var configChangeObserver: NSObjectProtocol?

    public init() {
        tapProcessor.setEchoCanceller(systemEchoCanceller)
        ensurePlayerAttachedAndConnected()
        installConfigurationChangeObserver()
    }

    deinit {
        if let observer = configChangeObserver {
            NotificationCenter.default.removeObserver(observer)
        }
    }

    // MARK: - Microphone Permission

    public func requestMicrophonePermission() async -> Bool {
        let status = AVCaptureDevice.authorizationStatus(for: .audio)
        switch status {
        case .authorized:
            return true
        case .notDetermined:
            return await AVCaptureDevice.requestAccess(for: .audio)
        case .denied, .restricted:
            return false
        @unknown default:
            return false
        }
    }

    // MARK: - Microphone Capture

    public func startMicCapture() throws {
        isMicCaptureWanted = true
        tapProcessor.resetResampler()
        do {
            try startEngineGraph(withMicInput: true)
            tapProcessor.setSending(true)
            onMicCaptureStateChanged?(true)
        } catch {
            isMicCaptureWanted = false
            tapProcessor.setSending(false)
            onMicCaptureStateChanged?(false)
            throw error
        }
    }

    public func stopMicCapture() {
        isMicCaptureWanted = false
        tapProcessor.setSending(false)
        removeInputTapIfInstalled()

        if activeScheduledBuffers == 0 {
            stopEngineAndResetClock()
        }
        onMicCaptureStateChanged?(false)
    }

    // MARK: - Interruptible TTS Playback

    public func scheduleTTSAudio(frame: TTSAudioFrame, generation: UInt64, chunkEnergy: Double) throws {
        // Align generation if caller advanced it without an explicit clear (e.g., new session)
        if generation > currentPlaybackGeneration {
            currentPlaybackGeneration = generation
        }
        guard generation == currentPlaybackGeneration else { return }

        let buffer = try TTSAudioBufferBuilder.makePlaybackBuffer(from: frame, targetFormat: playbackFormat)

        if !engine.isRunning {
            try startEngineGraph(withMicInput: isMicCaptureWanted)
        }
        if !playerNode.isPlaying {
            playerNode.play()
        }

        let now = ProcessInfo.processInfo.systemUptime
        let chunkDuration = Double(buffer.frameLength) / playbackFormat.sampleRate
        let startAt = max(now, scheduledPlaybackEndUptime)
        let startDelay = max(0, startAt - now)
        scheduledPlaybackEndUptime = startAt + chunkDuration
        activeScheduledBuffers += 1

        let turnId = frame.turnId
        let seq = frame.seq

        // Synchronize right-edge subtitle & output energy with the actual moment audio reaches speaker
        if startDelay < 0.015 {
            onChunkPlaybackStarted?(turnId, seq, generation, chunkEnergy)
        } else {
            let task = Task { @MainActor [weak self] in
                try? await Task.sleep(for: .seconds(startDelay))
                guard !Task.isCancelled, let self, self.currentPlaybackGeneration == generation else { return }
                self.onChunkPlaybackStarted?(turnId, seq, generation, chunkEnergy)
            }
            startNotificationTasks.append(task)
        }

        Self.scheduleBufferNonisolated(
            on: playerNode,
            buffer: buffer,
            engine: self,
            turnId: turnId,
            seq: seq,
            generation: generation
        )
    }

    public func clearPlayback(generation: UInt64) {
        currentPlaybackGeneration = generation
        cancelStartNotificationTasks()
        scheduledPlaybackEndUptime = 0
        activeScheduledBuffers = 0

        if isPlayerAttached {
            playerNode.stop()
            playerNode.reset()
        }

        if !isMicCaptureWanted {
            stopEngineAndResetClock()
        }
    }

    public func suspendIfIdle() {
        if !isMicCaptureWanted && activeScheduledBuffers == 0 {
            stopEngineAndResetClock()
        }
    }

    public func stopAll() {
        isMicCaptureWanted = false
        tapProcessor.setSending(false)
        cancelStartNotificationTasks()
        scheduledPlaybackEndUptime = 0
        activeScheduledBuffers = 0
        removeInputTapIfInstalled()
        if isPlayerAttached {
            playerNode.stop()
            playerNode.reset()
        }
        stopEngineAndResetClock()
    }

    // MARK: - Internal Engine Graph Management

    private func ensurePlayerAttachedAndConnected() {
        if !isPlayerAttached {
            engine.attach(playerNode)
            isPlayerAttached = true
        }
        engine.connect(playerNode, to: engine.mainMixerNode, format: playbackFormat)
        engine.mainMixerNode.outputVolume = 1.0
    }

    private func startEngineGraph(withMicInput: Bool) throws {
        ensurePlayerAttachedAndConnected()

        if withMicInput {
            if engine.isRunning && isTapInstalled {
                return
            }

            if engine.isRunning && activeScheduledBuffers > 0 {
                // Playback is currently active (user unmuted mid-utterance):
                // attach input tap directly without interrupting speaker playback.
                try installInputTap()
                return
            }

            if engine.isRunning {
                // Engine is idle without mic tap — stop briefly to apply Voice Processing (AEC) preference
                playerNode.stop()
                engine.stop()
            }

            // Respect headphone mode: disable hardware VPIO to preserve full-band audio & avoid ducking.
            var hardwareAECFailed = false
            if headphoneModeEnabled {
                if isVoiceProcessingEnabled {
                    try? engine.inputNode.setVoiceProcessingEnabled(false)
                    isVoiceProcessingEnabled = false
                }
                reportHardwareAECUnavailable(false)
            } else {
                // Try enabling hardware acoustic echo cancellation (Voice Processing I/O) gracefully
                if !isVoiceProcessingEnabled {
                    do {
                        try engine.inputNode.setVoiceProcessingEnabled(true)
                        isVoiceProcessingEnabled = true
                    } catch {
                        isVoiceProcessingEnabled = false
                        hardwareAECFailed = true
                    }
                }
            }

            // Reconnect playerNode after VP toggle so mixer format stays aligned
            ensurePlayerAttachedAndConnected()

            do {
                try installInputTap()
                engine.prepare()
                try engine.start()
                if !headphoneModeEnabled {
                    reportHardwareAECUnavailable(hardwareAECFailed || !isVoiceProcessingEnabled)
                }
            } catch {
                // Graceful fallback: if Voice Processing failed on this audio device, retry without VP
                if isVoiceProcessingEnabled {
                    removeInputTapIfInstalled()
                    try? engine.inputNode.setVoiceProcessingEnabled(false)
                    isVoiceProcessingEnabled = false
                    ensurePlayerAttachedAndConnected()
                    try installInputTap()
                    engine.prepare()
                    try engine.start()
                    if !headphoneModeEnabled {
                        reportHardwareAECUnavailable(true)
                    }
                } else {
                    removeInputTapIfInstalled()
                    throw error
                }
            }
        } else {
            guard !engine.isRunning else { return }
            engine.prepare()
            try engine.start()
        }
    }

    private func installInputTap() throws {
        removeInputTapIfInstalled()
        let inputNode = engine.inputNode
        let format = inputNode.outputFormat(forBus: 0)
        guard format.channelCount > 0, format.sampleRate > 0 else {
            throw DuplexAudioEngineError.noInputDevice
        }

        // Passing `format: nil` instructs CoreAudio to supply buffers in the node's native format,
        // avoiding format-mismatch exceptions under VoiceProcessingIO or device route changes.
        // The tap block MUST be constructed in a `nonisolated` context so Swift 6 does not
        // inject a `@MainActor` executor check when CoreAudio calls it on RealtimeMessenger.mServiceQueue.
        // Target ~40 ms native tap buffers (half our 80 ms wire frame) to reduce CoreAudio callback wakeups
        // without adding latency across 16 kHz / 44.1 kHz / 48 kHz devices.
        let tapFrames = min(AVAudioFrameCount(2048), max(AVAudioFrameCount(512), AVAudioFrameCount(format.sampleRate * 0.04)))
        Self.installTapNonisolated(on: inputNode, bufferSize: tapFrames, tapBlock: makeLiveInputTapBlock())
        isTapInstalled = true
    }

    /// Constructs the real-time input tap block outside `@MainActor` isolation so CoreAudio's
    /// background `RealtimeMessenger.mServiceQueue` never triggers Swift 6 `_dispatch_assert_queue_fail`.
    nonisolated internal func makeLiveInputTapBlock() -> AVAudioNodeTapBlock {
        let processor = tapProcessor
        return { buffer, _ in
            processor.handleTapBuffer(buffer)
        }
    }

    nonisolated private static func installTapNonisolated(
        on inputNode: AVAudioInputNode,
        bufferSize: AVAudioFrameCount,
        tapBlock: @escaping AVAudioNodeTapBlock
    ) {
        inputNode.installTap(onBus: 0, bufferSize: bufferSize, format: nil, block: tapBlock)
    }

    /// Constructs the `AVAudioPlayerNode` buffer completion block outside `@MainActor` isolation so
    /// CoreAudio's background completion queue never triggers Swift 6 `_dispatch_assert_queue_fail`.
    nonisolated internal static func makeBufferCompletionHandler(
        engine: AVDuplexAudioEngine,
        turnId: Int,
        seq: Int,
        generation: UInt64
    ) -> @Sendable (AVAudioPlayerNodeCompletionCallbackType) -> Void {
        return { [weak engine] _ in
            Task { @MainActor [weak engine] in
                engine?.handleBufferPlayedBack(turnId: turnId, seq: seq, generation: generation)
            }
        }
    }

    nonisolated private static func scheduleBufferNonisolated(
        on playerNode: AVAudioPlayerNode,
        buffer: AVAudioPCMBuffer,
        engine: AVDuplexAudioEngine,
        turnId: Int,
        seq: Int,
        generation: UInt64
    ) {
        let handler = makeBufferCompletionHandler(
            engine: engine,
            turnId: turnId,
            seq: seq,
            generation: generation
        )
        playerNode.scheduleBuffer(
            buffer,
            completionCallbackType: .dataPlayedBack,
            completionHandler: handler
        )
    }

    private func removeInputTapIfInstalled() {
        guard isTapInstalled else { return }
        engine.inputNode.removeTap(onBus: 0)
        isTapInstalled = false
    }

    private func applyHeadphoneModeChange() {
        if headphoneModeEnabled {
            reportHardwareAECUnavailable(false)
            guard isVoiceProcessingEnabled else { return }
            if !engine.isRunning {
                try? engine.inputNode.setVoiceProcessingEnabled(false)
                isVoiceProcessingEnabled = false
                return
            }
            guard activeScheduledBuffers == 0 else { return }
            reconfigureActiveMicGraph()
        } else {
            guard isMicCaptureWanted, !isVoiceProcessingEnabled, activeScheduledBuffers == 0 else { return }
            reconfigureActiveMicGraph()
        }
    }

    private func reconfigureActiveMicGraph() {
        let wasCapturing = isMicCaptureWanted
        tapProcessor.setSending(false)
        removeInputTapIfInstalled()
        stopEngineAndResetClock()
        if wasCapturing {
            do {
                try startEngineGraph(withMicInput: true)
                tapProcessor.setSending(true)
                onMicCaptureStateChanged?(true)
            } catch {
                isMicCaptureWanted = false
                tapProcessor.setSending(false)
                onMicCaptureStateChanged?(false)
                onAudioEngineError?("音频模式切换失败：\(error.localizedDescription)")
            }
        }
    }

    private func reportHardwareAECUnavailable(_ unavailable: Bool) {
        if isHardwareAECUnavailable != unavailable {
            isHardwareAECUnavailable = unavailable
            onHardwareAECStatusChanged?(unavailable)
        }
    }

    private func stopEngineAndResetClock() {
        scheduledPlaybackEndUptime = 0
        if engine.isRunning {
            engine.stop()
        }
        if isVoiceProcessingEnabled {
            try? engine.inputNode.setVoiceProcessingEnabled(false)
            isVoiceProcessingEnabled = false
        }
    }

    private func handleBufferPlayedBack(turnId: Int, seq: Int, generation: UInt64) {
        guard generation == currentPlaybackGeneration else { return }
        activeScheduledBuffers = max(0, activeScheduledBuffers - 1)
        if activeScheduledBuffers == 0 {
            scheduledPlaybackEndUptime = 0
            pruneCompletedStartTasks()
        }
        onChunkPlaybackFinished?(turnId, seq, generation)
    }

    private func cancelStartNotificationTasks() {
        for task in startNotificationTasks {
            task.cancel()
        }
        startNotificationTasks.removeAll()
    }

    private func pruneCompletedStartTasks() {
        startNotificationTasks.removeAll()
    }

    // MARK: - Audio Route / Configuration Change Recovery

    private func installConfigurationChangeObserver() {
        configChangeObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange,
            object: engine,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.handleConfigurationChange()
            }
        }
    }

    private func handleConfigurationChange() {
        tapProcessor.resetResampler()
        scheduledPlaybackEndUptime = 0
        removeInputTapIfInstalled()
        ensurePlayerAttachedAndConnected()

        if isMicCaptureWanted {
            do {
                try startEngineGraph(withMicInput: true)
                tapProcessor.setSending(true)
                onMicCaptureStateChanged?(true)
            } catch {
                isMicCaptureWanted = false
                tapProcessor.setSending(false)
                onMicCaptureStateChanged?(false)
                onAudioEngineError?("音频设备切换后重启失败：\(error.localizedDescription)")
            }
        } else if activeScheduledBuffers > 0 {
            do {
                try startEngineGraph(withMicInput: false)
                playerNode.play()
            } catch {
                onAudioEngineError?("播放设备切换后重启失败：\(error.localizedDescription)")
            }
        }
    }
}
