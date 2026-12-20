import Accelerate
import AVFoundation
import CoreGraphics
import CoreMedia
import Foundation
import os
@preconcurrency import ScreenCaptureKit

/// Lightweight, numerically stable NLMS (Normalized Least Mean Squares) adaptive
/// echo canceller accelerated with Apple `vDSP`.
///
/// Designed for 16 kHz mono float/PCM16 streams with:
/// - Reference ring/FIFO buffer fed by `ScreenCaptureKit` system audio
/// - Double-talk protection (slows/freezes weight updates when near-end speech dominates)
/// - Graceful zero-padding when system audio is silent or unavailable
public final class NLMSAdaptiveEchoCanceller: @unchecked Sendable {
    public let filterLength: Int
    public let stepSize: Float
    public let regularization: Float
    public let doubleTalkRatioThreshold: Float
    public let minReferenceEnergy: Float

    private struct State {
        var weights: [Float]
        /// Most recent `filterLength` reference samples, newest at index `filterLength - 1`.
        var refHistory: [Float]
        /// Reusable contiguous sliding window `[refHistory..., currentRefFrame...]` to avoid
        /// per-sample `removeFirst()` memmoves (512 floats × 16 kHz = 32 MB/s) and frame allocations.
        var slidingRefBuffer: [Float]
        /// Incoming reference FIFO samples waiting to be consumed by `processMicFrame`.
        var refFIFO: [Float]
        var refFIFOHead: Int = 0
        var maxFIFOSamples: Int
        var isEnabled: Bool = false
    }

    private let lock: OSAllocatedUnfairLock<State>

    public init(
        filterLength: Int = 512,
        stepSize: Float = 0.25,
        regularization: Float = 1e-3,
        doubleTalkRatioThreshold: Float = 1.8,
        minReferenceEnergy: Float = 1e-4,
        maxFIFOSamples: Int = 16_000 * 2
    ) {
        let safeLen = max(16, filterLength)
        self.filterLength = safeLen
        self.stepSize = min(1.5, max(0.01, stepSize))
        self.regularization = max(1e-6, regularization)
        self.doubleTalkRatioThreshold = max(1.0, doubleTalkRatioThreshold)
        self.minReferenceEnergy = max(1e-8, minReferenceEnergy)
        self.lock = OSAllocatedUnfairLock(
            initialState: State(
                weights: [Float](repeating: 0, count: safeLen),
                refHistory: [Float](repeating: 0, count: safeLen),
                slidingRefBuffer: [Float](repeating: 0, count: safeLen + DuplexBinaryProtocol.preferredMicFrameSamples),
                refFIFO: [],
                maxFIFOSamples: max(safeLen * 2, maxFIFOSamples)
            )
        )
    }

    public var isEnabled: Bool {
        get { lock.withLock { $0.isEnabled } }
        set {
            lock.withLock { state in
                state.isEnabled = newValue
                if !newValue {
                    Self.resetLocked(&state, filterLength: filterLength)
                }
            }
        }
    }

    public func reset() {
        lock.withLock { state in
            Self.resetLocked(&state, filterLength: filterLength)
        }
    }

    private static func resetLocked(_ state: inout State, filterLength: Int) {
        state.weights = [Float](repeating: 0, count: filterLength)
        state.refHistory = [Float](repeating: 0, count: filterLength)
        state.refFIFO.removeAll(keepingCapacity: true)
        state.refFIFOHead = 0
    }

    /// Appends 16 kHz mono reference samples (normalized to approximately `[-1, 1]`).
    public func pushReferenceSamples(_ samples: [Float]) {
        guard !samples.isEmpty else { return }
        lock.withLock { state in
            state.refFIFO.append(contentsOf: samples)
            let available = state.refFIFO.count - state.refFIFOHead
            if available > state.maxFIFOSamples {
                // Keep only the newest samples to prevent drift/unbounded latency.
                let drop = available - state.maxFIFOSamples
                state.refFIFOHead += drop
            }
            if state.refFIFOHead > 4096 && state.refFIFOHead * 2 >= state.refFIFO.count {
                state.refFIFO.removeFirst(state.refFIFOHead)
                state.refFIFOHead = 0
            }
        }
    }

    /// Processes a 16 kHz mono Float32 mic buffer against aligned reference samples
    /// and returns the echo-cancelled Float32 buffer.
    public func processMicSamples(_ mic: [Float]) -> [Float] {
        guard !mic.isEmpty else { return mic }
        return lock.withLock { state in
            let count = mic.count
            let n = filterLength
            let needed = n + count
            if state.slidingRefBuffer.count < needed {
                state.slidingRefBuffer = [Float](repeating: 0, count: needed)
            }

            // Assemble contiguous sliding window: [previous refHistory (n), current refFrame (count)]
            for i in 0..<n {
                state.slidingRefBuffer[i] = state.refHistory[i]
            }

            let available = state.refFIFO.count - state.refFIFOHead
            let copyCount = min(count, available)
            if copyCount > 0 {
                let head = state.refFIFOHead
                for i in 0..<copyCount {
                    state.slidingRefBuffer[n + i] = state.refFIFO[head + i]
                }
                state.refFIFOHead += copyCount
                if state.refFIFOHead > 4096 && state.refFIFOHead * 2 >= state.refFIFO.count {
                    state.refFIFO.removeFirst(state.refFIFOHead)
                    state.refFIFOHead = 0
                }
            }
            if copyCount < count {
                for i in copyCount..<count {
                    state.slidingRefBuffer[n + i] = 0
                }
            }

            // Compute frame energies for double-talk detection
            var refEnergy: Float = 0
            var micEnergy: Float = 0
            state.slidingRefBuffer.withUnsafeBufferPointer { buf in
                guard let base = buf.baseAddress else { return }
                vDSP_svesq(base.advanced(by: n), 1, &refEnergy, vDSP_Length(count))
            }
            vDSP_svesq(mic, 1, &micEnergy, vDSP_Length(count))
            let meanRefEnergy = refEnergy / Float(count)
            let meanMicEnergy = micEnergy / Float(count)

            let allowUpdate = meanRefEnergy >= minReferenceEnergy
                && meanMicEnergy <= meanRefEnergy * doubleTalkRatioThreshold

            let invLen = vDSP_Length(n)
            var output = [Float](repeating: 0, count: count)

            state.slidingRefBuffer.withUnsafeBufferPointer { refBuf in
                state.weights.withUnsafeMutableBufferPointer { weightBuf in
                    guard let refBase = refBuf.baseAddress, let weightBase = weightBuf.baseAddress else { return }

                    // Track rolling L2 norm of the n-sample window incrementally (O(1) per sample)
                    var xNorm: Float = 0
                    if allowUpdate {
                        vDSP_svesq(refBase, 1, &xNorm, invLen)
                    }

                    for i in 0..<count {
                        // Window `[i + 1 ... i + n]` matches shifting left by 1 and appending `refFrame[i]`
                        let windowPtr = refBase.advanced(by: i + 1)

                        var echoEstimate: Float = 0
                        vDSP_dotpr(weightBase, 1, windowPtr, 1, &echoEstimate, invLen)

                        let error = mic[i] - echoEstimate
                        output[i] = max(-1.0, min(1.0, error))

                        if allowUpdate {
                            let leaving = refBase[i]
                            let entering = refBase[i + n]
                            xNorm = max(0, xNorm - leaving * leaving + entering * entering)
                            var mu = stepSize * error / (xNorm + regularization)
                            if mu.isFinite {
                                mu = max(-0.5, min(0.5, mu))
                                vDSP_vsma(windowPtr, 1, &mu, weightBase, 1, weightBase, 1, invLen)
                            }
                        }
                    }
                }
            }

            // Persist the newest `n` reference samples for the next frame
            for i in 0..<n {
                state.refHistory[i] = state.slidingRefBuffer[count + i]
            }
            return output
        }
    }

    /// Processes a 16 kHz mono Int16 little-endian PCM frame in-place logically.
    /// Returns the original `Data` untouched when disabled.
    public func processMicPCM16(_ pcm16Data: Data) -> Data {
        guard isEnabled, pcm16Data.count >= 2 else { return pcm16Data }
        let micFloats = DuplexBinaryProtocol.pcm16DataToFloat32(pcm16Data)
        let cleaned = processMicSamples(micFloats)
        return DuplexBinaryProtocol.float32ToPCM16Data(cleaned)
    }
}

/// Captures system playback audio via `ScreenCaptureKit` (macOS 14+) with
/// `excludesCurrentProcessAudio = true` to avoid double-cancelling our own TTS.
public final class SystemAudioEchoCanceller: NSObject, @unchecked Sendable {
    public enum Status: Equatable, Sendable {
        case disabled
        case running
        case permissionPendingRestart
        case permissionDenied
        case unavailable(String)
    }

    public let canceller: NLMSAdaptiveEchoCanceller
    private let audioQueue = DispatchQueue(label: "com.duplexvoice.system-aec.audio", qos: .userInteractive)
    private let stateLock = OSAllocatedUnfairLock<(stream: SCStream?, status: Status)>(
        initialState: (nil, .disabled)
    )

    public var status: Status {
        stateLock.withLock { $0.status }
    }

    public var isEnabled: Bool {
        canceller.isEnabled
    }

    public init(canceller: NLMSAdaptiveEchoCanceller = NLMSAdaptiveEchoCanceller()) {
        self.canceller = canceller
        super.init()
    }

    public func processMicPCM16(_ pcm16Data: Data) -> Data {
        canceller.processMicPCM16(pcm16Data)
    }

    public func reset() {
        canceller.reset()
    }

    /// Enables or disables system-audio reference capture.
    /// Never throws or blocks microphone capture if Screen Recording permission is denied.
    @discardableResult
    public func setEnabled(_ enabled: Bool) async -> Status {
        if !enabled {
            await stop()
            return .disabled
        }
        return await start()
    }

    @discardableResult
    public func start() async -> Status {
        // Gracefully check Screen Recording permission before starting SCStream.
        // `CGRequestScreenCaptureAccess()` is asynchronous on macOS and requires restarting
        // the app after granting permission in System Settings; do not treat the immediate
        // preflight check as a hard failure.
        if !CGPreflightScreenCaptureAccess() {
            let grantedImmediately = CGRequestScreenCaptureAccess()
            if !grantedImmediately {
                canceller.isEnabled = false
                stateLock.withLock { $0.status = .permissionPendingRestart }
                return .permissionPendingRestart
            }
        }

        // Stop any existing stream first.
        await stop()

        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
            guard let display = content.displays.first else {
                canceller.isEnabled = false
                let s = Status.unavailable("未找到可用的显示设备")
                stateLock.withLock { $0.status = s }
                return s
            }

            let filter = SCContentFilter(display: display, excludingWindows: [])
            let config = SCStreamConfiguration()
            config.capturesAudio = true
            config.excludesCurrentProcessAudio = true
            config.sampleRate = DuplexBinaryProtocol.inputSampleRate
            config.channelCount = 1
            // Minimize video overhead since we only consume the audio track.
            config.width = 2
            config.height = 2
            config.showsCursor = false
            config.minimumFrameInterval = CMTime(value: 1, timescale: 1)

            let stream = SCStream(filter: filter, configuration: config, delegate: nil)
            try stream.addStreamOutput(self, type: .audio, sampleHandlerQueue: audioQueue)
            canceller.reset()
            canceller.isEnabled = true
            try await stream.startCapture()

            stateLock.withLock {
                $0.stream = stream
                $0.status = .running
            }
            return .running
        } catch {
            canceller.isEnabled = false
            let s = Status.unavailable(error.localizedDescription)
            stateLock.withLock {
                $0.stream = nil
                $0.status = s
            }
            return s
        }
    }

    public func stop() async {
        canceller.isEnabled = false
        let existing = stateLock.withLock { state -> SCStream? in
            let s = state.stream
            state.stream = nil
            state.status = .disabled
            return s
        }
        if let existing {
            try? await existing.stopCapture()
        }
    }
}

extension SystemAudioEchoCanceller: SCStreamOutput {
    public func stream(
        _ stream: SCStream,
        didOutputSampleBuffer sampleBuffer: CMSampleBuffer,
        of type: SCStreamOutputType
    ) {
        guard type == .audio, sampleBuffer.isValid else { return }
        guard let samples = Self.extractMonoFloat32Samples(from: sampleBuffer), !samples.isEmpty else {
            return
        }
        canceller.pushReferenceSamples(samples)
    }

    private static func extractMonoFloat32Samples(from sampleBuffer: CMSampleBuffer) -> [Float]? {
        guard let formatDesc = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(formatDesc)
        else {
            return nil
        }

        let asbd = asbdPtr.pointee
        let channels = max(1, Int(asbd.mChannelsPerFrame))
        let isFloat = (asbd.mFormatFlags & kAudioFormatFlagIsFloat) != 0
        let isNonInterleaved = (asbd.mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0
        let numSamples = CMSampleBufferGetNumSamples(sampleBuffer)
        guard numSamples > 0 else { return nil }

        guard let blockBuffer = CMSampleBufferGetDataBuffer(sampleBuffer) else { return nil }
        var totalLength = 0
        var dataPointer: UnsafeMutablePointer<Int8>?
        let status = CMBlockBufferGetDataPointer(
            blockBuffer,
            atOffset: 0,
            lengthAtOffsetOut: nil,
            totalLengthOut: &totalLength,
            dataPointerOut: &dataPointer
        )
        guard status == kCMBlockBufferNoErr, let dataPointer, totalLength > 0 else { return nil }

        if isFloat && asbd.mBitsPerChannel == 32 {
            let floatCount = totalLength / MemoryLayout<Float>.size
            let floatPtr = UnsafeRawPointer(dataPointer).assumingMemoryBound(to: Float.self)
            if channels == 1 {
                let count = min(numSamples, floatCount)
                return Array(UnsafeBufferPointer(start: floatPtr, count: count))
            }
            var mono = [Float](repeating: 0, count: numSamples)
            let invCh = 1.0 / Float(channels)
            if isNonInterleaved {
                let stride = numSamples
                for i in 0..<numSamples {
                    var sum: Float = 0
                    for ch in 0..<channels {
                        let idx = ch * stride + i
                        if idx < floatCount { sum += floatPtr[idx] }
                    }
                    mono[i] = sum * invCh
                }
            } else {
                for i in 0..<numSamples {
                    var sum: Float = 0
                    for ch in 0..<channels {
                        let idx = i * channels + ch
                        if idx < floatCount { sum += floatPtr[idx] }
                    }
                    mono[i] = sum * invCh
                }
            }
            return mono
        }

        if !isFloat && asbd.mBitsPerChannel == 16 {
            let int16Count = totalLength / MemoryLayout<Int16>.size
            let int16Ptr = UnsafeRawPointer(dataPointer).assumingMemoryBound(to: Int16.self)
            let scale: Float = 1.0 / 32768.0
            if channels == 1 {
                let count = min(numSamples, int16Count)
                var mono = [Float](repeating: 0, count: count)
                for i in 0..<count { mono[i] = Float(int16Ptr[i]) * scale }
                return mono
            }
            var mono = [Float](repeating: 0, count: numSamples)
            let invCh = scale / Float(channels)
            for i in 0..<numSamples {
                var sum: Float = 0
                for ch in 0..<channels {
                    let idx = i * channels + ch
                    if idx < int16Count { sum += Float(int16Ptr[idx]) }
                }
                mono[i] = sum * invCh
            }
            return mono
        }

        return nil
    }
}
