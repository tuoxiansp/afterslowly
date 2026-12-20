import Foundation

// MARK: - Binary Audio Protocol (<III header + PCM16 LE mono)

/// Errors thrown while decoding binary audio frames from `/ws/duplex`.
public enum DuplexProtocolError: Error, Equatable, Sendable {
    case truncatedHeader(actualBytes: Int)
    case emptyPayload
    case misalignedPCM16Payload(payloadBytes: Int)
    case invalidSampleRate(UInt32)
}

/// Decoded binary TTS audio frame received from `/ws/duplex`.
/// Wire format: 12-byte little-endian header `<III` (`turn_id`, `seq`, `sample_rate`)
/// followed by raw little-endian signed 16-bit mono PCM samples.
public struct TTSAudioFrame: Equatable, Sendable {
    public let turnId: Int
    public let seq: Int
    public let sampleRate: Int
    public let pcm16Data: Data

    public var sampleCount: Int {
        pcm16Data.count / 2
    }

    public var durationSeconds: Double {
        guard sampleRate > 0 else { return 0 }
        return Double(sampleCount) / Double(sampleRate)
    }

    public init(turnId: Int, seq: Int, sampleRate: Int, pcm16Data: Data) {
        self.turnId = turnId
        self.seq = seq
        self.sampleRate = sampleRate
        self.pcm16Data = pcm16Data
    }
}

/// Acoustic loudness snapshot computed from PCM samples.
public struct AudioEnergyMetrics: Equatable, Sendable {
    public let rms: Double
    public let dbfs: Double
    /// Normalized loudness in [0, 1] matching `CompanionStore` (`[-58, -12]` dBFS).
    public let normalized: Double

    public static let silence = AudioEnergyMetrics(rms: 0, dbfs: -120, normalized: 0)

    public init(rms: Double, dbfs: Double, normalized: Double) {
        self.rms = rms
        self.dbfs = dbfs
        self.normalized = normalized
    }
}

/// Helpers for encoding/decoding binary WebSocket frames and PCM16 buffers.
public enum DuplexBinaryProtocol {
    public static let headerSize = 12
    public static let inputSampleRate = 16_000
    /// 80 ms @ 16 kHz = 1280 mono Int16 samples = 2560 bytes.
    public static let preferredMicFrameSamples = 1_280
    public static let preferredMicFrameBytes = preferredMicFrameSamples * MemoryLayout<Int16>.size

    /// Decodes a server -> client binary TTS frame (`<III` little-endian header + PCM16 LE mono).
    public static func decodeTTSAudioFrame(_ data: Data) throws -> TTSAudioFrame {
        guard data.count >= headerSize else {
            throw DuplexProtocolError.truncatedHeader(actualBytes: data.count)
        }

        let turnIdRaw = readUInt32LE(data, offset: 0)
        let seqRaw = readUInt32LE(data, offset: 4)
        let sampleRateRaw = readUInt32LE(data, offset: 8)

        guard sampleRateRaw > 0 else {
            throw DuplexProtocolError.invalidSampleRate(sampleRateRaw)
        }

        let payloadStart = data.index(data.startIndex, offsetBy: headerSize)
        let payload = Data(data[payloadStart...])
        guard !payload.isEmpty else {
            throw DuplexProtocolError.emptyPayload
        }
        guard payload.count % 2 == 0 else {
            throw DuplexProtocolError.misalignedPCM16Payload(payloadBytes: payload.count)
        }

        return TTSAudioFrame(
            turnId: Int(turnIdRaw),
            seq: Int(seqRaw),
            sampleRate: Int(sampleRateRaw),
            pcm16Data: payload
        )
    }

    /// Encodes a `<III` binary TTS frame (useful for loopback tests and tooling).
    public static func encodeTTSAudioFrame(
        turnId: UInt32,
        seq: UInt32,
        sampleRate: UInt32,
        pcm16Data: Data
    ) -> Data {
        var out = Data(capacity: headerSize + pcm16Data.count)
        appendUInt32LE(turnId, to: &out)
        appendUInt32LE(seq, to: &out)
        appendUInt32LE(sampleRate, to: &out)
        out.append(pcm16Data)
        return out
    }

    /// Converts normalized mono Float32 samples in `[-1.0, 1.0]` to little-endian signed 16-bit PCM bytes.
    public static func float32ToPCM16Data(_ samples: [Float]) -> Data {
        guard !samples.isEmpty else { return Data() }
        var out = Data(count: samples.count * 2)
        out.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            samples.withUnsafeBufferPointer { src in
                for i in 0..<src.count {
                    let sample = src[i]
                    let clamped: Float = sample.isFinite ? min(1.0, max(-1.0, sample)) : 0.0
                    let scaled = clamped < 0 ? (clamped * 32768.0) : (clamped * 32767.0)
                    let clampedInt = max(-32768.0, min(32767.0, Double(scaled).rounded()))
                    let le = Int16(clampedInt).littleEndian
                    base.storeBytes(of: le, toByteOffset: i * 2, as: Int16.self)
                }
            }
        }
        return out
    }

    /// Decodes little-endian signed 16-bit PCM bytes directly into a preallocated `Float` buffer.
    public static func decodePCM16ToFloat32Buffer(
        _ data: Data,
        destination: UnsafeMutablePointer<Float>,
        sampleCount: Int
    ) {
        guard sampleCount > 0 else { return }
        let scale: Float = 1.0 / 32768.0
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            for i in 0..<sampleCount {
                let rawInt16 = base.loadUnaligned(fromByteOffset: i * 2, as: Int16.self)
                destination[i] = Float(Int16(littleEndian: rawInt16)) * scale
            }
        }
    }

    /// Converts little-endian signed 16-bit PCM bytes to normalized Float32 samples in `[-1.0, 1.0]`.
    public static func pcm16DataToFloat32(_ data: Data) -> [Float] {
        let sampleCount = data.count / 2
        guard sampleCount > 0 else { return [] }
        return [Float](unsafeUninitializedCapacity: sampleCount) { buffer, initializedCount in
            if let dst = buffer.baseAddress {
                decodePCM16ToFloat32Buffer(data, destination: dst, sampleCount: sampleCount)
            }
            initializedCount = sampleCount
        }
    }

    /// Computes RMS, dBFS, and `[0, 1]` normalized energy from little-endian PCM16 bytes.
    public static func computeEnergy(pcm16Data: Data) -> AudioEnergyMetrics {
        let sampleCount = pcm16Data.count / 2
        guard sampleCount > 0 else { return .silence }
        var sumSquaresInt: Int64 = 0
        pcm16Data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            for i in 0..<sampleCount {
                let rawInt16 = base.loadUnaligned(fromByteOffset: i * 2, as: Int16.self)
                let sample = Int64(Int16(littleEndian: rawInt16))
                sumSquaresInt &+= sample * sample
            }
        }
        let invScaleSq = 1.0 / (32768.0 * 32768.0)
        let meanSquare = (Double(sumSquaresInt) * invScaleSq) / Double(sampleCount)
        return metricsFromMeanSquare(meanSquare)
    }

    /// Computes RMS, dBFS, and `[0, 1]` normalized energy from Float32 samples.
    public static func computeEnergy(floatSamples: [Float]) -> AudioEnergyMetrics {
        guard !floatSamples.isEmpty else { return .silence }
        var sumSquares: Double = 0.0
        for sample in floatSamples where sample.isFinite {
            let v = Double(sample)
            sumSquares += v * v
        }
        return metricsFromMeanSquare(sumSquares / Double(floatSamples.count))
    }

    private static func metricsFromMeanSquare(_ meanSquare: Double) -> AudioEnergyMetrics {
        guard meanSquare > 1e-12 else { return .silence }
        let rms = sqrt(meanSquare)
        let dbfs = 20.0 * log10(rms)
        let normalized = min(1.0, max(0.0, (dbfs + 58.0) / 46.0))
        return AudioEnergyMetrics(rms: rms, dbfs: dbfs, normalized: normalized)
    }

    private static func readUInt32LE(_ data: Data, offset: Int) -> UInt32 {
        let idx0 = data.index(data.startIndex, offsetBy: offset)
        let b0 = UInt32(data[idx0])
        let b1 = UInt32(data[data.index(idx0, offsetBy: 1)]) << 8
        let b2 = UInt32(data[data.index(idx0, offsetBy: 2)]) << 16
        let b3 = UInt32(data[data.index(idx0, offsetBy: 3)]) << 24
        return b0 | b1 | b2 | b3
    }

    private static func appendUInt32LE(_ value: UInt32, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }
}

// MARK: - Outgoing Client -> Server JSON Control Messages (Wire Contract v1: 5 types)

/// Control messages sent by the macOS client over `/ws/duplex` as JSON text frames.
/// Wire Contract v1 client->server JSON messages:
/// `playback_done`, `config`, `reset`, `cancel`, `text`. Keepalive uses native RFC 6455 WebSocket pings.
public enum DuplexClientMessage: Equatable, Sendable {
    case playbackDone(turnId: Int)
    case config(ttsSpeed: Double)
    case reset(resetHistory: Bool)
    case cancel
    case text(String)

    public func encodeJSONData() throws -> Data {
        switch self {
        case .playbackDone(let turnId):
            return try JSONEncoder().encode(PlaybackDonePayload(turnId: turnId))
        case .config(let ttsSpeed):
            let clamped = CompanionStore.clampSpeed(ttsSpeed)
            return try JSONEncoder().encode(ConfigPayload(ttsSpeed: clamped))
        case .reset(let resetHistory):
            return try JSONEncoder().encode(ResetPayload(resetHistory: resetHistory))
        case .cancel:
            return try JSONEncoder().encode(CancelPayload())
        case .text(let value):
            return try JSONEncoder().encode(TextPayload(text: value))
        }
    }

    public func encodeJSONString() throws -> String {
        let data = try encodeJSONData()
        return String(decoding: data, as: UTF8.self)
    }

    private struct PlaybackDonePayload: Encodable {
        let type = "playback_done"
        let turnId: Int

        enum CodingKeys: String, CodingKey {
            case type
            case turnId = "turn_id"
        }
    }

    private struct ConfigPayload: Encodable {
        let type = "config"
        let ttsSpeed: Double

        enum CodingKeys: String, CodingKey {
            case type
            case ttsSpeed = "tts_speed"
        }
    }

    private struct ResetPayload: Encodable {
        let type = "reset"
        let resetHistory: Bool

        enum CodingKeys: String, CodingKey {
            case type
            case resetHistory = "reset_history"
        }
    }

    private struct CancelPayload: Encodable {
        let type = "cancel"
    }

    private struct TextPayload: Encodable {
        let type = "text"
        let text: String
    }
}

// MARK: - Incoming Server -> Client JSON Events (Wire Contract v1: 8 types)

/// v1 `session`: `{session_id?, ready, phase, state, audio, tts_speed, models}`.
public struct SessionEventPayload: Codable, Equatable, Sendable {
    public let sessionId: String?
    public let ready: Bool
    public let phase: RuntimePhase
    public let state: DuplexState
    public let audio: AudioConfigPayload?
    public let ttsSpeed: Double?
    public let models: [String: String]?

    enum CodingKeys: String, CodingKey {
        case sessionId = "session_id"
        case ready
        case phase
        case state
        case audio
        case ttsSpeed = "tts_speed"
        case models
    }

    public init(
        sessionId: String? = nil,
        ready: Bool,
        phase: RuntimePhase,
        state: DuplexState = .idle,
        audio: AudioConfigPayload? = nil,
        ttsSpeed: Double? = nil,
        models: [String: String]? = nil
    ) {
        self.sessionId = sessionId
        self.ready = ready
        self.phase = phase
        self.state = state
        self.audio = audio
        self.ttsSpeed = ttsSpeed
        self.models = models
    }
}

/// v1 `state`: `{state, turn_id, reason?}`.
public struct StateEventPayload: Codable, Equatable, Sendable {
    public let state: DuplexState
    public let turnId: Int?
    public let reason: String?

    enum CodingKeys: String, CodingKey {
        case state
        case turnId = "turn_id"
        case reason
    }

    public init(state: DuplexState, turnId: Int? = nil, reason: String? = nil) {
        self.state = state
        self.turnId = turnId
        self.reason = reason
    }
}

/// v1 `subtitle`: `{turn_id, seq, clause_id, text}` — emitted once per clause bound to its first audio chunk `seq`.
public struct SubtitleEventPayload: Codable, Equatable, Sendable {
    public let turnId: Int
    public let seq: Int
    public let clauseId: Int
    public let text: String

    enum CodingKeys: String, CodingKey {
        case turnId = "turn_id"
        case seq
        case clauseId = "clause_id"
        case text
    }

    public init(turnId: Int, seq: Int, clauseId: Int, text: String) {
        self.turnId = turnId
        self.seq = seq
        self.clauseId = clauseId
        self.text = text
    }
}

/// Speaker role in v1 `transcript` events.
public enum TranscriptRole: String, Codable, Equatable, Sendable {
    case user
    case assistant
}

/// v1 `transcript`: `{turn_id, role: "user"|"assistant", text, final, cancelled?}`.
public struct TranscriptEventPayload: Codable, Equatable, Sendable {
    public let turnId: Int
    public let role: TranscriptRole
    public let text: String
    public let isFinal: Bool
    public let cancelled: Bool?

    enum CodingKeys: String, CodingKey {
        case turnId = "turn_id"
        case role
        case text
        case isFinal = "final"
        case cancelled
    }

    public init(
        turnId: Int,
        role: TranscriptRole,
        text: String,
        isFinal: Bool,
        cancelled: Bool? = nil
    ) {
        self.turnId = turnId
        self.role = role
        self.text = text
        self.isFinal = isFinal
        self.cancelled = cancelled
    }
}

/// v1 `tts_done`: `{turn_id, cancelled?}`.
public struct TTSDoneEventPayload: Codable, Equatable, Sendable {
    public let turnId: Int
    public let cancelled: Bool?

    enum CodingKeys: String, CodingKey {
        case turnId = "turn_id"
        case cancelled
    }

    public init(turnId: Int, cancelled: Bool? = nil) {
        self.turnId = turnId
        self.cancelled = cancelled
    }
}

/// v1 `audio_clear`: `{turn_id, new_turn_id, reason?}`.
public struct AudioClearEventPayload: Codable, Equatable, Sendable {
    public let turnId: Int
    public let newTurnId: Int?
    public let reason: String?

    enum CodingKeys: String, CodingKey {
        case turnId = "turn_id"
        case newTurnId = "new_turn_id"
        case reason
    }

    public var resolvedNewTurnId: Int {
        newTurnId ?? (turnId + 1)
    }

    public init(turnId: Int, newTurnId: Int? = nil, reason: String? = nil) {
        self.turnId = turnId
        self.newTurnId = newTurnId
        self.reason = reason
    }
}

/// v1 `task`: `{task_id, title, status, summary?, turn_id?}`.
public struct TaskEventPayload: Codable, Equatable, Sendable {
    public let taskId: String
    public let title: String
    public let status: BackgroundTaskStatus
    public let summary: String?
    public let turnId: Int?

    enum CodingKeys: String, CodingKey {
        case taskId = "task_id"
        case title
        case status
        case summary
        case turnId = "turn_id"
    }

    public init(
        taskId: String,
        title: String,
        status: BackgroundTaskStatus,
        summary: String? = nil,
        turnId: Int? = nil
    ) {
        self.taskId = taskId
        self.title = title
        self.status = status
        self.summary = summary
        self.turnId = turnId
    }
}

/// v1 `error`: `{code, message, recoverable, turn_id?}`.
public struct ServerErrorEventPayload: Codable, Equatable, Sendable {
    public let code: String
    public let message: String
    public let recoverable: Bool
    public let turnId: Int?

    enum CodingKeys: String, CodingKey {
        case code
        case message
        case recoverable
        case turnId = "turn_id"
    }

    public init(code: String, message: String, recoverable: Bool, turnId: Int? = nil) {
        self.code = code
        self.message = message
        self.recoverable = recoverable
        self.turnId = turnId
    }
}

/// Strongly-typed Wire Contract v1 server -> client JSON events on `/ws/duplex`.
public enum DuplexServerEvent: Equatable, Sendable {
    case session(SessionEventPayload)
    case state(StateEventPayload)
    case subtitle(SubtitleEventPayload)
    case transcript(TranscriptEventPayload)
    case ttsDone(TTSDoneEventPayload)
    case audioClear(AudioClearEventPayload)
    case task(TaskEventPayload)
    case error(ServerErrorEventPayload)
    case unknown(String)

    private struct TypeEnvelope: Decodable {
        let type: String
    }

    public static func decode(fromJSONString text: String) throws -> DuplexServerEvent {
        try decode(from: Data(text.utf8))
    }

    public static func decode(from data: Data) throws -> DuplexServerEvent {
        let decoder = JSONDecoder()
        let envelope = try decoder.decode(TypeEnvelope.self, from: data)
        switch envelope.type {
        case "session":
            return .session(try decoder.decode(SessionEventPayload.self, from: data))
        case "state":
            return .state(try decoder.decode(StateEventPayload.self, from: data))
        case "subtitle":
            return .subtitle(try decoder.decode(SubtitleEventPayload.self, from: data))
        case "transcript":
            return .transcript(try decoder.decode(TranscriptEventPayload.self, from: data))
        case "tts_done":
            return .ttsDone(try decoder.decode(TTSDoneEventPayload.self, from: data))
        case "audio_clear":
            return .audioClear(try decoder.decode(AudioClearEventPayload.self, from: data))
        case "task":
            return .task(try decoder.decode(TaskEventPayload.self, from: data))
        case "error":
            return .error(try decoder.decode(ServerErrorEventPayload.self, from: data))
        default:
            return .unknown(envelope.type)
        }
    }
}
