import Foundation

/// High-level full-duplex voice state mirroring `afterslowly/core/interfaces.py` (`DuplexState`).
public enum DuplexState: String, Codable, Sendable, CaseIterable {
    case idle
    case listening
    case thinking
    case speaking
    case interrupted

    public var displayNameZH: String {
        switch self {
        case .idle: return "静默待机"
        case .listening: return "正在聆听"
        case .thinking: return "正在思考"
        case .speaking: return "正在回复"
        case .interrupted: return "已打断"
        }
    }
}

/// User-selectable desktop startup & standby behavior.
public enum StandbyMode: String, Codable, Sendable, CaseIterable {
    /// Default: start with microphone open on launch for always-on, hands-free full-duplex conversation.
    case alwaysOn = "always_on"
    /// Optional: start muted on launch; press global hotkey to toggle microphone on/off.
    case hotkeyStandby = "hotkey_standby"

    public var displayTitle: String {
        switch self {
        case .alwaysOn:
            return "开机自动开麦 · 全时聆听"
        case .hotkeyStandby:
            return "开机静音 · 按热键开/关麦"
        }
    }

    public var shortLabel: String {
        switch self {
        case .alwaysOn:
            return "全时聆听"
        case .hotkeyStandby:
            return "开机静音"
        }
    }
}

/// Zero-UI preset choices for the global listen/mute toggle hotkey (avoids conflicts with Spotlight/Raycast/IME).
public enum ToggleListeningHotkeyPreset: String, Codable, Sendable, CaseIterable {
    case optionSpace = "option_space"
    case controlOptionSpace = "control_option_space"
    case optionA = "option_a"

    public var displayLabel: String {
        switch self {
        case .optionSpace:
            return "⌥Space"
        case .controlOptionSpace:
            return "⌃⌥Space"
        case .optionA:
            return "⌥A"
        }
    }

    public var menuKeyEquivalent: String {
        switch self {
        case .optionSpace, .controlOptionSpace:
            return " "
        case .optionA:
            return "a"
        }
    }
}

/// Connection & readiness lifecycle for the After Slowly voice runtime.
public enum BackendConnectionPhase: Equatable, Sendable {
    case disconnected
    case starting
    case loadingModels
    case ready
    case error(String)

    public var displayText: String {
        displayText(isRemote: false)
    }

    public func displayText(isRemote: Bool) -> String {
        switch self {
        case .disconnected:
            return isRemote ? "远端后端未连接" : "后端未连接"
        case .starting:
            return isRemote ? "正在连接远端语音服务…" : "正在启动本地语音服务…"
        case .loadingModels:
            return isRemote ? "远端正在加载模型…" : "正在加载语音模型…"
        case .ready:
            return isRemote ? "远端模型就绪" : "本地模型就绪"
        case .error(let message):
            return "后端异常：\(message)"
        }
    }

    public var isReady: Bool {
        if case .ready = self { return true }
        return false
    }
}

/// Wire Contract v1 runtime readiness phase (`GET /health` & WS `session`).
public enum RuntimePhase: String, Codable, Equatable, Sendable {
    case loading
    case ready
    case error
}

/// Wire Contract v1 audio sample-rate descriptor (`GET /health` & WS `session`).
public struct AudioConfigPayload: Codable, Equatable, Sendable {
    public let inHz: Int
    public let outHz: Int

    enum CodingKeys: String, CodingKey {
        case inHz = "in_hz"
        case outHz = "out_hz"
    }

    public init(inHz: Int = 16_000, outHz: Int = 24_000) {
        self.inHz = inHz
        self.outHz = outHz
    }
}

/// Wire Contract v1 response payload from `GET /health` (sole standard HTTP endpoint).
public struct BackendHealthResponse: Codable, Equatable, Sendable {
    public let ok: Bool
    public let ready: Bool
    public let phase: RuntimePhase
    public let version: String
    public let audio: AudioConfigPayload
    public let ttsSpeed: Double
    public let activeSessions: Int
    public let activeTasks: Int
    public let models: [String: String]
    public let error: String?
    public let loadingStage: String?
    public let modelStatus: [String: String]?
    public let modelErrors: [String: String]?

    enum CodingKeys: String, CodingKey {
        case ok
        case ready
        case phase
        case version
        case audio
        case ttsSpeed = "tts_speed"
        case activeSessions = "active_sessions"
        case activeTasks = "active_tasks"
        case models
        case error
        case loadingStage = "loading_stage"
        case modelStatus = "model_status"
        case modelErrors = "model_errors"
    }

    public init(
        ok: Bool,
        ready: Bool,
        phase: RuntimePhase,
        version: String = "1",
        audio: AudioConfigPayload = AudioConfigPayload(),
        ttsSpeed: Double = 1.2,
        activeSessions: Int = 0,
        activeTasks: Int = 0,
        models: [String: String] = [:],
        error: String? = nil,
        loadingStage: String? = nil,
        modelStatus: [String: String]? = nil,
        modelErrors: [String: String]? = nil
    ) {
        self.ok = ok
        self.ready = ready
        self.phase = phase
        self.version = version
        self.audio = audio
        self.ttsSpeed = ttsSpeed
        self.activeSessions = activeSessions
        self.activeTasks = activeTasks
        self.models = models
        self.error = error
        self.loadingStage = loadingStage
        self.modelStatus = modelStatus
        self.modelErrors = modelErrors
    }
}

/// Lifecycle state of an asynchronous background ADE task (Wire Contract v1 `task` event).
public enum BackgroundTaskStatus: String, Codable, Equatable, Sendable {
    case running
    case needsInput = "needs_input"
    case done
    case failed
    case cancelled

    public var isTerminal: Bool {
        switch self {
        case .running, .needsInput:
            return false
        case .done, .failed, .cancelled:
            return true
        }
    }

    public var displayNameZH: String {
        switch self {
        case .running: return "进行中"
        case .needsInput: return "待确认"
        case .done: return "已完成"
        case .failed: return "失败"
        case .cancelled: return "已取消"
        }
    }
}

/// Background ADE task displayed in the ultra-minimal upper-right peripheral whisper indicator.
public struct ActiveTaskItem: Identifiable, Equatable, Sendable {
    public let taskID: String
    public let title: String
    public let status: BackgroundTaskStatus
    public let summary: String?
    public let updatedAt: Date

    public var id: String { taskID }

    public init(
        taskID: String,
        title: String,
        status: BackgroundTaskStatus,
        summary: String? = nil,
        updatedAt: Date = Date()
    ) {
        self.taskID = taskID
        self.title = title
        self.status = status
        self.summary = summary
        self.updatedAt = updatedAt
    }

    /// Compact single-line text (max 22 characters) for the right-edge peripheral whisper.
    public var compactDisplayText: String {
        let trimmedTitle = title.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedSummary = summary?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let raw = !trimmedTitle.isEmpty ? trimmedTitle : trimmedSummary
        guard !raw.isEmpty else { return "后台任务" }
        return Self.truncate(raw, maxCharacters: 22)
    }

    public static func truncate(_ text: String, maxCharacters: Int) -> String {
        guard maxCharacters > 1, text.count > maxCharacters else { return text }
        return String(text.prefix(maxCharacters - 1)) + "…"
    }
}

/// One displayed subtitle clause on the right edge of the desktop.
public struct SubtitleLine: Identifiable, Equatable, Sendable {
    public let id: String
    public let turnId: Int
    public let clauseId: Int
    public let text: String
    public let createdAt: Date

    public init(turnId: Int, clauseId: Int, text: String, createdAt: Date = Date()) {
        self.id = "\(turnId)-\(clauseId)-\(createdAt.timeIntervalSince1970)"
        self.turnId = turnId
        self.clauseId = clauseId
        self.text = text
        self.createdAt = createdAt
    }
}

/// Short-lived whisper toast on the right edge when toggling standby mode or hotkeys.
public struct EphemeralNotice: Identifiable, Equatable, Sendable {
    public let id: UUID
    public let text: String
    public let symbolName: String

    public init(text: String, symbolName: String) {
        self.id = UUID()
        self.text = text
        self.symbolName = symbolName
    }
}

/// Endpoint configuration for connecting to a local or remote Python duplex server.
public struct AppEndpointConfig: Equatable, Sendable {
    public static let defaultHost = "127.0.0.1"
    public static let defaultPort = 8765
    public static let defaultServerURLDefaultsKey = "duplex.desktop.server_url"
    public static let defaultLocal = AppEndpointConfig(host: defaultHost, port: defaultPort, scheme: "http")

    public let scheme: String
    public let host: String
    public let port: Int

    public init(
        host: String = ProcessInfo.processInfo.environment["DUPLEX_HOST"] ?? AppEndpointConfig.defaultHost,
        port: Int = Int(ProcessInfo.processInfo.environment["DUPLEX_PORT"] ?? "") ?? AppEndpointConfig.defaultPort,
        scheme: String = "http"
    ) {
        let trimmedScheme = scheme.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        self.scheme = (trimmedScheme == "https" || trimmedScheme == "wss") ? "https" : "http"
        let trimmedHost = host.trimmingCharacters(in: .whitespacesAndNewlines)
        let unwrappedHost: String
        if trimmedHost.hasPrefix("["), trimmedHost.hasSuffix("]"), trimmedHost.count > 2 {
            unwrappedHost = String(trimmedHost.dropFirst().dropLast())
        } else {
            unwrappedHost = trimmedHost
        }
        self.host = unwrappedHost.isEmpty ? Self.defaultHost : unwrappedHost
        self.port = (1...65535).contains(port) ? port : Self.defaultPort
    }

    /// Parses a user-supplied server address such as `http://192.168.1.100:8765`,
    /// `ws://192.168.1.100:8765/ws/duplex`, `https://voice.example.com`, or `192.168.1.100:8765`.
    public static func parse(_ raw: String) -> AppEndpointConfig? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains(where: { $0.isWhitespace }) else {
            return nil
        }

        let hasScheme = trimmed.contains("://")
        let candidate = hasScheme ? trimmed : "http://\(trimmed)"
        guard let components = URLComponents(string: candidate) else {
            return nil
        }

        let rawScheme = (components.scheme ?? "http").lowercased()
        let normalizedScheme: String
        switch rawScheme {
        case "http", "ws":
            normalizedScheme = "http"
        case "https", "wss":
            normalizedScheme = "https"
        default:
            return nil
        }

        guard let parsedHost = components.host?.trimmingCharacters(in: .whitespacesAndNewlines),
              !parsedHost.isEmpty
        else {
            return nil
        }

        let parsedPort: Int
        if let explicitPort = components.port {
            guard (1...65535).contains(explicitPort) else { return nil }
            parsedPort = explicitPort
        } else {
            parsedPort = (normalizedScheme == "https") ? 443 : defaultPort
        }

        return AppEndpointConfig(host: parsedHost, port: parsedPort, scheme: normalizedScheme)
    }

    /// Resolves the active server endpoint with precedence:
    /// 1. `AFTERSLOWLY_SERVER_URL` / `DUPLEX_SERVER_URL` environment variable
    /// 2. Persisted `UserDefaults` server URL (`duplex.desktop.server_url`)
    /// 3. `AFTERSLOWLY_HOST`/`PORT` or legacy `DUPLEX_HOST`/`PORT` environment variables
    /// 4. Local default (`http://127.0.0.1:8765`)
    public static func resolve(
        defaults: UserDefaults = .standard,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        defaultsKey: String = defaultServerURLDefaultsKey
    ) -> AppEndpointConfig {
        let envURLRaw = environment["AFTERSLOWLY_SERVER_URL"] ?? environment["DUPLEX_SERVER_URL"]
        if let envURL = envURLRaw?.trimmingCharacters(in: .whitespacesAndNewlines),
           !envURL.isEmpty,
           let parsed = parse(envURL) {
            return parsed
        }
        if let savedURL = defaults.string(forKey: defaultsKey),
           let parsed = parse(savedURL) {
            return parsed
        }
        let envHost = (environment["AFTERSLOWLY_HOST"] ?? environment["DUPLEX_HOST"])?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let envPort = (environment["AFTERSLOWLY_PORT"] ?? environment["DUPLEX_PORT"])
            .flatMap { Int($0.trimmingCharacters(in: .whitespacesAndNewlines)) }
        if (envHost?.isEmpty == false) || envPort != nil {
            return AppEndpointConfig(
                host: (envHost?.isEmpty == false ? envHost! : defaultHost),
                port: envPort ?? defaultPort
            )
        }
        return .defaultLocal
    }

    /// True when the configured host targets the local loopback interface (`127.0.0.0/8`, `localhost`, `::1`).
    /// Non-loopback hosts operate in pure thin-client mode and skip launching a local Python backend.
    public var isLoopback: Bool {
        let lowered = host.lowercased()
        if lowered == "localhost" || lowered == "::1" || lowered == "127.0.0.1" {
            return true
        }
        let octets = lowered.split(separator: ".")
        if octets.count == 4, octets.first == "127", octets.allSatisfy({ UInt8($0) != nil }) {
            return true
        }
        return false
    }

    public var isRemote: Bool {
        !isLoopback
    }

    private var formattedHost: String {
        host.contains(":") ? "[\(host)]" : host
    }

    public var displayAddress: String {
        "\(formattedHost):\(port)"
    }

    public var normalizedURLString: String {
        "\(scheme)://\(formattedHost):\(port)"
    }

    public var httpBaseURL: URL {
        URL(string: "\(scheme)://\(formattedHost):\(port)")!
    }

    public var healthURL: URL {
        httpBaseURL.appendingPathComponent("health")
    }

    public var webSocketURL: URL {
        let wsScheme = (scheme == "https") ? "wss" : "ws"
        return URL(string: "\(wsScheme)://\(formattedHost):\(port)/ws/duplex")!
    }
}

/// Key uniquely identifying an audio chunk + its accompanying v1 `subtitle` clause.
public struct AudioChunkKey: Hashable, Sendable {
    public let turnId: Int
    public let seq: Int

    public init(turnId: Int, seq: Int) {
        self.turnId = turnId
        self.seq = seq
    }
}
