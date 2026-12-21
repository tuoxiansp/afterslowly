import Foundation

/// Manages discovery, v1 `GET /health` polling, optional `afterslowly start` fallback launch,
/// and clean shutdown of a locally spawned After Slowly voice runtime.
@MainActor
public final class BackendProcessManager {
    public struct LaunchCommand: Equatable, Sendable {
        public let executableURL: URL
        public let arguments: [String]
        public let workingDirectory: URL?

        public init(executableURL: URL, arguments: [String], workingDirectory: URL?) {
            self.executableURL = executableURL
            self.arguments = arguments
            self.workingDirectory = workingDirectory
        }
    }

    public struct RestartRequestPayload: Codable, Equatable, Sendable {
        public let version: Int
        public let requestedAt: Double
        public let reason: String
        public let source: String
        public let announce: String?

        enum CodingKeys: String, CodingKey {
            case version
            case requestedAt = "requested_at"
            case reason
            case source
            case announce
        }

        public init(
            version: Int = 1,
            requestedAt: Double = Date().timeIntervalSince1970,
            reason: String = "desktop_restart",
            source: String = "macos_app",
            announce: String? = nil
        ) {
            self.version = version
            self.requestedAt = requestedAt
            self.reason = reason
            self.source = source
            self.announce = announce
        }
    }

    public nonisolated static let instanceDirDefaultsKey = "afterslowly.instance_dir"
    public nonisolated static let legacyInstanceDirDefaultsKey = "duplex.desktop.instance_dir"
    public nonisolated static let restartRequestRelativePath = "logs/.restart-request.json"

    public private(set) var endpoint: AppEndpointConfig
    private let store: CompanionStore
    private let session: URLSession
    private let defaults: UserDefaults
    private let environment: [String: String]?

    private var managedProcess: Process?
    private var logFileHandle: FileHandle?
    private var monitorTask: Task<Void, Never>?
    private var isStopping: Bool = false
    private var isLaunchingProcess: Bool = false
    private var isRestartingBackend: Bool = false
    private var hasAttemptedAutoStart: Bool = false
    private var autoLaunchIfOffline: Bool = true
    private var externalRestartGraceUntilUptime: TimeInterval = 0
    private var sawExternalRestartTransition: Bool = false

    /// True only when pointing at a local loopback address; remote/LAN hosts run in thin-client mode.
    public var shouldManageLocalBackend: Bool {
        endpoint.isLoopback
    }

    public init(
        endpoint: AppEndpointConfig = AppEndpointConfig(),
        store: CompanionStore,
        session: URLSession? = nil,
        defaults: UserDefaults = .standard,
        environment: [String: String]? = nil
    ) {
        self.endpoint = endpoint
        self.store = store
        self.defaults = defaults
        self.environment = environment

        if let session {
            self.session = session
        } else {
            let cfg = URLSessionConfiguration.ephemeral
            cfg.timeoutIntervalForRequest = 2.5
            cfg.timeoutIntervalForResource = 4.0
            self.session = URLSession(configuration: cfg)
        }
    }

    public func updateEndpoint(_ newEndpoint: AppEndpointConfig, autoLaunchIfOffline: Bool? = nil) {
        let shouldAutoLaunch = autoLaunchIfOffline ?? self.autoLaunchIfOffline
        if newEndpoint != endpoint {
            shutdownIfManaged()
            self.endpoint = newEndpoint
        }
        externalRestartGraceUntilUptime = 0
        sawExternalRestartTransition = false
        store.backendPhase = .disconnected
        store.models = [:]
        store.modelStatus = [:]
        store.modelErrors = [:]
        store.loadingStage = nil
        startMonitoring(autoLaunchIfOffline: shouldAutoLaunch)
    }

    public func startMonitoring(autoLaunchIfOffline: Bool = true) {
        startMonitoring(autoLaunchIfOffline: autoLaunchIfOffline, initialPollDelay: nil)
    }

    private func startMonitoring(autoLaunchIfOffline: Bool, initialPollDelay: Duration?) {
        stopMonitoring()
        self.autoLaunchIfOffline = autoLaunchIfOffline
        isStopping = false
        hasAttemptedAutoStart = false

        monitorTask = Task { [weak self] in
            guard let self else { return }
            if let initialPollDelay {
                try? await Task.sleep(for: initialPollDelay)
            }
            while !Task.isCancelled && !self.isStopping {
                let reachable = await self.pollHealthOnce()
                let inExternalRestartGrace = ProcessInfo.processInfo.systemUptime < self.externalRestartGraceUntilUptime
                let allowLocalLaunch = autoLaunchIfOffline && self.shouldManageLocalBackend && !inExternalRestartGrace
                if !reachable && allowLocalLaunch && !self.hasAttemptedAutoStart && self.managedProcess == nil && !self.isLaunchingProcess {
                    self.hasAttemptedAutoStart = true
                    await self.launchBackendProcessIfOffline()
                }
                let interval: Duration = self.store.backendPhase.isReady ? .seconds(4) : .seconds(1)
                try? await Task.sleep(for: interval)
            }
        }
    }

    public func stopMonitoring() {
        monitorTask?.cancel()
        monitorTask = nil
    }

    /// Extends the external-restart grace window so background `/health` polling keeps `.starting`
    /// and never spawns a duplicate local `afterslowly start` process while an externally running
    /// CLI daemon performs an in-place `os.execv` self-restart.
    public func beginExternalRestartGrace(durationSeconds: Double = 30.0) {
        let targetUptime = ProcessInfo.processInfo.systemUptime + max(1.0, durationSeconds)
        externalRestartGraceUntilUptime = max(externalRestartGraceUntilUptime, targetUptime)
        sawExternalRestartTransition = false
        if managedProcess == nil && shouldManageLocalBackend {
            if case .error = store.backendPhase {
                return
            }
            store.backendPhase = .starting
        }
    }

    public func restartManagedBackend() {
        guard shouldManageLocalBackend else {
            // Thin-client mode: never launch a local backend; simply clear error and refresh health polling.
            store.clearLastError()
            store.backendPhase = .disconnected
            store.models = [:]
            store.modelStatus = [:]
            store.modelErrors = [:]
            store.loadingStage = nil
            startMonitoring(autoLaunchIfOffline: false)
            return
        }
        guard !isRestartingBackend else { return }
        isRestartingBackend = true
        Task { [weak self] in
            guard let self else { return }
            defer { self.isRestartingBackend = false }
            let hadManagedProcess = (self.managedProcess != nil)
            self.stopMonitoring()
            self.store.clearLastError()

            if hadManagedProcess {
                await self.shutdownIfManagedAsync()
                self.isStopping = false
                self.store.backendPhase = .starting
                self.hasAttemptedAutoStart = true
                try? await Task.sleep(for: .milliseconds(250))
                await self.launchBackendProcessIfOffline(isRestart: true)
            } else {
                // External CLI daemon or offline: always check /health before spawning to prevent duplicate daemons.
                self.isStopping = false
                self.store.backendPhase = .starting
                let alreadyReachable = await self.pollHealthOnce()
                if alreadyReachable {
                    let resolvedEnv = self.environment ?? ProcessInfo.processInfo.environment
                    if let instanceDir = Self.resolveInstanceDirectory(
                        projectRoot: Self.resolveProjectRoot(),
                        defaults: self.defaults,
                        environment: resolvedEnv
                    ) {
                        do {
                            try Self.writeRestartRequest(in: instanceDir)
                            self.beginExternalRestartGrace(durationSeconds: 30.0)
                            self.store.backendPhase = .starting
                            self.store.showEphemeralNotice(
                                "正在重启语音服务…",
                                symbolName: "arrow.triangle.2.circlepath",
                                durationSeconds: 4.0
                            )
                            self.startMonitoring(
                                autoLaunchIfOffline: self.autoLaunchIfOffline,
                                initialPollDelay: .milliseconds(600)
                            )
                            return
                        } catch {
                            let message = "请求重启服务失败：\(error.localizedDescription)"
                            self.store.recordBackendError(message)
                            self.store.showEphemeralNotice(
                                message,
                                symbolName: "exclamationmark.triangle",
                                durationSeconds: 3.5
                            )
                        }
                    } else {
                        let message = "未找到语音服务实例目录，无法发送重启请求"
                        self.store.recordBackendError(message)
                        self.store.showEphemeralNotice(
                            message,
                            symbolName: "exclamationmark.triangle",
                            durationSeconds: 3.5
                        )
                    }
                } else {
                    self.hasAttemptedAutoStart = true
                    self.launchBackendProcess()
                }
            }
            self.startMonitoring(autoLaunchIfOffline: self.autoLaunchIfOffline)
        }
    }

    /// Terminates any app-managed backend process without blocking `@MainActor`.
    public func shutdownIfManaged() {
        isStopping = true
        externalRestartGraceUntilUptime = 0
        sawExternalRestartTransition = false
        stopMonitoring()

        guard let proc = managedProcess else { return }
        managedProcess = nil
        store.backendManagedByApp = false
        try? logFileHandle?.close()
        logFileHandle = nil

        if proc.isRunning {
            let pid = proc.processIdentifier
            proc.terminate()
            DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 1.5) {
                if proc.isRunning {
                    kill(pid, SIGKILL)
                }
            }
        }
    }

    /// Gracefully terminates any app-managed backend process using non-blocking `Task.sleep`.
    public func shutdownIfManagedAsync() async {
        isStopping = true
        externalRestartGraceUntilUptime = 0
        sawExternalRestartTransition = false
        stopMonitoring()

        guard let proc = managedProcess else { return }
        managedProcess = nil
        store.backendManagedByApp = false
        try? logFileHandle?.close()
        logFileHandle = nil

        if proc.isRunning {
            let pid = proc.processIdentifier
            proc.terminate()
            let deadline = Date().addingTimeInterval(1.5)
            while proc.isRunning && Date() < deadline {
                try? await Task.sleep(for: .milliseconds(50))
            }
            if proc.isRunning {
                kill(pid, SIGKILL)
            }
        }
    }

    /// Returns the best available local runtime log file URL, falling back to `<active-instance>/logs/runtime.log`
    /// when the daemon was started externally by the CLI.
    public func resolvedLogFileURL() -> URL? {
        Self.resolveRuntimeLogURL(
            appManagedLogPath: store.backendLogPath,
            backendManagedByApp: store.backendManagedByApp,
            projectRoot: Self.resolveProjectRoot(),
            defaults: defaults
        )
    }

    // MARK: - Polling & Process Launch

    @discardableResult
    public func pollHealthOnce() async -> Bool {
        do {
            let (data, response) = try await session.data(from: endpoint.healthURL)
            guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
                markOfflineIfNotStarting()
                return false
            }

            let decoded = try JSONDecoder().decode(BackendHealthResponse.self, from: data)
            if ProcessInfo.processInfo.systemUptime < externalRestartGraceUntilUptime {
                if !decoded.ready || decoded.phase == .loading {
                    sawExternalRestartTransition = true
                } else if sawExternalRestartTransition {
                    externalRestartGraceUntilUptime = 0
                    sawExternalRestartTransition = false
                }
            }
            store.applyHealthResponse(decoded)
            return true
        } catch {
            markOfflineIfNotStarting()
            return false
        }
    }

    internal func markOfflineIfNotStarting() {
        // Never swallow an explicit `.error(...)` state back to `.disconnected` or `.starting`.
        // Clear `.error` only when `/health` succeeds or the user explicitly retries/restarts.
        if case .error = store.backendPhase {
            return
        }
        let inExternalRestartGrace = ProcessInfo.processInfo.systemUptime < externalRestartGraceUntilUptime
        if inExternalRestartGrace {
            sawExternalRestartTransition = true
        }
        if (managedProcess?.isRunning == true) || inExternalRestartGrace {
            store.backendPhase = .starting
        } else {
            store.backendPhase = .disconnected
            store.models = [:]
            store.modelStatus = [:]
            store.modelErrors = [:]
            store.loadingStage = nil
        }
    }

    private func launchBackendProcessIfOffline(isRestart: Bool = false) async {
        guard shouldManageLocalBackend, managedProcess == nil, !isLaunchingProcess else {
            return
        }
        isLaunchingProcess = true
        defer { isLaunchingProcess = false }

        // Re-verify /health right before spawning so an externally started CLI daemon is never duplicated.
        let reachable = await pollHealthOnce()
        guard !reachable, !isStopping, managedProcess == nil else {
            return
        }
        launchBackendProcess(isRestart: isRestart)
    }

    private func launchBackendProcess(isRestart: Bool = false) {
        guard shouldManageLocalBackend, managedProcess == nil else {
            return
        }

        let projectRoot = Self.resolveProjectRoot()
        guard let command = Self.resolveLaunchCommand(
            endpoint: endpoint,
            projectRoot: projectRoot,
            defaults: defaults
        ) else {
            let message = "未找到 afterslowly CLI"
            store.backendPhase = .error(message)
            store.recordBackendError(message)
            return
        }

        let logURL = Self.prepareLogFileURL()
        store.backendLogPath = logURL

        let proc = Process()
        proc.executableURL = command.executableURL
        proc.arguments = command.arguments
        if let workingDir = command.workingDirectory {
            proc.currentDirectoryURL = workingDir
        }

        var env = ProcessInfo.processInfo.environment
        env["DUPLEX_HOST"] = endpoint.host
        env["DUPLEX_PORT"] = String(endpoint.port)
        env["AFTERSLOWLY_HOST"] = endpoint.host
        env["AFTERSLOWLY_PORT"] = String(endpoint.port)
        if isRestart {
            env["AFTERSLOWLY_POST_RESTART"] = "1"
            env["AFTERSLOWLY_POST_RESTART_AT"] = String(format: "%.6f", Date().timeIntervalSince1970)
        } else {
            env.removeValue(forKey: "AFTERSLOWLY_POST_RESTART")
            env.removeValue(forKey: "AFTERSLOWLY_POST_RESTART_AT")
            env.removeValue(forKey: "AFTERSLOWLY_POST_RESTART_ANNOUNCE")
        }
        let extraPath = "\(NSHomeDirectory())/.local/bin:/opt/homebrew/bin:/usr/local/bin"
        env["PATH"] = extraPath + ":" + (env["PATH"] ?? "/usr/bin:/bin")
        proc.environment = env

        if let logURL, let handle = Self.openAppendLogHandle(at: logURL) {
            logFileHandle = handle
            proc.standardOutput = handle
            proc.standardError = handle
        }

        proc.terminationHandler = Self.makeTerminationHandler(manager: self)

        do {
            store.backendPhase = .starting
            try proc.run()
            managedProcess = proc
            store.backendManagedByApp = true
        } catch {
            let message = "启动失败：\(error.localizedDescription)"
            store.backendPhase = .error(message)
            store.recordBackendError(message)
        }
    }

    /// Atomically writes `<instanceDir>/logs/.restart-request.json` so a running CLI daemon
    /// performs a graceful in-place `os.execv` self-restart without spawning a duplicate process.
    @discardableResult
    public nonisolated static func writeRestartRequest(
        in instanceDir: URL,
        reason: String = "desktop_restart",
        source: String = "macos_app",
        requestedAt: Double = Date().timeIntervalSince1970,
        announce: String? = nil
    ) throws -> URL {
        let fm = FileManager.default
        let logsDir = instanceDir.appendingPathComponent("logs", isDirectory: true)
        try fm.createDirectory(at: logsDir, withIntermediateDirectories: true)

        let targetURL = logsDir.appendingPathComponent(".restart-request.json", isDirectory: false)
        let payload = RestartRequestPayload(
            version: 1,
            requestedAt: requestedAt,
            reason: reason,
            source: source,
            announce: announce
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(payload)
        try data.write(to: targetURL, options: .atomic)
        return targetURL
    }

    /// Location of the single-line active instance pointer written by `afterslowly init`:
    /// `$XDG_CONFIG_HOME/afterslowly/active-instance` or `~/.config/afterslowly/active-instance`.
    public nonisolated static func activeInstancePointerURL(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser
    ) -> URL {
        if let xdg = environment["XDG_CONFIG_HOME"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !xdg.isEmpty
        {
            let base = expandTildePath(xdg, homeDirectory: homeDirectory)
            return URL(fileURLWithPath: base, isDirectory: true)
                .appendingPathComponent("afterslowly", isDirectory: true)
                .appendingPathComponent("active-instance", isDirectory: false)
        }
        return homeDirectory
            .appendingPathComponent(".config", isDirectory: true)
            .appendingPathComponent("afterslowly", isDirectory: true)
            .appendingPathComponent("active-instance", isDirectory: false)
    }

    /// Resolves the active After Slowly user-space instance directory in strict priority order:
    /// 1. `AFTERSLOWLY_INSTANCE_DIR` / `DUPLEX_INSTANCE_DIR`
    /// 2. UserDefaults override (`afterslowly.instance_dir` / `duplex.desktop.instance_dir`)
    /// 3. `~/.config/afterslowly/active-instance` (respecting `XDG_CONFIG_HOME`)
    /// 4. `<repo>/.duplex-voice` (if `config.json` exists)
    /// 5. `<repo>`
    public nonisolated static func resolveInstanceDirectory(
        projectRoot: URL? = resolveProjectRoot(),
        defaults: UserDefaults = .standard,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser
    ) -> URL? {
        let fm = FileManager.default

        func validDirectoryURL(from rawPath: String?) -> URL? {
            guard let raw = rawPath?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
                return nil
            }
            let expanded = expandTildePath(raw, homeDirectory: homeDirectory)
            let url = URL(fileURLWithPath: expanded, isDirectory: true).standardizedFileURL
            var isDir: ObjCBool = false
            if fm.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue {
                return url
            }
            return nil
        }

        // 1. Environment variables: AFTERSLOWLY_INSTANCE_DIR -> DUPLEX_INSTANCE_DIR
        if let dir = validDirectoryURL(from: environment["AFTERSLOWLY_INSTANCE_DIR"]) {
            return dir
        }
        if let dir = validDirectoryURL(from: environment["DUPLEX_INSTANCE_DIR"]) {
            return dir
        }

        // 2. UserDefaults override
        if let dir = validDirectoryURL(from: defaults.string(forKey: instanceDirDefaultsKey)) {
            return dir
        }
        if let dir = validDirectoryURL(from: defaults.string(forKey: legacyInstanceDirDefaultsKey)) {
            return dir
        }

        // 3. Active instance pointer file (`~/.config/afterslowly/active-instance`)
        let pointerURL = activeInstancePointerURL(environment: environment, homeDirectory: homeDirectory)
        if let content = try? String(contentsOf: pointerURL, encoding: .utf8) {
            let firstLine = content
                .split(whereSeparator: \.isNewline)
                .map { String($0).trimmingCharacters(in: .whitespacesAndNewlines) }
                .first(where: { !$0.isEmpty })
            if let dir = validDirectoryURL(from: firstLine) {
                return dir
            }
        }

        // 4 & 5. Repository `.duplex-voice` instance -> repository root
        if let root = projectRoot {
            let instanceDir = root.appendingPathComponent(".duplex-voice", isDirectory: true)
            if fm.fileExists(atPath: instanceDir.appendingPathComponent("config.json").path) {
                return instanceDir
            }
            return root
        }

        return nil
    }

    /// Resolves the best log file URL for "查看后端日志", supporting both app-managed logs
    /// and `<active-instance>/logs/runtime.log` when the daemon was started by CLI.
    public nonisolated static func resolveRuntimeLogURL(
        appManagedLogPath: URL?,
        backendManagedByApp: Bool,
        projectRoot: URL? = resolveProjectRoot(),
        defaults: UserDefaults = .standard,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser
    ) -> URL? {
        let fm = FileManager.default
        let instanceLogURL: URL? = resolveInstanceDirectory(
            projectRoot: projectRoot,
            defaults: defaults,
            environment: environment,
            homeDirectory: homeDirectory
        ).map { $0.appendingPathComponent("logs/runtime.log", isDirectory: false) }

        if backendManagedByApp {
            if let appManagedLogPath, fm.fileExists(atPath: appManagedLogPath.path) {
                return appManagedLogPath
            }
            if let instanceLogURL, fm.fileExists(atPath: instanceLogURL.path) {
                return instanceLogURL
            }
            return appManagedLogPath
        } else {
            if let instanceLogURL, fm.fileExists(atPath: instanceLogURL.path) {
                return instanceLogURL
            }
            if let appManagedLogPath, fm.fileExists(atPath: appManagedLogPath.path) {
                return appManagedLogPath
            }
            return nil
        }
    }

    /// Resolves the `afterslowly start` command used when auto-launching a local fallback server.
    public nonisolated static func resolveLaunchCommand(
        endpoint: AppEndpointConfig,
        projectRoot: URL? = resolveProjectRoot(),
        defaults: UserDefaults = .standard,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser
    ) -> LaunchCommand? {
        let fm = FileManager.default
        let startArgs = ["start", "--host", endpoint.host, "--port", String(endpoint.port)]

        let workingDir = resolveInstanceDirectory(
            projectRoot: projectRoot,
            defaults: defaults,
            environment: environment,
            homeDirectory: homeDirectory
        )

        // 0. Explicit `AFTERSLOWLY_BIN` override
        if let explicit = environment["AFTERSLOWLY_BIN"]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !explicit.isEmpty
        {
            let expanded = expandTildePath(explicit, homeDirectory: homeDirectory)
            if fm.isExecutableFile(atPath: expanded) {
                return LaunchCommand(
                    executableURL: URL(fileURLWithPath: expanded),
                    arguments: startArgs,
                    workingDirectory: workingDir
                )
            }
        }

        // 1. Virtual environment `.venv/bin/afterslowly` (active instance or project root)
        for base in [workingDir, projectRoot].compactMap({ $0 }) {
            let venvCLI = base.appendingPathComponent(".venv/bin/afterslowly")
            if fm.isExecutableFile(atPath: venvCLI.path) {
                return LaunchCommand(
                    executableURL: venvCLI,
                    arguments: startArgs,
                    workingDirectory: workingDir
                )
            }
        }

        // 2. `~/.local/bin/afterslowly` -> `/opt/homebrew/bin/afterslowly` -> `/usr/local/bin/afterslowly` -> `$PATH`
        if let afterslowlyBin = findExecutable(
            named: "afterslowly",
            overrideEnvKey: "AFTERSLOWLY_BIN",
            environment: environment,
            homeDirectory: homeDirectory
        ) {
            return LaunchCommand(
                executableURL: afterslowlyBin,
                arguments: startArgs,
                workingDirectory: workingDir
            )
        }

        // 3. `uv run --project <root> --no-sync afterslowly start` fallback
        if let root = projectRoot,
           fm.fileExists(atPath: root.appendingPathComponent("pyproject.toml").path),
           let uvBin = findExecutable(
               named: "uv",
               overrideEnvKey: "UV_BIN",
               environment: environment,
               homeDirectory: homeDirectory
           )
        {
            return LaunchCommand(
                executableURL: uvBin,
                arguments: ["run", "--project", root.path, "--no-sync", "afterslowly"] + startArgs,
                workingDirectory: workingDir
            )
        }

        return nil
    }

    private nonisolated static func expandTildePath(_ path: String, homeDirectory: URL) -> String {
        if path == "~" {
            return homeDirectory.path
        }
        if path.hasPrefix("~/") {
            return homeDirectory.appendingPathComponent(String(path.dropFirst(2))).path
        }
        return path
    }

    private nonisolated static func findExecutable(
        named name: String,
        overrideEnvKey: String,
        environment: [String: String],
        homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser
    ) -> URL? {
        let fm = FileManager.default
        if let explicit = environment[overrideEnvKey]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !explicit.isEmpty
        {
            let expanded = expandTildePath(explicit, homeDirectory: homeDirectory)
            if fm.isExecutableFile(atPath: expanded) {
                return URL(fileURLWithPath: expanded)
            }
        }

        let preferredDirs = [
            homeDirectory.appendingPathComponent(".local/bin", isDirectory: true).path,
            "/opt/homebrew/bin",
            "/usr/local/bin",
        ]
        let pathEntries = (environment["PATH"] ?? "")
            .split(separator: ":")
            .map { expandTildePath(String($0), homeDirectory: homeDirectory) }

        var seen: Set<String> = []
        let searchDirs = (preferredDirs + pathEntries).filter { dir in
            !dir.isEmpty && seen.insert(dir).inserted
        }
        for dir in searchDirs {
            let candidate = URL(fileURLWithPath: dir, isDirectory: true).appendingPathComponent(name)
            if fm.isExecutableFile(atPath: candidate.path) {
                return candidate
            }
        }
        return nil
    }

    /// Constructs `Process.terminationHandler` outside `@MainActor` isolation so Foundation's
    /// background termination queue never triggers a Swift 6 MainActor assertion.
    nonisolated internal static func makeTerminationHandler(
        manager: BackendProcessManager
    ) -> @Sendable (Process) -> Void {
        return { [weak manager] terminated in
            let status = terminated.terminationStatus
            let pid = terminated.processIdentifier
            Task { @MainActor [weak manager] in
                manager?.handleProcessTerminated(pid: pid, status: status)
            }
        }
    }

    private func handleProcessTerminated(pid: Int32, status: Int32) {
        if let proc = managedProcess, proc.processIdentifier == pid {
            managedProcess = nil
            store.backendManagedByApp = false
            if !isStopping && status != 0 {
                let message = "服务异常退出 (code \(status))，请查看后端日志"
                store.backendPhase = .error(message)
                store.recordBackendError(message)
            }
        }
    }

    public nonisolated static func resolveProjectRoot() -> URL? {
        let fm = FileManager.default

        func hasRuntimeMarkers(at dir: URL) -> Bool {
            fm.fileExists(atPath: dir.appendingPathComponent(".venv/bin/afterslowly").path)
                || fm.fileExists(atPath: dir.appendingPathComponent(".duplex-voice/config.json").path)
                || fm.fileExists(atPath: dir.appendingPathComponent("afterslowly/runtime/cli.py").path)
        }

        if let envRoot = ProcessInfo.processInfo.environment["DUPLEX_PROJECT_ROOT"], !envRoot.isEmpty {
            let url = URL(fileURLWithPath: envRoot, isDirectory: true)
            if hasRuntimeMarkers(at: url) {
                return url
            }
        }

        if let plistRoot = Bundle.main.object(forInfoDictionaryKey: "DuplexProjectRoot") as? String, !plistRoot.isEmpty {
            let url = URL(fileURLWithPath: plistRoot, isDirectory: true)
            if hasRuntimeMarkers(at: url) {
                return url
            }
        }

        let candidates: [URL] = [
            Bundle.main.bundleURL,
            URL(fileURLWithPath: CommandLine.arguments.first ?? "", isDirectory: false).deletingLastPathComponent(),
            URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true),
        ]

        for start in candidates {
            var current = start.standardizedFileURL
            for _ in 0..<8 {
                if hasRuntimeMarkers(at: current) {
                    return current
                }
                let parent = current.deletingLastPathComponent()
                if parent.path == current.path { break }
                current = parent
            }
        }

        return nil
    }

    private static func prepareLogFileURL() -> URL? {
        let fm = FileManager.default
        let logsDir = URL(fileURLWithPath: NSHomeDirectory(), isDirectory: true)
            .appendingPathComponent("Library/Logs/AfterSlowly", isDirectory: true)
        do {
            try fm.createDirectory(at: logsDir, withIntermediateDirectories: true)
            let logFile = logsDir.appendingPathComponent("backend.log")
            if !fm.fileExists(atPath: logFile.path) {
                fm.createFile(atPath: logFile.path, contents: nil)
            }
            return logFile
        } catch {
            return nil
        }
    }

    private static func openAppendLogHandle(at url: URL) -> FileHandle? {
        guard let handle = try? FileHandle(forWritingTo: url) else { return nil }
        _ = try? handle.seekToEnd()
        let banner = "\n--- After Slowly Backend Launch \(ISO8601DateFormatter().string(from: Date())) ---\n"
        if let data = banner.data(using: .utf8) {
            try? handle.write(contentsOf: data)
        }
        return handle
    }
}
