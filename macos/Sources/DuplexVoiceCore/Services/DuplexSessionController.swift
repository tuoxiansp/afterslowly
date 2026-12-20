import Foundation

/// Clean session contract for Phase 2 (`AVAudioEngine` + `URLSessionWebSocketTask`).
/// Phase 1 binds a lightweight placeholder so the overlay, menu bar, hotkeys, and
/// backend lifecycle manager are immediately runnable and decoupled from audio I/O.
@MainActor
public protocol DuplexSessionControlling: AnyObject {
    var isConnected: Bool { get }
    var isCapturingAudio: Bool { get }
    var hasActivePlayback: Bool { get }
    var microphoneAuthorizationStatus: MicrophoneAuthorizationStatus { get }

    func connect(to endpoint: AppEndpointConfig)
    func disconnect()
    func setMicrophoneActive(_ active: Bool)
    func reconcileMicrophoneState(allowPermissionPrompt: Bool)
    func updateTTSSpeed(_ speed: Double)
    func resetConversation()
    func cancelCurrentTurn()
    func setHeadphoneMode(_ enabled: Bool)
    func sendText(_ text: String)
}

public extension DuplexSessionControlling {
    var hasActivePlayback: Bool { false }
    var microphoneAuthorizationStatus: MicrophoneAuthorizationStatus { .authorized }

    func reconcileMicrophoneState() {
        reconcileMicrophoneState(allowPermissionPrompt: false)
    }

    func cancelCurrentTurn() {}
    func setHeadphoneMode(_ enabled: Bool) {}
    func sendText(_ text: String) {}
}

/// Phase 1 placeholder session controller until Phase 2 wires `AVAudioEngine` + WS binary streaming.
@MainActor
public final class StubSessionController: DuplexSessionControlling {
    public private(set) var isConnected: Bool = false
    public private(set) var isCapturingAudio: Bool = false

    public init() {}

    public func connect(to endpoint: AppEndpointConfig) {
        isConnected = true
    }

    public func disconnect() {
        isConnected = false
        isCapturingAudio = false
    }

    public func setMicrophoneActive(_ active: Bool) {
        isCapturingAudio = active
    }

    public func reconcileMicrophoneState(allowPermissionPrompt: Bool) {}

    public func updateTTSSpeed(_ speed: Double) {}

    public func resetConversation() {}
}
