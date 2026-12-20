import Carbon.HIToolbox
import Foundation

/// Global hotkey actions available from any Space or full-screen app without requiring
/// macOS Accessibility permissions (backed by Carbon `RegisterEventHotKey`).
public enum GlobalHotkeyAction: UInt32, CaseIterable, Sendable {
    /// Configurable preset (default `⌥Space`) — toggle listening / mute.
    case toggleListening = 1
    /// `⌥⇧Space` — switch between startup muted and always-on listening modes.
    case toggleStandbyMode = 2
    /// `⌥⇧R` — reset active conversation history.
    case resetConversation = 3
}

public extension ToggleListeningHotkeyPreset {
    var carbonKeyCode: UInt32 {
        switch self {
        case .optionSpace, .controlOptionSpace:
            return UInt32(kVK_Space)
        case .optionA:
            return UInt32(kVK_ANSI_A)
        }
    }

    var carbonModifiers: UInt32 {
        switch self {
        case .optionSpace:
            return UInt32(optionKey)
        case .controlOptionSpace:
            return UInt32(controlKey | optionKey)
        case .optionA:
            return UInt32(optionKey)
        }
    }
}

/// Outcome of registering global hotkeys so conflicts can be surfaced honestly in the menu bar.
public struct HotkeyRegistrationResult: Equatable, Sendable {
    public let toggleListeningRegistered: Bool
    public let toggleStandbyModeRegistered: Bool
    public let resetConversationRegistered: Bool

    public static let none = HotkeyRegistrationResult(
        toggleListeningRegistered: false,
        toggleStandbyModeRegistered: false,
        resetConversationRegistered: false
    )

    public init(
        toggleListeningRegistered: Bool,
        toggleStandbyModeRegistered: Bool,
        resetConversationRegistered: Bool
    ) {
        self.toggleListeningRegistered = toggleListeningRegistered
        self.toggleStandbyModeRegistered = toggleStandbyModeRegistered
        self.resetConversationRegistered = resetConversationRegistered
    }
}

/// Registers system-wide macOS hotkeys using Carbon HIToolbox so the ambient companion
/// stays controllable even while hidden or overlaid on full-screen apps.
@MainActor
public final class GlobalHotkeyManager {
    public typealias RegistrationBackend = (
        _ action: GlobalHotkeyAction,
        _ keyCode: UInt32,
        _ modifiers: UInt32,
        _ hotKeyID: EventHotKeyID
    ) -> (status: OSStatus, ref: EventHotKeyRef?)

    nonisolated private static let signature: OSType = 0x44504C58 // 'DPLX'

    public private(set) var activeTogglePreset: ToggleListeningHotkeyPreset = .optionSpace
    public private(set) var lastRegistrationResult: HotkeyRegistrationResult = .none

    private let registrationBackend: RegistrationBackend?
    private var eventHandlerRef: EventHandlerRef?
    private var hotKeyRefs: [EventHotKeyRef] = []
    private var onAction: ((GlobalHotkeyAction) -> Void)?

    public init(registrationBackend: RegistrationBackend? = nil) {
        self.registrationBackend = registrationBackend
    }

    @discardableResult
    public func registerDefaults(onAction: @escaping (GlobalHotkeyAction) -> Void) -> HotkeyRegistrationResult {
        register(togglePreset: .optionSpace, onAction: onAction)
    }

    @discardableResult
    public func register(
        togglePreset: ToggleListeningHotkeyPreset,
        onAction: @escaping (GlobalHotkeyAction) -> Void
    ) -> HotkeyRegistrationResult {
        unregisterAll()
        self.activeTogglePreset = togglePreset
        self.onAction = onAction

        if registrationBackend == nil {
            var eventType = EventTypeSpec(
                eventClass: OSType(kEventClassKeyboard),
                eventKind: UInt32(kEventHotKeyPressed)
            )

            let userData = Unmanaged.passUnretained(self).toOpaque()
            let installStatus = InstallEventHandler(
                GetApplicationEventTarget(),
                Self.carbonCallback,
                1,
                &eventType,
                userData,
                &eventHandlerRef
            )
            guard installStatus == noErr else {
                lastRegistrationResult = .none
                return lastRegistrationResult
            }
        }

        let toggleOK = register(
            action: .toggleListening,
            keyCode: togglePreset.carbonKeyCode,
            modifiers: togglePreset.carbonModifiers
        )
        let standbyOK = register(
            action: .toggleStandbyMode,
            keyCode: UInt32(kVK_Space),
            modifiers: UInt32(optionKey | shiftKey)
        )
        let resetOK = register(
            action: .resetConversation,
            keyCode: UInt32(kVK_ANSI_R),
            modifiers: UInt32(optionKey | shiftKey)
        )

        let result = HotkeyRegistrationResult(
            toggleListeningRegistered: toggleOK,
            toggleStandbyModeRegistered: standbyOK,
            resetConversationRegistered: resetOK
        )
        lastRegistrationResult = result
        return result
    }

    public func unregisterAll() {
        for ref in hotKeyRefs {
            UnregisterEventHotKey(ref)
        }
        hotKeyRefs.removeAll()

        if let handler = eventHandlerRef {
            RemoveEventHandler(handler)
            eventHandlerRef = nil
        }
        onAction = nil
    }

    private func register(action: GlobalHotkeyAction, keyCode: UInt32, modifiers: UInt32) -> Bool {
        let hotKeyID = EventHotKeyID(signature: Self.signature, id: action.rawValue)
        if let registrationBackend {
            let outcome = registrationBackend(action, keyCode, modifiers, hotKeyID)
            if outcome.status == noErr {
                if let ref = outcome.ref {
                    hotKeyRefs.append(ref)
                }
                return true
            }
            return false
        }

        var hotKeyRef: EventHotKeyRef?
        let status = RegisterEventHotKey(
            keyCode,
            modifiers,
            hotKeyID,
            GetApplicationEventTarget(),
            0,
            &hotKeyRef
        )
        if status == noErr, let ref = hotKeyRef {
            hotKeyRefs.append(ref)
            return true
        }
        return false
    }

    private func dispatchHotKey(id: UInt32) {
        guard let action = GlobalHotkeyAction(rawValue: id) else { return }
        onAction?(action)
    }

    nonisolated private static let carbonCallback: EventHandlerUPP = { _, event, userData in
        guard let event, let userData else { return OSStatus(eventNotHandledErr) }
        var hotKeyID = EventHotKeyID()
        let status = GetEventParameter(
            event,
            EventParamName(kEventParamDirectObject),
            EventParamType(typeEventHotKeyID),
            nil,
            MemoryLayout<EventHotKeyID>.size,
            nil,
            &hotKeyID
        )
        guard status == noErr, hotKeyID.signature == GlobalHotkeyManager.signature else {
            return OSStatus(eventNotHandledErr)
        }

        let manager = Unmanaged<GlobalHotkeyManager>.fromOpaque(userData).takeUnretainedValue()
        let actionId = hotKeyID.id
        Task { @MainActor in
            manager.dispatchHotKey(id: actionId)
        }
        return noErr
    }
}
