import AppKit
import SwiftUI

/// Borderless, transparent, non-activating panel that never steals keyboard focus
/// and allows all mouse clicks to pass straight through to underlying desktop apps.
public final class NonActivatingOverlayPanel: NSPanel {
    public override var canBecomeKey: Bool { false }
    public override var canBecomeMain: Bool { false }
}

/// Manages the persistent right-edge transparent ambient overlay panel across macOS Spaces,
/// full-screen apps, and display configuration changes.
@MainActor
public final class RightEdgeOverlayController {
    public static let overlayWidth: CGFloat = 440

    private let store: CompanionStore
    private let panel: NonActivatingOverlayPanel
    private var observers: [NSObjectProtocol] = []

    public init(store: CompanionStore) {
        self.store = store

        let initialRect = Self.computeRightEdgeFrame(for: Self.preferredScreen())
        let panel = NonActivatingOverlayPanel(
            contentRect: initialRect,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.isFloatingPanel = true
        panel.hidesOnDeactivate = false
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.ignoresMouseEvents = true
        // Sit just above the macOS Dock so the translucent right-edge glow stays visibly flush
        // against the physical display edge even when the Dock is positioned on the right side,
        // while ignoresMouseEvents keeps all clicks passing cleanly through to the Dock and apps.
        panel.level = NSWindow.Level(rawValue: Int(CGWindowLevelForKey(.dockWindow)) + 1)
        panel.collectionBehavior = [
            .canJoinAllSpaces,
            .fullScreenAuxiliary,
            .stationary,
            .ignoresCycle,
        ]
        panel.isExcludedFromWindowsMenu = true
        panel.animationBehavior = .none

        let hostingView = NSHostingView(rootView: RightEdgeOverlayView(store: store))
        hostingView.sizingOptions = []
        hostingView.wantsLayer = true
        hostingView.layer?.backgroundColor = NSColor.clear.cgColor
        hostingView.frame = NSRect(origin: .zero, size: initialRect.size)
        hostingView.autoresizingMask = [.width, .height]

        panel.contentView = hostingView
        self.panel = panel

        installScreenObservers()
    }

    public func show() {
        repositionToRightEdge()
        panel.orderFrontRegardless()
    }

    public func hide() {
        panel.orderOut(nil)
    }

    public func repositionToRightEdge() {
        let targetFrame = Self.computeRightEdgeFrame(for: Self.preferredScreen())
        if panel.frame != targetFrame {
            panel.setFrame(targetFrame, display: true)
        }
    }

    private func installScreenObservers() {
        let nc = NotificationCenter.default
        let screenObs = nc.addObserver(
            forName: NSApplication.didChangeScreenParametersNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.repositionToRightEdge()
            }
        }
        observers.append(screenObs)

        let wsNC = NSWorkspace.shared.notificationCenter
        let spaceObs = wsNC.addObserver(
            forName: NSWorkspace.activeSpaceDidChangeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.repositionToRightEdge()
                self?.panel.orderFrontRegardless()
            }
        }
        observers.append(spaceObs)
    }

    private static func preferredScreen() -> NSScreen? {
        // Prefer the screen containing the mouse cursor or active main window, falling back to primary.
        let mouseLoc = NSEvent.mouseLocation
        if let screenAtCursor = NSScreen.screens.first(where: { NSMouseInRect(mouseLoc, $0.frame, false) }) {
            return screenAtCursor
        }
        return NSScreen.main ?? NSScreen.screens.first
    }

    private static func computeRightEdgeFrame(for screen: NSScreen?) -> NSRect {
        guard let screen else {
            return NSRect(x: 0, y: 0, width: overlayWidth, height: 900)
        }
        let full = screen.frame
        let width = min(overlayWidth, full.width)
        return NSRect(
            x: full.maxX - width,
            y: full.minY,
            width: width,
            height: full.height
        )
    }
}
