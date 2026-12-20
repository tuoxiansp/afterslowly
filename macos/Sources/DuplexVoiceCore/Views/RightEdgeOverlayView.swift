import SwiftUI

/// Ultra-minimal, click-through right-edge desktop companion layer.
///
/// Design principles:
/// - Zero web/window chrome: no cards, borders, or solid popups.
/// - Zero distraction when idle/muted (pauses animation timeline for ~0% CPU/GPU).
/// - User speech triggers an organic right-edge ambient luminance glow & vertical wave ribbon.
/// - Assistant speech gently fades audio-synced subtitles along the right edge.
public struct RightEdgeOverlayView: View {
    @Bindable private var store: CompanionStore

    @State private var lastInterruptAt: Date = .distantPast
    @State private var hasActivePulse: Bool = false
    @State private var pulseClearTask: Task<Void, Never>?

    public init(store: CompanionStore) {
        self.store = store
    }

    private var isActiveVisualState: Bool {
        store.duplexState != .idle || store.activePreview != nil || hasActivePulse
    }

    private var shouldShowIdleSliver: Bool {
        store.duplexState == .idle && store.isMicActive && !store.hideIdlePresence
    }

    private var shouldRunTimeline: Bool {
        isActiveVisualState || shouldShowIdleSliver
    }

    private var timelineInterval: TimeInterval {
        // 60 fps for silky active speech/wave/pulse animation;
        // 20 fps for the slow 5.7-second idle breathing pearl filament.
        isActiveVisualState ? (1.0 / 60.0) : (1.0 / 20.0)
    }

    public var body: some View {
        GeometryReader { proxy in
            let anchorY = proxy.size.height * 0.56
            let duplexState = store.duplexState
            let isMicActive = store.isMicActive
            let hideIdlePresence = store.hideIdlePresence
            // Read high-frequency audio telemetry only in states that visually render it,
            // including open-mic idle so local mic RMS drives subtle breathing before server listening.
            let liveMicEnergy = (duplexState == .listening || (duplexState == .idle && isMicActive)) ? store.micEnergy : 0.0
            let liveOutputEnergy = (duplexState == .speaking) ? store.outputEnergy : 0.0
            let loadingWhisper = store.loadingProgressText
            let showFirstReadyPrompt = store.shouldShowFirstLaunchReadyPrompt

            ZStack(alignment: .topTrailing) {
                // 1. Right-edge ambient glow + organic vertical wave ribbon
                // Unmounted completely when muted/hidden for 0% CPU/GPU overhead.
                if shouldRunTimeline {
                    TimelineView(.animation(minimumInterval: timelineInterval, paused: false)) { timeline in
                        let time = timeline.date.timeIntervalSinceReferenceDate
                        let interruptBoost = decayPulse(since: lastInterruptAt, now: timeline.date, duration: 0.36)

                        RightEdgeAmbientCanvas(
                            state: duplexState,
                            isMicActive: isMicActive,
                            hideIdlePresence: hideIdlePresence,
                            micEnergy: liveMicEnergy,
                            outputEnergy: liveOutputEnergy,
                            interruptBoost: interruptBoost,
                            time: time,
                            anchorY: anchorY
                        )
                    }
                    .allowsHitTesting(false)
                }

                // 2. Whisper-minimal upper-right status & background task stack
                // Completely unmounted when idle with no tasks/loading/first-launch prompt (0% GPU overhead).
                if loadingWhisper != nil || showFirstReadyPrompt || !store.activeTasks.isEmpty {
                    VStack(alignment: .trailing, spacing: 10) {
                        if let loadingWhisper {
                            RightEdgeStatusWhisperView(
                                text: loadingWhisper,
                                dotColor: Color(red: 0.99, green: 0.78, blue: 0.44),
                                cycleDuration: 1.7
                            )
                            .transition(.opacity)
                        } else if showFirstReadyPrompt {
                            RightEdgeStatusWhisperView(
                                text: store.firstLaunchReadyPromptText,
                                dotColor: Color(red: 0.34, green: 0.88, blue: 0.78),
                                cycleDuration: 2.4
                            )
                            .transition(.opacity)
                        }

                        if !store.activeTasks.isEmpty {
                            RightEdgeTaskWhisperView(tasks: store.activeTasks)
                                .transition(.opacity)
                        }
                    }
                    .padding(.top, 54)
                    .padding(.trailing, 20)
                    .allowsHitTesting(false)
                }

                // 3. Right-edge floating assistant subtitles (audio-synced, soft feathered scrim)
                RightEdgeSubtitleView(
                    previousLine: store.previousSubtitle,
                    currentLine: store.currentSubtitle,
                    isVisible: store.isSubtitleVisible
                )
                .frame(maxWidth: 340, alignment: .trailing)
                .padding(.trailing, 30)
                .frame(maxWidth: .infinity, alignment: .trailing)
                .position(
                    x: proxy.size.width / 2,
                    y: anchorY
                )
                .allowsHitTesting(false)

                // 4. Whisper-subtle ephemeral hotkey / standby mode confirmation
                if let notice = store.ephemeralNotice {
                    EphemeralNoticeBadge(notice: notice)
                        .padding(.trailing, 20)
                        .frame(maxWidth: .infinity, alignment: .trailing)
                        .position(
                            x: proxy.size.width / 2,
                            y: min(proxy.size.height - 72, anchorY + 118)
                        )
                        .transition(
                            .asymmetric(
                                insertion: .opacity.combined(with: .offset(x: 10)),
                                removal: .opacity.combined(with: .offset(x: 6))
                            )
                        )
                        .allowsHitTesting(false)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color.clear)
            .animation(.easeOut(duration: 0.28), value: store.ephemeralNotice?.id)
            .animation(.easeOut(duration: 0.32), value: store.activeTasks.isEmpty)
            .animation(.easeOut(duration: 0.32), value: loadingWhisper)
            .animation(.easeOut(duration: 0.36), value: showFirstReadyPrompt)
            .onChange(of: store.interruptPulseCount) { _, _ in
                lastInterruptAt = Date()
                armPulseWindow(duration: 0.45)
            }
            .onDisappear {
                pulseClearTask?.cancel()
                pulseClearTask = nil
            }
        }
        .ignoresSafeArea()
    }

    private func armPulseWindow(duration: Double) {
        hasActivePulse = true
        pulseClearTask?.cancel()
        pulseClearTask = Task { @MainActor in
            try? await Task.sleep(for: .seconds(duration))
            guard !Task.isCancelled else { return }
            hasActivePulse = false
        }
    }

    private func decayPulse(since date: Date, now: Date, duration: Double) -> Double {
        let dt = now.timeIntervalSince(date)
        guard dt >= 0 && dt < duration else { return 0 }
        let normalized = 1.0 - (dt / duration)
        return normalized * normalized
    }
}

// MARK: - Ambient Edge Glow & Organic Breathing Wave Canvas

private struct RightEdgeAmbientCanvas: View {
    let state: DuplexState
    let isMicActive: Bool
    let hideIdlePresence: Bool
    let micEnergy: Double
    let outputEnergy: Double
    let interruptBoost: Double
    let time: TimeInterval
    let anchorY: CGFloat

    var body: some View {
        ZStack {
            // Soft outer bezel luminance bloom
            edgeHaloLayer
                .blur(radius: 26)
                .animation(.easeInOut(duration: 0.45), value: state)

            // Crisp delicate multi-strand organic wave ribbon right along the right edge
            Canvas { context, size in
                drawAmbientRibbon(in: &context, size: size)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    @ViewBuilder
    private var edgeHaloLayer: some View {
        GeometryReader { geo in
            let halo = haloParameters

            if halo.opacity > 0.005 {
                Ellipse()
                    .fill(
                        RadialGradient(
                            colors: [
                                halo.primary.opacity(halo.opacity),
                                halo.secondary.opacity(halo.opacity * 0.52),
                                halo.secondary.opacity(0.0),
                            ],
                            center: .center,
                            startRadius: 2,
                            endRadius: halo.radiusY * 0.55
                        )
                    )
                    .frame(width: halo.radiusX, height: halo.radiusY)
                    .position(x: geo.size.width + halo.radiusX * 0.16, y: anchorY + halo.verticalDrift)
            }
        }
    }

    private var haloParameters: (primary: Color, secondary: Color, opacity: Double, radiusX: CGFloat, radiusY: CGFloat, verticalDrift: CGFloat) {
        let slowBreath = 0.5 + 0.5 * sin(time * 1.4)

        if interruptBoost > 0.05 || state == .interrupted {
            let intensity = max(interruptBoost, state == .interrupted ? 0.72 : 0.0)
            return (
                primary: Color(red: 0.98, green: 0.47, blue: 0.56),
                secondary: Color(red: 0.96, green: 0.68, blue: 0.44),
                opacity: 0.46 * intensity,
                radiusX: 110 + CGFloat(intensity) * 60,
                radiusY: 320 + CGFloat(intensity) * 90,
                verticalDrift: 0
            )
        }

        switch state {
        case .idle:
            if isMicActive && !hideIdlePresence {
                let quietBreath = 0.5 + 0.5 * sin(time * 1.1)
                let energyBoost = min(1.0, max(0.0, micEnergy))
                return (
                    primary: energyBoost > 0.08
                        ? Color(red: 0.36, green: 0.89, blue: 0.82)
                        : Color(red: 0.72, green: 0.88, blue: 0.96),
                    secondary: Color(red: 0.44, green: 0.78, blue: 0.94),
                    opacity: 0.08 + 0.06 * quietBreath + energyBoost * 0.24,
                    radiusX: 36 + CGFloat(energyBoost) * 44,
                    radiusY: 112 + CGFloat(energyBoost) * 96,
                    verticalDrift: 0
                )
            }
            return (.clear, .clear, 0, 0, 0, 0)

        case .listening:
            let energy = min(1.0, max(0.08, micEnergy))
            return (
                primary: Color(red: 0.25, green: 0.90, blue: 0.76),
                secondary: Color(red: 0.30, green: 0.74, blue: 0.98),
                opacity: 0.30 + energy * 0.34,
                radiusX: 76 + CGFloat(energy) * 72,
                radiusY: 260 + CGFloat(energy) * 145,
                verticalDrift: CGFloat(sin(time * 1.9)) * 8
            )

        case .thinking:
            return (
                primary: Color(red: 0.95, green: 0.75, blue: 0.46),
                secondary: Color(red: 0.66, green: 0.56, blue: 0.98),
                opacity: 0.24 + slowBreath * 0.18,
                radiusX: 74 + CGFloat(slowBreath) * 26,
                radiusY: 270 + CGFloat(slowBreath) * 55,
                verticalDrift: CGFloat(sin(time * 1.15)) * 22
            )

        case .speaking:
            let voice = min(1.0, max(0.12, outputEnergy))
            return (
                primary: Color(red: 0.36, green: 0.78, blue: 0.99),
                secondary: Color(red: 0.58, green: 0.64, blue: 0.98),
                opacity: 0.24 + voice * 0.26,
                radiusX: 68 + CGFloat(voice) * 44,
                radiusY: 245 + CGFloat(voice) * 90,
                verticalDrift: CGFloat(sin(time * 1.6)) * 6
            )

        case .interrupted:
            return (
                primary: Color(red: 0.98, green: 0.47, blue: 0.56),
                secondary: Color(red: 0.96, green: 0.68, blue: 0.44),
                opacity: 0.42,
                radiusX: 120,
                radiusY: 340,
                verticalDrift: 0
            )
        }
    }

    private func drawAmbientRibbon(in context: inout GraphicsContext, size: CGSize) {
        let edgeX: CGFloat = size.width

        // Subtle always-on idle pearl filament (0% when muted or hidden)
        // Includes a soft dark backing shadow for visibility on light wallpapers and gentle
        // expansion driven by local mic RMS energy even before the server enters `listening`.
        if state == .idle {
            guard isMicActive && !hideIdlePresence else { return }
            let breath = 0.5 + 0.5 * sin(time * 1.15)
            let energyBoost = min(1.0, max(0.0, micEnergy))
            let sliverHeight: CGFloat = 28 + CGFloat(breath) * 10 + CGFloat(energyBoost) * 46
            let sliverWidth: CGFloat = 2.5 + CGFloat(energyBoost) * 1.5
            let rect = CGRect(
                x: edgeX - sliverWidth,
                y: anchorY - sliverHeight / 2,
                width: sliverWidth,
                height: sliverHeight
            )

            // Soft dark outer shadow under the pearl sliver so light/white wallpapers never wash it out
            let shadowRect = CGRect(
                x: edgeX - sliverWidth - 2.0,
                y: rect.minY - 2.5,
                width: sliverWidth + 2.0,
                height: rect.height + 5.0
            )
            let shadowPath = Path(roundedRect: shadowRect, cornerRadius: 2.5)
            context.fill(
                shadowPath,
                with: .linearGradient(
                    Gradient(colors: [
                        Color.black.opacity(0.0),
                        Color.black.opacity(0.28 + breath * 0.08 + energyBoost * 0.14),
                        Color.black.opacity(0.0),
                    ]),
                    startPoint: CGPoint(x: edgeX, y: shadowRect.minY),
                    endPoint: CGPoint(x: edgeX, y: shadowRect.maxY)
                )
            )

            let coreColor = energyBoost > 0.08
                ? Color(red: 0.62, green: 0.96, blue: 0.90)
                : Color.white
            let path = Path(roundedRect: rect, cornerRadius: 1.5)
            context.fill(
                path,
                with: .linearGradient(
                    Gradient(colors: [
                        coreColor.opacity(0.0),
                        coreColor.opacity(min(0.88, 0.24 + breath * 0.16 + energyBoost * 0.45)),
                        coreColor.opacity(0.0),
                    ]),
                    startPoint: CGPoint(x: edgeX, y: rect.minY),
                    endPoint: CGPoint(x: edgeX, y: rect.maxY)
                )
            )
            return
        }

        let span: CGFloat
        let baseAmplitude: CGFloat
        let speed: Double
        let colors: [Color]

        switch state {
        case .listening:
            let energy = min(1.0, max(0.1, micEnergy))
            span = 260 + CGFloat(energy) * 110
            baseAmplitude = 5.0 + CGFloat(energy) * 22.0
            speed = 4.2
            colors = [
                Color(red: 0.26, green: 0.92, blue: 0.78),
                Color(red: 0.34, green: 0.80, blue: 0.99),
                Color.white,
            ]
        case .thinking:
            span = 230
            baseAmplitude = 6.0 + CGFloat(0.5 + 0.5 * sin(time * 1.6)) * 5.0
            speed = 2.0
            colors = [
                Color(red: 0.96, green: 0.78, blue: 0.48),
                Color(red: 0.70, green: 0.60, blue: 0.99),
                Color.white,
            ]
        case .speaking:
            let voice = min(1.0, max(0.14, outputEnergy))
            span = 220 + CGFloat(voice) * 75
            baseAmplitude = 4.0 + CGFloat(voice) * 13.0
            speed = 3.4
            colors = [
                Color(red: 0.38, green: 0.82, blue: 1.0),
                Color(red: 0.64, green: 0.70, blue: 1.0),
                Color.white,
            ]
        case .interrupted:
            span = 290
            baseAmplitude = 18.0 * CGFloat(max(0.35, interruptBoost))
            speed = 6.0
            colors = [
                Color(red: 0.98, green: 0.48, blue: 0.58),
                Color(red: 0.98, green: 0.74, blue: 0.48),
                Color.white,
            ]
        case .idle:
            return
        }

        let topY = max(24, anchorY - span / 2)
        let bottomY = min(size.height - 24, anchorY + span / 2)
        let actualSpan = max(40, bottomY - topY)
        let steps = 72

        // Render 3 gently layered translucent wave strands along the right edge
        for layerIdx in 0..<3 {
            let phaseShift = Double(layerIdx) * 1.45
            let freqScale = 1.0 + Double(layerIdx) * 0.42
            let layerAmp = baseAmplitude * (1.0 - CGFloat(layerIdx) * 0.24)
            let lineWidth: CGFloat = layerIdx == 2 ? 1.2 : (layerIdx == 1 ? 1.9 : 2.8)
            let layerOpacity: Double = layerIdx == 2 ? 0.72 : (layerIdx == 1 ? 0.46 : 0.28)

            var path = Path()
            for step in 0...steps {
                let u = Double(step) / Double(steps)
                let y = topY + CGFloat(u) * actualSpan
                // Smooth Hann-squared taper to 0 at both top and bottom endpoints
                let s = sin(.pi * u)
                let envelope = s * s

                let wave1 = sin(u * .pi * 3.0 * freqScale - time * speed + phaseShift)
                let wave2 = 0.45 * sin(u * .pi * 5.2 * freqScale + time * (speed * 0.73) - phaseShift)
                let excursion = max(0.0, (wave1 + wave2) * 0.5 + 0.55)

                let x = edgeX - 1.5 - CGFloat(envelope * excursion) * layerAmp
                if step == 0 {
                    path.move(to: CGPoint(x: x, y: y))
                } else {
                    path.addLine(to: CGPoint(x: x, y: y))
                }
            }

            let strandColor = colors[min(layerIdx, colors.count - 1)]
            let gradient = Gradient(colors: [
                strandColor.opacity(0.0),
                strandColor.opacity(layerOpacity),
                colors[min(layerIdx + 1, colors.count - 1)].opacity(layerOpacity * 0.9),
                strandColor.opacity(0.0),
            ])

            context.stroke(
                path,
                with: .linearGradient(
                    gradient,
                    startPoint: CGPoint(x: edgeX, y: topY),
                    endPoint: CGPoint(x: edgeX, y: bottomY)
                ),
                style: StrokeStyle(lineWidth: lineWidth, lineCap: .round, lineJoin: .round)
            )
        }
    }
}

// MARK: - Floating Right-Edge Assistant Subtitles

private struct RightEdgeSubtitleView: View {
    let previousLine: SubtitleLine?
    let currentLine: SubtitleLine?
    let isVisible: Bool

    var body: some View {
        ZStack(alignment: .trailing) {
            if isVisible, currentLine != nil {
                // Wide feathered dark mist behind text for contrast on any wallpaper/app — no hard box!
                Ellipse()
                    .fill(
                        RadialGradient(
                            colors: [
                                Color.black.opacity(0.46),
                                Color.black.opacity(0.22),
                                Color.black.opacity(0.0),
                            ],
                            center: .trailing,
                            startRadius: 10,
                            endRadius: 210
                        )
                    )
                    .frame(width: 390, height: 150)
                    .blur(radius: 18)
                    .offset(x: 24)
                    .transition(.opacity)
            }

            VStack(alignment: .trailing, spacing: 6) {
                if isVisible, let prev = previousLine {
                    Text(prev.text)
                        .id("prev-\(prev.id)")
                        .font(.system(size: 13.5, weight: .regular, design: .rounded))
                        .foregroundStyle(Color.white.opacity(0.48))
                        .multilineTextAlignment(.trailing)
                        .lineLimit(2)
                        .shadow(color: .black.opacity(0.65), radius: 6, x: 0, y: 1)
                        .transition(.opacity.combined(with: .offset(y: -6)))
                }

                if isVisible, let active = currentLine {
                    Text(active.text)
                        .id("curr-\(active.id)")
                        .font(.system(size: 16.5, weight: .medium, design: .rounded))
                        .foregroundStyle(Color.white.opacity(0.96))
                        .multilineTextAlignment(.trailing)
                        .lineSpacing(4)
                        .lineLimit(3)
                        .shadow(color: .black.opacity(0.75), radius: 8, x: 0, y: 2)
                        .shadow(color: .black.opacity(0.45), radius: 2, x: 0, y: 0.5)
                        .transition(
                            .asymmetric(
                                insertion: .opacity.combined(with: .offset(y: 8)),
                                removal: .opacity.combined(with: .offset(y: -8))
                            )
                        )
                }
            }
            .padding(.vertical, 8)
            .padding(.horizontal, 6)
        }
        .animation(.easeInOut(duration: 0.34), value: currentLine?.id)
        .animation(.easeOut(duration: 0.36), value: isVisible)
    }
}

// MARK: - Ephemeral Hotkey / Mode Confirmation

private struct EphemeralNoticeBadge: View {
    let notice: EphemeralNotice

    var body: some View {
        ZStack(alignment: .trailing) {
            // Wide feathered dark mist matching subtitles & status whispers — zero pill/bar/border.
            Ellipse()
                .fill(
                    RadialGradient(
                        colors: [
                            Color.black.opacity(0.30),
                            Color.black.opacity(0.12),
                            Color.black.opacity(0.0),
                        ],
                        center: .trailing,
                        startRadius: 6,
                        endRadius: 170
                    )
                )
                .frame(width: 310, height: 58)
                .blur(radius: 18)
                .offset(x: 26)

            HStack(alignment: .center, spacing: 6) {
                Image(systemName: notice.symbolName)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(Color.white.opacity(0.82))
                    .shadow(color: .black.opacity(0.72), radius: 5, x: 0, y: 1)
                    .shadow(color: .black.opacity(0.38), radius: 1.5, x: 0, y: 0.5)
                Text(notice.text)
                    .font(.system(size: 12.5, weight: .medium, design: .rounded))
                    .foregroundStyle(Color.white.opacity(0.90))
                    .lineLimit(2)
                    .truncationMode(.tail)
                    .multilineTextAlignment(.trailing)
                    .fixedSize(horizontal: false, vertical: true)
                    .shadow(color: .black.opacity(0.72), radius: 6, x: 0, y: 1)
                    .shadow(color: .black.opacity(0.40), radius: 1.5, x: 0, y: 0.5)
            }
            .frame(maxWidth: 320, alignment: .trailing)
            .padding(.vertical, 2)
        }
    }
}

// MARK: - Whisper-Minimal Upper-Right Loading / First-Launch Status Line

private struct RightEdgeStatusWhisperView: View {
    let text: String
    let dotColor: Color
    let cycleDuration: Double

    var body: some View {
        ZStack(alignment: .trailing) {
            // Soft feathered dark mist matching subtitles & task whispers — zero hard card/border.
            Ellipse()
                .fill(
                    RadialGradient(
                        colors: [
                            Color.black.opacity(0.34),
                            Color.black.opacity(0.14),
                            Color.black.opacity(0.0),
                        ],
                        center: .trailing,
                        startRadius: 6,
                        endRadius: 175
                    )
                )
                .frame(width: 320, height: 56)
                .blur(radius: 16)
                .offset(x: 26)

            HStack(spacing: 8) {
                Text(text)
                    .font(.system(size: 12, weight: .medium, design: .rounded))
                    .foregroundStyle(Color.white.opacity(0.86))
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .shadow(color: .black.opacity(0.72), radius: 6, x: 0, y: 1)
                    .shadow(color: .black.opacity(0.38), radius: 1.5, x: 0, y: 0.5)

                ActiveTaskBreathingDot(color: dotColor, cycleDuration: cycleDuration)
                    .frame(width: 11, height: 11)
            }
            .padding(.vertical, 2)
        }
    }
}

// MARK: - Whisper-Minimal Upper-Right Background Task Indicator

private struct RightEdgeTaskWhisperView: View {
    let tasks: [ActiveTaskItem]

    var body: some View {
        ZStack(alignment: .topTrailing) {
            // Soft feathered dark mist matching subtitles — zero opaque card, zero border box.
            Ellipse()
                .fill(
                    RadialGradient(
                        colors: [
                            Color.black.opacity(0.32),
                            Color.black.opacity(0.13),
                            Color.black.opacity(0.0),
                        ],
                        center: .trailing,
                        startRadius: 6,
                        endRadius: 155
                    )
                )
                .frame(width: 280, height: CGFloat(max(54, tasks.count * 26 + 34)))
                .blur(radius: 16)
                .offset(x: 26, y: -12)

            VStack(alignment: .trailing, spacing: 7) {
                ForEach(tasks) { task in
                    TaskWhisperRow(task: task)
                        .transition(
                            .asymmetric(
                                insertion: .opacity.combined(with: .offset(x: 8)),
                                removal: .opacity.combined(with: .offset(x: 5))
                            )
                        )
                }
            }
            .padding(.vertical, 2)
        }
        .animation(.easeInOut(duration: 0.32), value: tasks)
    }
}

private struct TaskWhisperRow: View {
    let task: ActiveTaskItem

    var body: some View {
        HStack(spacing: 7) {
            Text(task.compactDisplayText)
                .font(.system(size: 11.5, weight: .regular, design: .rounded))
                .foregroundStyle(textColor)
                .lineLimit(1)
                .truncationMode(.tail)
                .shadow(color: .black.opacity(0.68), radius: 5, x: 0, y: 1)
                .shadow(color: .black.opacity(0.36), radius: 1.5, x: 0, y: 0.5)

            TaskBreathingDot(status: task.status)
        }
    }

    private var textColor: Color {
        switch task.status {
        case .running:
            return Color.white.opacity(0.74)
        case .needsInput:
            return Color(red: 1.0, green: 0.91, blue: 0.74).opacity(0.88)
        case .done:
            return Color(red: 0.80, green: 0.96, blue: 0.88).opacity(0.72)
        case .failed:
            return Color(red: 1.0, green: 0.80, blue: 0.80).opacity(0.76)
        case .cancelled:
            return Color.white.opacity(0.48)
        }
    }
}

private struct TaskBreathingDot: View {
    let status: BackgroundTaskStatus

    var body: some View {
        Group {
            if status.isTerminal {
                TerminalTaskDot(color: dotColor, muted: status == .cancelled)
                    .id("terminal-\(status.rawValue)")
            } else {
                ActiveTaskBreathingDot(
                    color: dotColor,
                    cycleDuration: status == .needsInput ? 1.4 : 2.2
                )
                .id("active-\(status.rawValue)")
            }
        }
        .frame(width: 11, height: 11)
    }

    private var dotColor: Color {
        switch status {
        case .running:
            return Color(red: 0.44, green: 0.86, blue: 0.99)
        case .needsInput:
            return Color(red: 0.99, green: 0.76, blue: 0.36)
        case .done:
            return Color(red: 0.44, green: 0.92, blue: 0.72)
        case .failed:
            return Color(red: 0.98, green: 0.50, blue: 0.52)
        case .cancelled:
            return Color.white.opacity(0.50)
        }
    }
}

private struct ActiveTaskBreathingDot: View {
    let color: Color
    let cycleDuration: Double

    @State private var isBreathing: Bool = false

    var body: some View {
        ZStack {
            Circle()
                .fill(color.opacity(isBreathing ? 0.48 : 0.14))
                .frame(width: 11, height: 11)
                .blur(radius: 2.5)
                .scaleEffect(isBreathing ? 1.32 : 0.85)

            Circle()
                .fill(color.opacity(isBreathing ? 0.96 : 0.48))
                .frame(width: 5, height: 5)
                .shadow(color: color.opacity(0.55), radius: 3, x: 0, y: 0)
        }
        .onAppear {
            withAnimation(.easeInOut(duration: cycleDuration).repeatForever(autoreverses: true)) {
                isBreathing = true
            }
        }
    }
}

private struct TerminalTaskDot: View {
    let color: Color
    let muted: Bool

    @State private var settled: Bool = false

    var body: some View {
        ZStack {
            if !muted {
                Circle()
                    .fill(color.opacity(settled ? 0.12 : 0.50))
                    .frame(width: 11, height: 11)
                    .blur(radius: 2.5)
                    .scaleEffect(settled ? 0.92 : 1.35)
            }

            Circle()
                .fill(color.opacity(muted ? 0.50 : (settled ? 0.72 : 0.96)))
                .frame(width: 5, height: 5)
                .shadow(color: color.opacity(muted ? 0.2 : 0.5), radius: 3, x: 0, y: 0)
        }
        .onAppear {
            guard !muted else { return }
            withAnimation(.easeOut(duration: 1.0)) {
                settled = true
            }
        }
    }
}
