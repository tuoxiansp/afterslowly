import Foundation
import XCTest
@testable import DuplexVoiceCore

final class SystemAudioEchoCancellerTests: XCTestCase {
    private func rms(_ samples: [Float]) -> Float {
        guard !samples.isEmpty else { return 0 }
        let sumSq = samples.reduce(Float(0)) { $0 + $1 * $1 }
        return sqrt(sumSq / Float(samples.count))
    }

    func testDisabledCancellerPassesThroughUnchanged() {
        let aec = NLMSAdaptiveEchoCanceller(filterLength: 128)
        let samples: [Float] = (0..<320).map { sin(Float($0) * 0.1) * 0.5 }
        let pcm = DuplexBinaryProtocol.float32ToPCM16Data(samples)
        XCTAssertFalse(aec.isEnabled)
        XCTAssertEqual(aec.processMicPCM16(pcm), pcm)
    }

    func testNLMSAttenuatesSyntheticDelayedEcho() {
        let sampleRate = 16_000
        let totalSamples = sampleRate // 1 second
        let frameSize = 320 // 20 ms
        let delaySamples = 40 // 2.5 ms acoustic delay
        let echoGain: Float = 0.65

        let aec = NLMSAdaptiveEchoCanceller(
            filterLength: 256,
            stepSize: 0.35,
            regularization: 1e-3,
            doubleTalkRatioThreshold: 2.0,
            minReferenceEnergy: 1e-4
        )
        aec.isEnabled = true

        // Deterministic broadband pseudo-random reference signal (LFSR-like LCG)
        var seed: UInt64 = 0x1234_5678_9ABC_DEF0
        var reference = [Float](repeating: 0, count: totalSamples)
        for i in 0..<totalSamples {
            seed = seed &* 6364136223846793005 &+ 1442695040888963407
            let norm = Float(Int64(bitPattern: seed >> 1) % 20001 - 10000) / 10000.0
            reference[i] = norm * 0.45
        }

        // Mic receives delayed + attenuated echo of the reference signal
        var mic = [Float](repeating: 0, count: totalSamples)
        for i in delaySamples..<totalSamples {
            mic[i] = reference[i - delaySamples] * echoGain
        }

        var cleanedAll: [Float] = []
        cleanedAll.reserveCapacity(totalSamples)

        var offset = 0
        while offset + frameSize <= totalSamples {
            let refFrame = Array(reference[offset..<(offset + frameSize)])
            let micFrame = Array(mic[offset..<(offset + frameSize)])
            aec.pushReferenceSamples(refFrame)
            let cleaned = aec.processMicSamples(micFrame)
            cleanedAll.append(contentsOf: cleaned)
            offset += frameSize
        }

        // Measure steady-state attenuation over the last 0.4 seconds
        let tailStart = Int(Double(cleanedAll.count) * 0.6)
        let micTailRMS = rms(Array(mic[tailStart..<cleanedAll.count]))
        let cleanedTailRMS = rms(Array(cleanedAll[tailStart..<cleanedAll.count]))
        let reductionDB = 20.0 * log10(Double(micTailRMS) / max(Double(cleanedTailRMS), 1e-9))

        print(String(format: "[SystemAEC Test] micTailRMS=%.5f cleanedTailRMS=%.5f reduction=%.2f dB", micTailRMS, cleanedTailRMS, reductionDB))
        XCTAssertGreaterThan(micTailRMS, 0.05)
        XCTAssertGreaterThan(reductionDB, 10.0, "Expected NLMS AEC to attenuate delayed echo by > 10 dB")
    }

    func testPreservesNearEndSpeechWhenReferenceIsSilent() {
        let aec = NLMSAdaptiveEchoCanceller(filterLength: 256)
        aec.isEnabled = true

        let nearEnd: [Float] = (0..<640).map { sin(Float($0) * 0.08) * 0.4 }
        let out = aec.processMicSamples(nearEnd)
        let inRMS = rms(nearEnd)
        let outRMS = rms(out)

        XCTAssertEqual(outRMS, inRMS, accuracy: 0.01)
    }
}
