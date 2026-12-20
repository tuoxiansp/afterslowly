import Foundation

/// Pure, deterministic state machine tracking active TTS audio chunks per turn,
/// barge-in / reset invalidation generations, and exact `playback_done` completion.
public struct DuplexTurnPlaybackTracker: Sendable {
    public private(set) var minAllowedTurnId: Int = 0
    public var currentTurnId: Int = 0
    public private(set) var generation: UInt64 = 1

    private var activeChunksByTurn: [Int: Set<Int>] = [:]
    private var ttsDoneTurns: Set<Int> = []
    private var playbackDoneSentTurns: Set<Int> = []

    public init() {}

    /// True if any audio chunk is currently scheduled or playing for an active turn.
    public var hasActivePlayback: Bool {
        !activeChunksByTurn.isEmpty
    }

    public func activeChunkCount(for turnId: Int) -> Int {
        activeChunksByTurn[turnId]?.count ?? 0
    }

    /// Resets turn tracking when a brand-new server session starts (v1 `session` with a new `session_id`).
    @discardableResult
    public mutating func resetForNewSession() -> UInt64 {
        generation &+= 1
        minAllowedTurnId = 0
        currentTurnId = 0
        activeChunksByTurn.removeAll()
        ttsDoneTurns.removeAll()
        playbackDoneSentTurns.removeAll()
        return generation
    }

    /// Returns whether an incoming audio frame or `subtitle` for `turnId` is still valid.
    public func shouldAccept(turnId: Int) -> Bool {
        turnId >= minAllowedTurnId
    }

    /// Registers a newly scheduled audio chunk if its turn has not been superseded.
    public mutating func registerScheduledChunk(turnId: Int, seq: Int) -> (accepted: Bool, generation: UInt64) {
        guard shouldAccept(turnId: turnId) else {
            return (false, generation)
        }
        activeChunksByTurn[turnId, default: []].insert(seq)
        return (true, generation)
    }

    /// Records that the server finished synthesizing `turnId` (`tts_done`).
    /// Returns `turnId` immediately if all audio chunks for this turn have already finished playing
    /// (so the caller should send `{"type":"playback_done","turn_id":turnId}`).
    public mutating func markTTSDone(turnId: Int, cancelled: Bool) -> Int? {
        guard !cancelled, shouldAccept(turnId: turnId), !playbackDoneSentTurns.contains(turnId) else {
            return nil
        }
        ttsDoneTurns.insert(turnId)
        return popPlaybackDoneIfReady(for: turnId)
    }

    /// Records that a scheduled audio buffer finished playing on the speaker.
    /// Ignores callbacks belonging to a superseded generation (e.g., flushed during barge-in).
    /// Returns `turnId` when `tts_done` has been received and this was the final remaining buffer.
    public mutating func markChunkPlaybackFinished(turnId: Int, seq: Int, generation chunkGeneration: UInt64) -> Int? {
        guard chunkGeneration == generation else {
            return nil
        }
        if var seqs = activeChunksByTurn[turnId] {
            seqs.remove(seq)
            if seqs.isEmpty {
                activeChunksByTurn.removeValue(forKey: turnId)
            } else {
                activeChunksByTurn[turnId] = seqs
            }
        }
        return popPlaybackDoneIfReady(for: turnId)
    }

    /// Immediately invalidates all queued/playing buffers (on `audio_clear`, barge-in, reset, or disconnect).
    @discardableResult
    public mutating func clearPlayback(newMinTurnId: Int? = nil, forceResetMin: Bool = false) -> UInt64 {
        generation &+= 1
        if forceResetMin {
            minAllowedTurnId = newMinTurnId ?? 0
        } else if let newMinTurnId, newMinTurnId > minAllowedTurnId {
            minAllowedTurnId = newMinTurnId
        }
        activeChunksByTurn.removeAll()
        ttsDoneTurns.removeAll()
        return generation
    }

    private mutating func popPlaybackDoneIfReady(for turnId: Int) -> Int? {
        guard ttsDoneTurns.contains(turnId),
              !playbackDoneSentTurns.contains(turnId),
              activeChunksByTurn[turnId]?.isEmpty ?? true
        else {
            return nil
        }
        ttsDoneTurns.remove(turnId)
        playbackDoneSentTurns.insert(turnId)
        return turnId
    }
}
