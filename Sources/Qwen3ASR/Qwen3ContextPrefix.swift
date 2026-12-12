import MLX

/// Decoder state for the text that precedes the audio in a prompt, computed
/// once and reused by later transcriptions.
///
/// A long context (a vocabulary list, for example) is otherwise read again by
/// every `transcribe` call. Build the prefix once with
/// ``Qwen3ASRModel/makeContextPrefix(_:)`` and pass it in
/// ``Qwen3DecodingOptions/contextPrefix`` together with the full context.
///
/// Reuse is decided on tokens: a call skips the leading tokens its own prompt
/// shares with the prefix and computes the rest. A context that extends the
/// prefix text reuses nearly all of it. An unrelated context, or a prefix built
/// by another model, saves nothing and is still decoded correctly.
///
/// A match shorter than ``minimumPartLength`` tokens is not reused, because
/// splitting the prompt there would change the logits slightly.
///
/// The state is never written to, so one prefix can serve any number of calls.
/// It stays in memory for as long as the caller holds it; see ``byteCount``.
public struct Qwen3ContextPrefix: @unchecked Sendable {
    /// Fewest tokens on either side of the split between kept and computed state.
    ///
    /// MLX multiplies short inputs by quantized weights with a different kernel,
    /// whose rounding differs. The length where it switches depends on the GPU
    /// and is at most 32 (`get_qmv_batch_limit` in MLX's Metal backend). With
    /// both parts at least this long, they use the same kernel as one pass.
    static let minimumPartLength = 32

    let tokenIds: [Int32]
    let layerCaches: [(MLXArray, MLXArray)]
    private weak var decoder: QuantizedTextModel?

    init(tokenIds: [Int32], layerCaches: [(MLXArray, MLXArray)], decoder: QuantizedTextModel) {
        self.tokenIds = tokenIds
        self.layerCaches = layerCaches
        self.decoder = decoder
    }

    /// Memory held by the kept keys and values.
    public var byteCount: Int {
        layerCaches.reduce(0) { $0 + $1.0.nbytes + $1.1.nbytes }
    }

    /// The kept state cut to the tokens `textBeforeAudio` starts with, or `nil`
    /// when nothing can be reused.
    ///
    /// `promptTokenCount` is the length of the whole prompt, audio included.
    func reusableState(
        for textBeforeAudio: ArraySlice<Int32>, promptTokenCount: Int, decoder: QuantizedTextModel
    ) -> (tokenCount: Int, layerCaches: [(MLXArray, MLXArray)])? {
        guard self.decoder === decoder else { return nil }
        let reused = min(
            Self.sharedTokenCount(tokenIds[...], textBeforeAudio),
            promptTokenCount - Self.minimumPartLength)
        guard reused >= Self.minimumPartLength else { return nil }
        guard reused < tokenIds.count else { return (reused, layerCaches) }
        return (
            reused,
            layerCaches.map { keys, values in
                (keys[0..., 0..., 0..<reused, 0...], values[0..., 0..., 0..<reused, 0...])
            }
        )
    }

    static func sharedTokenCount(_ first: ArraySlice<Int32>, _ second: ArraySlice<Int32>) -> Int {
        zip(first, second).prefix { $0 == $1 }.count
    }
}

public extension Qwen3ASRModel {
    /// Reads `context` once and keeps the decoder state for
    /// ``Qwen3DecodingOptions/contextPrefix``.
    ///
    /// Pass the part of the context that stays the same between calls. Returns
    /// `nil` when `context` is too short to be reused (fewer than about 30
    /// tokens) or the model is not loaded.
    func makeContextPrefix(_ context: String) -> Qwen3ContextPrefix? {
        guard isLoaded, !context.isEmpty, let textDecoder, let tokenizer else { return nil }
        let tokenIds = Self.buildPromptTokenIds(
            language: nil, context: context, tokenizer: tokenizer
        ).prefix
        guard tokenIds.count >= Qwen3ContextPrefix.minimumPartLength else { return nil }
        defer {
            StreamOrDevice.default.stream.synchronize()
            Memory.clearCache()
        }
        let (_, layerCaches) = textDecoder(inputIds: MLXArray(tokenIds).expandedDimensions(axis: 0))
        eval(layerCaches.flatMap { [$0.0, $0.1] })
        return Qwen3ContextPrefix(tokenIds: tokenIds, layerCaches: layerCaches, decoder: textDecoder)
    }
}
