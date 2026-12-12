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
/// The state is never written to, so one prefix can serve any number of calls.
/// It stays in memory for as long as the caller holds it; see ``byteCount``.
public struct Qwen3ContextPrefix: @unchecked Sendable {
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

    /// The kept state cut to the tokens `promptTokenIds` starts with, or `nil`
    /// when nothing can be reused.
    func reusableState(
        for promptTokenIds: ArraySlice<Int32>, decoder: QuantizedTextModel
    ) -> (tokenCount: Int, layerCaches: [(MLXArray, MLXArray)])? {
        guard self.decoder === decoder else { return nil }
        let shared = Self.sharedTokenCount(tokenIds[...], promptTokenIds)
        guard shared > 0 else { return nil }
        guard shared < tokenIds.count else { return (shared, layerCaches) }
        return (
            shared,
            layerCaches.map { keys, values in
                (keys[0..., 0..., 0..<shared, 0...], values[0..., 0..., 0..<shared, 0...])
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
    /// `nil` when `context` is empty or the model is not loaded.
    func makeContextPrefix(_ context: String) -> Qwen3ContextPrefix? {
        guard isLoaded, !context.isEmpty, let textDecoder, let tokenizer else { return nil }
        defer {
            StreamOrDevice.default.stream.synchronize()
            Memory.clearCache()
        }
        let tokenIds = Self.buildPromptTokenIds(
            language: nil, context: context, tokenizer: tokenizer
        ).prefix
        let (_, layerCaches) = textDecoder(inputIds: MLXArray(tokenIds).expandedDimensions(axis: 0))
        eval(layerCaches.flatMap { [$0.0, $0.1] })
        return Qwen3ContextPrefix(tokenIds: tokenIds, layerCaches: layerCaches, decoder: textDecoder)
    }
}
