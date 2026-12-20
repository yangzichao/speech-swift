import MLX

/// A single complete attention window for successive decodes of a growing
/// utterance. Use on one serial decode loop and discard at the utterance end.
/// The encoder weights must remain fixed for the lifetime of the cache.
public final class Qwen3AudioWindowCache {
    private weak var encoder: Qwen3AudioEncoder?
    private var savedProjection: AudioWindowProjection?
    private var savedFeatures: [Float] = []
    private var savedEmbeddings: MLXArray?
    /// Number of mel frames served from the cache on the last call.
    public private(set) var reusedFrameCount = 0

    public init() {}

    func encode(_ features: MLXArray, with encoder: Qwen3AudioEncoder) -> MLXArray {
        reusedFrameCount = 0
        let frameCount = features.dim(1)
        let windowFrames = encoder.config.nWindowInfer
        let batched = features.expandedDimensions(axis: 0)
        guard let projection = AudioWindowProjection(frames: frameCount, config: encoder.config) else {
            return encoder(batched)
        }

        // Compare the normalized features themselves. Even an append-only
        // recording can change earlier frames via reflection or log-mel clipping.
        let prefix = features.transposed()[0..<windowFrames, 0...].asArray(Float.self)
        if self.encoder === encoder, savedProjection == projection,
           let savedEmbeddings, savedFeatures == prefix {
            reusedFrameCount = windowFrames
            if frameCount == windowFrames { return savedEmbeddings }
            let suffix = batched[0..., 0..., windowFrames...]
            let tail = encoder.encodeForTranscription(suffix, followsFullWindow: true)
            return concatenated([savedEmbeddings, tail], axis: 0)
        }

        let encoded = encoder(batched)
        self.encoder = encoder
        savedProjection = projection
        savedFeatures = prefix
        savedEmbeddings = encoded[0..<encoder.getOutputLength(windowFrames), 0...]
        return encoded
    }
}
