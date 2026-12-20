/// Keep the same reduction order as a full pass in the MLX 0.31 Metal
/// kernels. These bounds cover the 0.6B and 1.7B encoders. Recheck the
/// elementwise parity tests when changing kernels or encoder dimensions.
enum AudioWindowProjection: Equatable {
    case fourPartitions
    case twoPartitions

    init?(frames: Int, config: Qwen3AudioEncoderConfig) {
        // convOut sees 13 rows per padded 100-frame chunk. In MLX's
        // steel_gemm_splitk_axpby the 7680-wide reduction switches from
        // four partitions to two at 161 rows (the 13th chunk). The same
        // audio prefix cannot be reused across this boundary.
        guard config.nWindowInfer == 800, config.nWindow == 50,
              config.convOutInputDim == 7680, config.dModel == 896 || config.dModel == 1024,
              (config.nWindowInfer...1700).contains(frames) else { return nil }
        self = frames <= 1200 ? .fourPartitions : .twoPartitions
    }

    // A window is 104 tokens. Keep the tail at offset 104 % 32 in the
    // SDPA key tile, using a separate, fully isolated attention block.
    static let attentionPadding = 104 % 32

    // The FFN down projection uses two split-K partitions once its input
    // reaches the third 32-row tile. Only pad this projection, not the FFN.
    static let minimumProjectionRows = 65
}
