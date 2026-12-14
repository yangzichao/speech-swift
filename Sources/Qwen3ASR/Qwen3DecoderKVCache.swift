import MLX

public final class Qwen3DecoderKVCache {
    public static let stepTokens = 256
    public static let preallocationThreshold = 256

    private var keys: MLXArray?
    private var values: MLXArray?
    private var isPreallocated = false
    public private(set) var offset = 0

    public init() {}

    convenience init(keys: MLXArray, values: MLXArray) {
        self.init()
        _ = update(keys: keys, values: values)
    }

    public static func makeLayerCaches(count: Int) -> [Qwen3DecoderKVCache] {
        (0..<count).map { _ in Qwen3DecoderKVCache() }
    }

    public var arrays: [MLXArray] {
        [keys, values].compactMap { $0 }
    }

    func update(keys newKeys: MLXArray, values newValues: MLXArray) -> (MLXArray, MLXArray) {
        let previousOffset = offset
        offset = previousOffset + newKeys.dim(2)
        guard let currentKeys = keys, let currentValues = values else {
            if offset < Self.preallocationThreshold {
                keys = newKeys
                values = newValues
            } else {
                keys = Self.padded(newKeys, toHold: offset)
                values = Self.padded(newValues, toHold: offset)
                isPreallocated = true
            }
            return (newKeys, newValues)
        }
        if !isPreallocated {
            let keptKeys = Self.prefix(currentKeys, length: previousOffset)
            let keptValues = Self.prefix(currentValues, length: previousOffset)
            guard offset >= Self.preallocationThreshold else {
                let grownKeys = concatenated([keptKeys, newKeys], axis: 2)
                let grownValues = concatenated([keptValues, newValues], axis: 2)
                keys = grownKeys
                values = grownValues
                return (grownKeys, grownValues)
            }
            keys = Self.padded(keptKeys, toHold: offset)
            values = Self.padded(keptValues, toHold: offset)
            isPreallocated = true
        } else if offset > currentKeys.dim(2) {
            keys = Self.padded(currentKeys[.ellipsis, ..<previousOffset, 0...], toHold: offset)
            values = Self.padded(currentValues[.ellipsis, ..<previousOffset, 0...], toHold: offset)
        }
        keys![.ellipsis, previousOffset..<offset, 0...] = newKeys
        values![.ellipsis, previousOffset..<offset, 0...] = newValues
        return (keys![.ellipsis, ..<offset, 0...], values![.ellipsis, ..<offset, 0...])
    }

    public func trim(_ tokenCount: Int) {
        offset -= min(offset, tokenCount)
    }

    private static func prefix(_ array: MLXArray, length: Int) -> MLXArray {
        array.dim(2) == length ? array : array[.ellipsis, ..<length, 0...]
    }

    private static func padded(_ array: MLXArray, toHold positionCount: Int) -> MLXArray {
        let paddingCount = (positionCount / stepTokens + 1) * stepTokens - array.dim(2)
        let padding = MLXArray.zeros([array.dim(0), array.dim(1), paddingCount, array.dim(3)], dtype: array.dtype)
        return concatenated([array, padding], axis: 2)
    }
}
