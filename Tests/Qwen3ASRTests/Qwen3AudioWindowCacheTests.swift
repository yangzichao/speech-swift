import XCTest
@testable import Qwen3ASR

final class Qwen3AudioWindowCacheTests: XCTestCase {
    func testProjectionMatchesPaddedConvolutionRowsForBothEncoders() {
        for config in [Qwen3AudioEncoderConfig.small, .large] {
            for frames in 0...1800 {
                let projection = AudioWindowProjection(frames: frames, config: config)
                guard (800...1700).contains(frames) else {
                    XCTAssertNil(projection)
                    continue
                }
                let chunks = (frames + 99) / 100
                let rowTiles = (chunks * 13 + 31) / 32
                let columnTiles = config.dModel / 32
                let partitions = (config.convOutInputDim / 16) / (rowTiles * columnTiles)
                XCTAssertEqual(projection, partitions > 2 ? .fourPartitions : .twoPartitions)
            }
        }
    }
}
