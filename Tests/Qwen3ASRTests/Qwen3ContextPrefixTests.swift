import MLX
import XCTest
@testable import Qwen3ASR

/// Token matching behind ``Qwen3ContextPrefix`` and the conditions under which
/// a prefix is ignored. No model download, no GPU evaluation.
final class Qwen3ContextPrefixTests: XCTestCase {
    private func shared(_ first: [Int32], _ second: [Int32]) -> Int {
        Qwen3ContextPrefix.sharedTokenCount(first[...], second[...])
    }

    func testSharedTokenCountStopsAtTheFirstDifference() {
        XCTAssertEqual(shared([1, 2, 3], [1, 2, 3]), 3)
        XCTAssertEqual(shared([1, 2, 3], [1, 2, 3, 4]), 3)
        XCTAssertEqual(shared([1, 2, 9], [1, 2, 3, 4]), 2)
        XCTAssertEqual(shared([9, 2, 3], [1, 2, 3]), 0)
        XCTAssertEqual(shared([], [1]), 0)
    }

    private func makeDecoder() -> QuantizedTextModel {
        var config = TextDecoderConfig()
        config.hiddenSize = 64
        config.intermediateSize = 64
        config.numLayers = 0
        return QuantizedTextModel(config: config)
    }

    private func makePrefix(_ tokenIds: [Int32], decoder: QuantizedTextModel) -> Qwen3ContextPrefix {
        let state = MLXArray.zeros([1, 2, tokenIds.count, 4])
        return Qwen3ContextPrefix(tokenIds: tokenIds, layerCaches: [(state, state)], decoder: decoder)
    }

    func testReusableStateIsCutToTheSharedTokens() throws {
        let decoder = makeDecoder()
        let tokenIds = [Int32](0..<50)
        let prefix = makePrefix(tokenIds, decoder: decoder)

        let whole = try XCTUnwrap(
            prefix.reusableState(for: tokenIds[...], promptTokenCount: 200, decoder: decoder))
        XCTAssertEqual(whole.tokenCount, 50)
        XCTAssertEqual(whole.layerCaches[0].0.shape, [1, 2, 50, 4])

        let extended = try XCTUnwrap(
            prefix.reusableState(for: tokenIds[..<40] + [90, 91], promptTokenCount: 200, decoder: decoder))
        XCTAssertEqual(extended.tokenCount, 40)
        XCTAssertEqual(extended.layerCaches[0].0.shape, [1, 2, 40, 4])
        XCTAssertEqual(extended.layerCaches[0].1.shape, [1, 2, 40, 4])
    }

    func testPrefixIsIgnoredWhenNothingMatchesOrTheModelDiffers() {
        let decoder = makeDecoder()
        let tokenIds = [Int32](0..<50)
        let prefix = makePrefix(tokenIds, decoder: decoder)

        XCTAssertNil(prefix.reusableState(for: [90, 1, 2], promptTokenCount: 200, decoder: decoder))
        XCTAssertNil(
            prefix.reusableState(for: tokenIds[...], promptTokenCount: 200, decoder: makeDecoder()))
    }

    func testBothPartsOfTheSplitKeepTheMinimumLength() {
        let decoder = makeDecoder()
        let tokenIds = [Int32](0..<50)
        let prefix = makePrefix(tokenIds, decoder: decoder)
        func reused(shared: Int, promptTokenCount: Int) -> Int? {
            prefix.reusableState(
                for: tokenIds[..<shared] + [90], promptTokenCount: promptTokenCount, decoder: decoder
            )?.tokenCount
        }

        XCTAssertNil(reused(shared: 31, promptTokenCount: 200))
        XCTAssertEqual(reused(shared: 32, promptTokenCount: 200), 32)
        // Short audio: reuse less, so that 32 tokens are left to compute.
        XCTAssertEqual(reused(shared: 50, promptTokenCount: 82), 50)
        XCTAssertEqual(reused(shared: 50, promptTokenCount: 70), 38)
        XCTAssertNil(reused(shared: 50, promptTokenCount: 63))
    }

    func testPrefixDoesNotKeepTheDecoderAlive() {
        var decoder: QuantizedTextModel? = makeDecoder()
        weak var released = decoder
        let prefix = makePrefix([1], decoder: decoder!)
        decoder = nil
        XCTAssertNil(released)
        XCTAssertGreaterThan(prefix.byteCount, 0)
    }

    func testOptionsCarryThePrefixThroughLongInputEscalation() {
        let decoder = makeDecoder()
        let options = Qwen3DecodingOptions(contextPrefix: makePrefix([1, 2], decoder: decoder))
        let adapted = options.adaptedFor(audioDurationSeconds: 60)
        XCTAssertEqual(adapted.noRepeatNgramSize, 3)
        XCTAssertEqual(adapted.contextPrefix?.tokenIds, [1, 2])
        XCTAssertNil(Qwen3DecodingOptions().contextPrefix)
    }
}
