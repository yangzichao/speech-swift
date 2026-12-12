import MLX
import XCTest
@testable import AudioCommon
@testable import Qwen3ASR

/// Every decode with a context prefix has to return what the same call returns
/// without it.
final class E2EQwen3ContextPrefixTests: XCTestCase {
    private static let sampleRate = 24_000
    private static let vocabulary = (1...120).map { "Term\($0)Replacement" }.joined(separator: "\n")

    private func loadAudio() throws -> [Float] {
        let url = try XCTUnwrap(Bundle.module.url(forResource: "test_audio", withExtension: "wav"))
        let (samples, sampleRate) = try AudioFileLoader.loadWAV(url: url)
        return AudioFileLoader.resample(samples, from: sampleRate, to: Self.sampleRate)
    }

    private func transcribe(
        _ audio: [Float], model: Qwen3ASRModel, context: String?, prefix: Qwen3ContextPrefix?, noRepeatNgramSize: Int
    ) -> String {
        model.transcribe(
            audio: audio, sampleRate: Self.sampleRate,
            options: Qwen3DecodingOptions(
                context: context, noRepeatNgramSize: noRepeatNgramSize, contextPrefix: prefix))
    }

    func testPrefixLeavesTranscriptsUnchanged() async throws {
        let model = try await Qwen3ASRModel.fromPretrained()
        let audio = try loadAudio()
        let prefix = try XCTUnwrap(model.makeContextPrefix(Self.vocabulary))
        XCTAssertGreaterThan(prefix.byteCount, 0)

        let contexts: [String?] = [
            Self.vocabulary,
            Self.vocabulary + "\nThe order was placed last week.",
            "An unrelated context.",
            nil,
        ]
        for context in contexts {
            for noRepeatNgramSize in [0, 3] {
                let expected = transcribe(
                    audio, model: model, context: context, prefix: nil, noRepeatNgramSize: noRepeatNgramSize)
                XCTAssertFalse(expected.isEmpty)
                // Twice: the first call must leave the kept state untouched.
                for _ in 0..<2 {
                    XCTAssertEqual(
                        transcribe(
                            audio, model: model, context: context, prefix: prefix,
                            noRepeatNgramSize: noRepeatNgramSize),
                        expected)
                }
            }
        }
    }

    func testExtendingTheContextReusesThePrefixTokens() async throws {
        let model = try await Qwen3ASRModel.fromPretrained()
        let decoder = try XCTUnwrap(model.textDecoder)
        let prefix = try XCTUnwrap(model.makeContextPrefix(Self.vocabulary))
        let extended = Qwen3ASRModel.buildPromptTokenIds(
            language: nil, context: Self.vocabulary + "\nMore text.", tokenizer: model.tokenizer
        ).prefix

        let reused = try XCTUnwrap(
            prefix.reusableState(
                for: extended[...], promptTokenCount: extended.count + 100, decoder: decoder))
        // Only the turn markers after the context, and at most one token merged
        // across the boundary, have to be computed again.
        let turnMarkerCount = 6
        XCTAssertGreaterThanOrEqual(reused.tokenCount, prefix.tokenIds.count - turnMarkerCount - 1)
    }

    /// Guards `minimumPartLength`: if MLX starts switching kernels at a longer
    /// input, a split at the minimum no longer reproduces the logits of one pass.
    func testSplittingAtTheMinimumLengthKeepsTheLogits() async throws {
        let model = try await Qwen3ASRModel.fromPretrained()
        let decoder = try XCTUnwrap(model.textDecoder)
        let tokenIds = Qwen3ASRModel.buildPromptTokenIds(
            language: nil, context: Self.vocabulary, tokenizer: model.tokenizer
        ).prefix
        let embeds = decoder.embedTokens(MLXArray(tokenIds).expandedDimensions(axis: 0))
        func lastLogits(_ hidden: MLXArray) -> MLXArray {
            decoder.embedTokens.asLinear(hidden[0..., (-1)..., 0...]).asType(.float32)
        }

        let onePass = lastLogits(decoder(inputsEmbeds: embeds).0)
        let minimum = Qwen3ContextPrefix.minimumPartLength
        for split in [minimum, tokenIds.count - minimum] {
            let (_, cache) = decoder(inputsEmbeds: embeds[0..., 0..<split, 0...])
            let (hidden, _) = decoder(inputsEmbeds: embeds[0..., split..., 0...], cache: cache)
            XCTAssertEqual(abs(lastLogits(hidden) - onePass).max().item(Float.self), 0, "split at \(split)")
        }
    }

    func testEmptyOrShortContextHasNoPrefix() async throws {
        let model = try await Qwen3ASRModel.fromPretrained()
        XCTAssertNil(model.makeContextPrefix(""))
        XCTAssertNil(model.makeContextPrefix("Term1Replacement"))
        model.unload()
        XCTAssertNil(model.makeContextPrefix(Self.vocabulary))
    }
}
