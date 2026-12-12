import MLX
import XCTest
@testable import AudioCommon
@testable import Qwen3ASR

/// A context prefix may only save time: every decode has to return what the
/// same call returns without it.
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

        let reused = try XCTUnwrap(prefix.reusableState(for: extended[...], decoder: decoder))
        // Only the turn markers after the context, and at most one token merged
        // across the boundary, have to be computed again.
        let turnMarkerCount = 6
        XCTAssertGreaterThanOrEqual(reused.tokenCount, prefix.tokenIds.count - turnMarkerCount - 1)
    }

    func testEmptyContextHasNoPrefix() async throws {
        let model = try await Qwen3ASRModel.fromPretrained()
        XCTAssertNil(model.makeContextPrefix(""))
        model.unload()
        XCTAssertNil(model.makeContextPrefix(Self.vocabulary))
    }
}
