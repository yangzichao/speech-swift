import MLX
import XCTest
@testable import AudioCommon
@testable import Qwen3ASR

final class E2EQwen3AudioWindowCacheTests: XCTestCase {
    private func loadModel() async throws -> Qwen3ASRModel {
        let directory = ProcessInfo.processInfo.environment["QWEN3_TEST_MODEL"].map { URL(fileURLWithPath: $0) }
        return try await Qwen3ASRModel.fromPretrained(
            modelId: directory.map { "aufklarer/" + $0.lastPathComponent } ?? Qwen3ASRModel.defaultModelId,
            cacheDir: directory, offlineMode: directory != nil)
    }

    private func loadAudio() throws -> [Float] {
        let url = try XCTUnwrap(Bundle.module.url(forResource: "test_audio", withExtension: "wav"))
        let (samples, rate) = try AudioFileLoader.loadWAV(url: url)
        let clip = AudioFileLoader.resample(samples, from: rate, to: 16_000)
        return clip
    }

    func testReusedWindowAndTailMatchFullEncoding() async throws {
        let model = try await loadModel()
        let audio = try loadAudio()
        let features = model.featureExtractor.process(audio, sampleRate: 16_000)
        let cache = Qwen3AudioWindowCache()
        let lengths = [
            799, 800, 801, 808, 809, 845, 899, 900, 901, 950, 1032, 1100, 1200,
            1201, 1202, 1210, 1233, 1234, 1300, 1320, 1499, 1600, 1625, 1700, 1701,
        ]
        for frames in lengths {
            let input = features[0..., 0..<frames]
            let expected = model.audioEncoder(input.expandedDimensions(axis: 0))
            let actual = cache.encode(input, with: model.audioEncoder)
            XCTAssertEqual(expected.shape, actual.shape)
            let shouldReuse = (801...1700).contains(frames) && frames != 1201
            XCTAssertEqual(cache.reusedFrameCount, shouldReuse ? 800 : 0)
            XCTAssertEqual(abs(expected - actual).max().item(Float.self), 0, "frames: \(frames)")
        }
    }

    func testExactWindowCanBeReturnedWithoutAnEmptyTail() async throws {
        let model = try await loadModel()
        let cache = Qwen3AudioWindowCache()
        let features = model.featureExtractor.process(Array(try loadAudio().prefix(128_000)), sampleRate: 16_000)
        let first = cache.encode(features, with: model.audioEncoder)
        let repeated = cache.encode(features, with: model.audioEncoder)
        XCTAssertEqual(cache.reusedFrameCount, 800)
        XCTAssertEqual(abs(first - repeated).max().item(Float.self), 0)
    }

    func testChangedNormalizationAndChangedAudioInvalidateTheWindow() async throws {
        let model = try await loadModel()
        let cache = Qwen3AudioWindowCache()
        let quiet = [Float](repeating: 0, count: 140_000)
        let loudTail = quiet + (0..<16_000).map { Float(sin(Double($0) * 0.2)) }
        var edited = loudTail
        edited[5000] = 0.5
        for samples in [quiet, loudTail, edited] {
            let input = model.featureExtractor.process(samples, sampleRate: 16_000)
            let actual = cache.encode(input, with: model.audioEncoder)
            XCTAssertEqual(cache.reusedFrameCount, 0)
            let expected = model.audioEncoder(input.expandedDimensions(axis: 0))
            XCTAssertEqual(abs(expected - actual).max().item(Float.self), 0)
        }
    }

    func testFinalAfterPreviewMatchesOnePass() async throws {
        let model = try await loadModel()
        let audio = try loadAudio()
        let cache = Qwen3AudioWindowCache()
        let options = Qwen3DecodingOptions(noRepeatNgramSize: 3)
        let preview = Array(audio.prefix(160_000))
        let final = Array(audio.prefix(168_000)) + [Float](repeating: 0, count: 16_000)
        _ = model.transcribe(audio: preview, options: options, audioWindowCache: cache)
        let expected = model.transcribe(audio: final, options: options)
        XCTAssertFalse(expected.isEmpty)
        XCTAssertEqual(model.transcribe(audio: final, options: options, audioWindowCache: cache), expected)
        XCTAssertEqual(cache.reusedFrameCount, 800)
    }
}
