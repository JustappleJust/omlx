// SPDX-License-Identifier: Apache-2.0

import AVFoundation
import CoreMedia
import Foundation
import NaturalLanguage
import Speech

private struct Request: Decodable {
    let language: String?
    let keywords: [String]
    let words: Bool
}

private struct Word: Encodable {
    let word: String
    let start: Double
    let end: Double
}

private struct Segment: Encodable {
    let text: String
    let start: Double
    let end: Double
    let words: [Word]?
}

private struct Message: Encodable {
    let type: String
    var language: String? = nil
    var duration: Double? = nil
    var segment: Segment? = nil
}

private enum Failure: Int32, Error {
    case invalidAudio = 65
    case unsupportedLocale = 66
    case assetsUnavailable = 69
}

private func emit(_ message: Message) throws {
    var line = try JSONEncoder().encode(message)
    line.append(10)
    try FileHandle.standardOutput.write(contentsOf: line)
}

private func matches(_ candidate: Locale, requested: Locale) -> Bool {
    let language = requested.language
    guard language.languageCode == candidate.language.languageCode else { return false }
    if language.script != nil || (language.languageCode?.identifier == "zh" && requested.region != nil) {
        return Locale.Language(identifier: language.maximalIdentifier).script ==
            Locale.Language(identifier: candidate.language.maximalIdentifier).script
    }
    return true
}

private func wordTimes(_ text: AttributedString, language: String) -> [Word] {
    let tokenizer = NLTokenizer(unit: .word)
    tokenizer.setLanguage(NLLanguage(rawValue: language))
    let plain = String(text.characters)
    tokenizer.string = plain
    let tokens = tokenizer.tokens(for: plain.startIndex..<plain.endIndex)
    var position = plain.startIndex
    let timed = text.runs.compactMap { run -> (Range<String.Index>, Double, Double)? in
        let lower = position
        position = plain.unicodeScalars.index(position, offsetBy: text[run.range].unicodeScalars.count)
        guard let time = run.audioTimeRange else { return nil }
        let start = time.start.seconds
        let end = time.end.seconds
        guard start.isFinite, end.isFinite, start >= 0, end > start else { return nil }
        return (lower..<position, start, end)
    }
    var first = 0
    return tokens.enumerated().compactMap { index, token in
        while first < timed.count, timed[first].0.upperBound <= token.lowerBound { first += 1 }
        var cursor = token.lowerBound
        let previousEnd = index == 0 ? plain.startIndex : tokens[index - 1].upperBound
        let nextStart = index + 1 == tokens.count ? plain.endIndex : tokens[index + 1].lowerBound
        for (range, _, end) in timed[first...] {
            // Do not split a timing run shared by more than one token.
            guard range.lowerBound <= cursor, range.lowerBound >= previousEnd,
                  range.upperBound <= nextStart else { return nil }
            cursor = range.upperBound
            if cursor >= token.upperBound {
                return Word(word: String(plain[token]), start: timed[first].1, end: end)
            }
        }
        return nil
    }
}

private func analyze<Module: SpeechModule>(
    _ module: Module, file: AVAudioFile, locale: Locale, request: Request,
    text: @escaping @Sendable (Module.Result) -> AttributedString
) async throws {
    do {
        if let install = try await AssetInventory.assetInstallationRequest(supporting: [module]) {
            try await install.downloadAndInstall()
        }
    } catch {
        throw Failure.assetsUnavailable
    }

    let analyzer = SpeechAnalyzer(modules: [module])
    if !request.keywords.isEmpty {
        let context = AnalysisContext()
        context.contextualStrings[.general] = request.keywords
        try await analyzer.setContext(context)
    }
    let language = locale.language.languageCode?.identifier ?? locale.identifier
    let duration = Double(file.length) / file.processingFormat.sampleRate
    try emit(Message(type: "ready", language: language, duration: duration))

    async let results: Void = {
        for try await result in module.results where result.isFinal {
            let attributed = text(result)
            let transcript = String(attributed.characters)
            if transcript.isEmpty { continue }
            let start = result.range.start.seconds
            let end = result.range.end.seconds
            guard start.isFinite, end.isFinite, start >= 0, end >= start else { continue }
            try emit(Message(type: "segment", segment: Segment(
                text: transcript, start: start, end: end,
                words: request.words ? wordTimes(attributed, language: language) : nil
            )))
        }
    }()
    do {
        if let lastSample = try await analyzer.analyzeSequence(from: file) {
            try await analyzer.finalizeAndFinish(through: lastSample)
        } else {
            await analyzer.cancelAndFinishNow()
        }
        try await results
    } catch {
        await analyzer.cancelAndFinishNow()
        throw error
    }
    try emit(Message(type: "done"))
}

private func transcribe(file: AVAudioFile, request: Request) async throws {
    let languages = request.language.map { [$0] } ?? (Locale.preferredLanguages + ["en-US"])
    for language in languages {
        let requested = Locale(identifier: language)
        if request.keywords.isEmpty, SpeechTranscriber.isAvailable,
           let locale = await SpeechTranscriber.supportedLocale(equivalentTo: requested),
           matches(locale, requested: requested) {
            let module = SpeechTranscriber(
                locale: locale, transcriptionOptions: [], reportingOptions: [],
                attributeOptions: request.words ? [.audioTimeRange] : []
            )
            try await analyze(module, file: file, locale: locale, request: request) { $0.text }
            return
        }
        if let locale = await DictationTranscriber.supportedLocale(equivalentTo: requested),
           matches(locale, requested: requested) {
            let module = DictationTranscriber(
                locale: locale, contentHints: [], transcriptionOptions: [.punctuation],
                reportingOptions: [.frequentFinalization],
                attributeOptions: request.words ? [.audioTimeRange] : []
            )
            try await analyze(module, file: file, locale: locale, request: request) { $0.text }
            return
        }
    }
    throw Failure.unsupportedLocale
}

@main
private enum MacOSTranscribe {
    static func main() async {
        let arguments = CommandLine.arguments.dropFirst()
        if arguments.elementsEqual(["--version"]) {
            print("macos-transcribe 1")
            return
        }
        guard arguments.count == 1, let path = arguments.first else { exit(64) }
        do {
            let request = try JSONDecoder().decode(Request.self, from: FileHandle.standardInput.readDataToEndOfFile())
            let file: AVAudioFile
            do {
                file = try AVAudioFile(forReading: URL(fileURLWithPath: path))
            } catch {
                throw Failure.invalidAudio
            }
            guard file.length > 0 else { throw Failure.invalidAudio }
            try await transcribe(file: file, request: request)
        } catch let failure as Failure {
            exit(failure.rawValue)
        } catch {
            let failure = error as NSError
            let diagnostic = "macos-transcribe: \(failure.domain) (\(failure.code))\n"
            try? FileHandle.standardError.write(contentsOf: Data(diagnostic.utf8))
            exit(70)
        }
    }
}
