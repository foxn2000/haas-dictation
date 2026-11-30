import AVFoundation
import Dispatch
import Foundation
import Speech

// SpeechAnalyzer is entirely on-device and does not use
// SFSpeechRecognizer.requestAuthorization or NSSpeechRecognitionUsageDescription.
// Microphone authorization belongs to the recorder, not this PCM-only bridge.
// https://developer.apple.com/documentation/speech/asking-permission-to-use-speech-recognition
// AnalyzerInputConverter requires macOS 27; AVAudioConverter works on macOS 26.

public typealias LiveTextCallback = @convention(c) (
    UnsafeMutableRawPointer?, UnsafePointer<CChar>, UnsafePointer<CChar>
) -> Void

private func diagnostic(_ message: String) {
    FileHandle.standardError.write(Data("[apple_speech] \(message)\n".utf8))
}

private func report(_ operation: String, _ error: Error) {
    diagnostic("\(operation): \(String(reflecting: error))")
}

// The lock covers invocation as well as disabling the callback. Once disable()
// returns, Rust may release its context even if cancellation of Speech is slow.
private final class CallbackGate: @unchecked Sendable {
    private let lock = NSRecursiveLock()
    private var callback: LiveTextCallback?
    private var context: UnsafeMutableRawPointer?

    init(_ callback: @escaping LiveTextCallback, _ context: UnsafeMutableRawPointer?) {
        self.callback = callback
        self.context = context
    }

    func emit(_ committed: String, _ tentative: String) {
        lock.lock()
        defer { lock.unlock() }
        guard let callback else { return }
        committed.withCString { committed in
            tentative.withCString { tentative in
                callback(context, committed, tentative)
            }
        }
    }

    func disable() {
        lock.lock()
        defer { lock.unlock() }
        callback = nil
        context = nil
    }
}

private actor AssetInstaller {
    static let shared = AssetInstaller()
    private var installing = false

    func install(_ transcriber: SpeechTranscriber) async {
        guard !installing else { return }
        installing = true
        defer { installing = false }
        do {
            if let request = try await AssetInventory.assetInstallationRequest(
                supporting: [transcriber]
            ) {
                try await request.downloadAndInstall()
            }
        } catch {
            report("install ja_JP assets", error)
        }
    }
}

// A freshly copied buffer is transferred to audioQueue and never mutated by
// the producer again. AVAudioPCMBuffer itself predates Sendable annotations.
private struct AudioChunk: @unchecked Sendable {
    let buffer: AVAudioPCMBuffer
}

// Converter access is confined to audioQueue. Results only access the gate;
// neither long-lived task captures the session, so there is no retain cycle.
private final class LiveTranscriber: @unchecked Sendable {
    private let analyzer: SpeechAnalyzer
    private let input: AsyncStream<AnalyzerInput>.Continuation
    private let inputFormat: AVAudioFormat
    private let outputFormat: AVAudioFormat
    private let converter: AVAudioConverter
    private let audioQueue = DispatchQueue(label: "handy.apple-speech.audio")
    private let gate: CallbackGate
    private var resultsTask: Task<Void, Never>?

    private init(
        analyzer: SpeechAnalyzer,
        input: AsyncStream<AnalyzerInput>.Continuation,
        inputFormat: AVAudioFormat,
        outputFormat: AVAudioFormat,
        converter: AVAudioConverter,
        gate: CallbackGate
    ) {
        self.analyzer = analyzer
        self.input = input
        self.inputFormat = inputFormat
        self.outputFormat = outputFormat
        self.converter = converter
        self.gate = gate
    }

    static func start(gate: CallbackGate) async -> LiveTranscriber? {
        guard SpeechTranscriber.isAvailable else {
            diagnostic("SpeechTranscriber.isAvailable is false")
            return nil
        }
        guard let locale = await SpeechTranscriber.supportedLocale(
            equivalentTo: Locale(identifier: "ja_JP")
        ) else {
            diagnostic("SpeechTranscriber has no supported locale equivalent to ja_JP")
            return nil
        }
        let transcriber = SpeechTranscriber(
            locale: locale,
            transcriptionOptions: [],
            reportingOptions: [.volatileResults, .fastResults],
            attributeOptions: []
        )
        let installed = await SpeechTranscriber.installedLocales
        guard installed.contains(where: {
            $0.language.languageCode == locale.language.languageCode && $0.region == locale.region
        }) else {
            diagnostic("ja_JP assets are not installed; scheduling background installation")
            Task { await AssetInstaller.shared.install(transcriber) }
            return nil
        }
        guard let inputFormat = AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1),
              let outputFormat = await SpeechAnalyzer.bestAvailableAudioFormat(
                compatibleWith: [transcriber]
              ),
              let converter = AVAudioConverter(from: inputFormat, to: outputFormat)
        else {
            diagnostic("No compatible audio format or AVAudioConverter for ja_JP")
            return nil
        }
        converter.primeMethod = .none
        let (stream, input) = AsyncStream<AnalyzerInput>.makeStream()
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        let session = LiveTranscriber(
            analyzer: analyzer, input: input, inputFormat: inputFormat,
            outputFormat: outputFormat, converter: converter, gate: gate
        )
        do {
            try await analyzer.prepareToAnalyze(in: outputFormat)
            session.resultsTask = Task.detached {
                var committed = ""
                var tentative = ""
                do {
                    for try await result in transcriber.results {
                        guard !Task.isCancelled else { break }
                        let text = String(result.text.characters)
                        if result.isFinal {
                            committed += text
                            tentative = ""
                        } else {
                            tentative = text
                        }
                        gate.emit(committed, tentative)
                    }
                } catch {
                    report("results", error)
                }
            }
            try await analyzer.start(inputSequence: stream)
            return session
        } catch {
            report("start", error)
            gate.disable()
            input.finish()
            session.resultsTask?.cancel()
            await analyzer.cancelAndFinishNow()
            return nil
        }
    }

    func push(_ samples: UnsafePointer<Float>, count: Int) {
        guard let buffer = AVAudioPCMBuffer(
            pcmFormat: inputFormat, frameCapacity: AVAudioFrameCount(count)
        ), let channel = buffer.floatChannelData?[0] else { return }
        buffer.frameLength = AVAudioFrameCount(count)
        channel.update(from: samples, count: count)
        let chunk = AudioChunk(buffer: buffer)
        audioQueue.async { self.convert(chunk.buffer) }
    }

    // Supplying nil drains any resampler tail at end of input. The input block
    // supplies each buffer once, then reports noDataNow (not endOfStream).
    private func convert(_ buffer: AVAudioPCMBuffer?) {
        let capacity = AVAudioFrameCount(
            ceil(Double(buffer?.frameLength ?? 1024) * outputFormat.sampleRate / 16_000) + 64
        )
        var supplied = false
        while true {
            guard let output = AVAudioPCMBuffer(
                pcmFormat: outputFormat, frameCapacity: capacity
            ) else { return }
            var error: NSError?
            let status = converter.convert(to: output, error: &error) { _, status in
                if let buffer, !supplied {
                    supplied = true
                    status.pointee = .haveData
                    return buffer
                }
                status.pointee = buffer == nil ? .endOfStream : .noDataNow
                return nil
            }
            if let error {
                report("convert audio", error)
                return
            }
            if output.frameLength > 0 { input.yield(AnalyzerInput(buffer: output)) }
            if status != .haveData || output.frameLength == 0 { return }
        }
    }

    func stop() {
        let deadline = DispatchTime.now() + .milliseconds(1500)
        audioQueue.async {
            self.convert(nil)
            self.input.finish()
        }
        let analyzer = self.analyzer
        let resultsTask = self.resultsTask
        let done = DispatchSemaphore(value: 0)
        let finishingTask = Task.detached {
            defer { done.signal() }
            do {
                try await analyzer.finalizeAndFinishThroughEndOfInput()
            } catch {
                report("finalize", error)
            }
            await resultsTask?.value
        }
        let timedOut = done.wait(timeout: deadline) == .timedOut
        gate.disable()
        resultsTask?.cancel()
        self.resultsTask = nil
        if timedOut {
            finishingTask.cancel()
            // Do not extend the final-result deadline for an unresponsive service.
            Task.detached { await analyzer.cancelAndFinishNow() }
        }
    }
}

private final class StartResult: @unchecked Sendable {
    // Publication is synchronized by the semaphore in liveTranscriberStart.
    var session: LiveTranscriber?
}

@_cdecl("handy_live_transcriber_start")
public func liveTranscriberStart(
    _ callback: @escaping LiveTextCallback, _ context: UnsafeMutableRawPointer?
) -> UnsafeMutableRawPointer? {
    let gate = CallbackGate(callback, context)
    let result = StartResult()
    let ready = DispatchSemaphore(value: 0)
    Task.detached {
        result.session = await LiveTranscriber.start(gate: gate)
        ready.signal()
    }
    ready.wait()
    guard let session = result.session else {
        gate.disable()
        return nil
    }
    return Unmanaged.passRetained(session).toOpaque()
}

@_cdecl("handy_live_transcriber_push")
public func liveTranscriberPush(
    _ handle: UnsafeMutableRawPointer?, _ samples: UnsafePointer<Float>?,
    _ count: Int32, _ sampleRate: Int32
) {
    guard let handle, let samples, count > 0, sampleRate == 16_000 else { return }
    Unmanaged<LiveTranscriber>.fromOpaque(handle).takeUnretainedValue()
        .push(samples, count: Int(count))
}

@_cdecl("handy_live_transcriber_stop")
public func liveTranscriberStop(_ handle: UnsafeMutableRawPointer?) {
    guard let handle else { return }
    Unmanaged<LiveTranscriber>.fromOpaque(handle).takeRetainedValue().stop()
}
