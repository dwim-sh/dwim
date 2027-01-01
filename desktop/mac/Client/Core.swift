import AppKit
import Theme

/// The core, a program of its own beside the app's, which is asked for
/// everything but drawing.
public struct Core: Sendable {
    let program: URL

    /// The core that comes with the app.
    public init() {
        program =
            Bundle.main.url(forAuxiliaryExecutable: "dwim-desktop")
            ?? URL(filePath: CommandLine.arguments[0]).deletingLastPathComponent()
            .appending(path: "dwim-desktop")
    }

    /// Runs one setup request. Keep keys out of process arguments and
    /// read progress while the model is still downloading.
    public func setup(_ data: Data, progress: @Sendable (Data) async -> Void) async throws -> Data {
        let process = Process()
        let input = Pipe()
        let output = Pipe()
        process.executableURL = program
        process.arguments = ["setup"]
        process.standardInput = input
        process.standardOutput = output
        try process.run()
        return try await withTaskCancellationHandler {
            try input.fileHandleForWriting.write(contentsOf: data)
            try input.fileHandleForWriting.close()
            var last: Data?
            for try await line in output.fileHandleForReading.bytes.lines {
                last = Data(line.utf8)
                if let last { await progress(last) }
            }
            try Task.checkCancellation()
            guard let last else { throw CocoaError(.fileReadUnknown) }
            return last
        } onCancel: {
            if process.isRunning { process.terminate() }
        }
    }

    /// The colour themes to choose from, the system's first.
    public func themes() async -> [Theme] {
        let program = program
        let said = await Task.detached {
            let process = Process()
            let output = Pipe()
            process.executableURL = program
            process.arguments = ["themes"]
            process.standardOutput = output
            guard (try? process.run()) != nil else { return Data() }
            return (try? output.fileHandleForReading.readToEnd()) ?? Data()
        }.value
        guard case .themes(let themes)? = Message(line: said) else { return [.system] }
        return [.system] + themes
    }
}

/// A core that answers for one project for as long as this is held.
@MainActor
public final class Connection {
    private let process = Process()
    private let input = Pipe()
    /// What the core says, in order. It ends when the core does.
    public let messages: AsyncStream<Message>

    public init(_ core: Core) {
        let output = Pipe()
        process.executableURL = core.program
        process.arguments = ["serve"]
        process.standardInput = input
        process.standardOutput = output
        // Writing to a core that is gone is an error, not the app's end.
        _ = fcntl(input.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
        let started = (try? process.run()) != nil
        let reading = output.fileHandleForReading
        messages = AsyncStream { more in
            guard started else {
                more.finish()
                return
            }
            // Read away from the main thread: a map is a long line.
            Thread.detachNewThread {
                var rest = Data()
                while true {
                    let piece = reading.availableData
                    if piece.isEmpty { break }
                    rest.append(piece)
                    guard piece.contains(10) else { continue }
                    var lines = rest.split(separator: 10, omittingEmptySubsequences: false)
                    rest = Data(lines.removeLast())
                    for line in lines {
                        if let message = Message(line: Data(line)) { more.yield(message) }
                    }
                }
                more.finish()
            }
        }
    }

    /// Asks the core for something. What comes of it is in the messages.
    public func send(_ request: Request) {
        guard var line = try? JSONEncoder().encode(request) else { return }
        line.append(10)
        try? input.fileHandleForWriting.write(contentsOf: line)
    }

    /// Hangs up. The core stops the agent and ends; what the agent did is
    /// still there the next time.
    public func close() {
        try? input.fileHandleForWriting.close()
    }
}
