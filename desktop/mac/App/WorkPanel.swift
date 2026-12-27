import Client
import SwiftUI

/// Where the user says what they want, at the bottom of the map, and over
/// that what the agent does and what came of it.
struct WorkPanel: View {
    let works: Works
    let discard: () -> Void
    /// Gives the keyboard back to the map.
    let leave: () -> Void
    @FocusState private var writing: Bool
    /// Whether all of the reply is shown, over the map.
    @State private var unfolded = false

    private var work: Work { works.shown }

    static let width: CGFloat = 700
    /// The room it takes when there is nothing to tell.
    static let height: CGFloat = 76
    /// The room it takes at most, unless all of an answer is unfolded.
    static let told: CGFloat = 200

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if work.phase != .none || work.problem != nil {
                VStack(alignment: .leading, spacing: 10) {
                    // The window and the list have what was asked first.
                    if work.phase != .none, work.asked != work.title { request }
                    if !work.said.isEmpty {
                        if work.phase == .waiting, !unfolded { folded } else { reply }
                    }
                    if let problem = work.problem {
                        Label(problem, systemImage: "exclamationmark.triangle")
                            .foregroundStyle(.primary)
                            .symbolRenderingMode(.multicolor)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    if work.phase == .working { progress }
                    if work.phase == .waiting {
                        if !works.shared.isEmpty { shared }
                        outcome
                    }
                }
                .padding(EdgeInsets(top: 14, leading: 16, bottom: 12, trailing: 12))
                Divider()
            }
            ask
        }
        .background(.regularMaterial, in: shape)
        .overlay(shape.strokeBorder(.separator))
        .shadow(color: .black.opacity(0.16), radius: 14, y: 5)
        .frame(maxWidth: Self.width)
        .padding(EdgeInsets(top: 0, leading: 16, bottom: 16, trailing: 16))
        .onChange(of: works.calls) { writing = true }
        .onChange(of: works.reading) { unfolded = false }
        .onChange(of: ObjectIdentifier(work)) { unfolded = false }
    }

    private var shape: some InsettableShape {
        RoundedRectangle(cornerRadius: 14, style: .continuous)
    }

    private var request: some View {
        Text(work.asked)
            .font(.headline)
            .lineLimit(1)
            .help(work.asked)
    }

    /// The end of what the agent says while it says it, and all of it after.
    private var reply: some View {
        ScrollView {
            Prose(text: work.said)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.trailing, 22)
        }
        .defaultScrollAnchor(work.phase == .working ? .bottom : .top)
        .scrollBounceBehavior(.basedOnSize)
        .frame(maxHeight: work.phase == .working ? 60 : 320)
        .fixedSize(horizontal: false, vertical: true)
        .overlay(alignment: .topTrailing) {
            if work.phase == .waiting {
                Button("Show Less", systemImage: "chevron.down") { unfolded = false }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.plain)
                    .foregroundStyle(.secondary)
                    .help("Show less of the answer")
            }
        }
    }

    /// The start of the reply, which leaves the room to the map or the file.
    private var folded: some View {
        Button {
            unfolded = true
        } label: {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(Prose.read(work.said.split(whereSeparator: \.isNewline).joined(separator: works.reading ? " " : "\n")))
                    .lineLimit(works.reading ? 1 : 3)
                    .lineSpacing(2)
                    .multilineTextAlignment(.leading)
                Spacer(minLength: 0)
                Image(systemName: "chevron.up").foregroundStyle(.secondary)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help("Show all of the answer")
    }

    private var progress: some View {
        HStack(spacing: 8) {
            ProgressView().controlSize(.small)
            VStack(alignment: .leading, spacing: 1) {
                Text(work.now).lineLimit(1).truncationMode(.middle)
                if !work.printed.isEmpty {
                    Text(work.printed)
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }
            Spacer(minLength: 12)
            TimelineView(.periodic(from: work.since, by: 1)) { time in
                let seconds = Int(time.date.timeIntervalSince(work.since))
                if seconds >= 3 {
                    Text(Duration.seconds(seconds).formatted(.time(pattern: .minuteSecond)))
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                }
            }
            Button("Stop", action: works.stop)
                .help("Stop. What is done so far stays (⌘.)")
        }
        .accessibilityElement(children: .contain)
    }

    /// Which files another work has changed too.
    private var shared: some View {
        let files = works.shared.keys.sorted()
        let others = Set(works.shared.values.joined()).sorted().map {
            $0.count > 40 ? $0.prefix(39) + "…" : $0
        }
        let what = files.count == 1 ? files[0] : "\(files.count) files"
        return Label(
            "\(what) also changed in “\(others.formatted(.list(type: .and)))”",
            systemImage: "square.dashed"
        )
        .font(.callout)
        .foregroundStyle(.secondary)
        .lineLimit(1)
        .truncationMode(.tail)
        .help(files.joined(separator: "\n"))
    }

    private var outcome: some View {
        HStack(spacing: 8) {
            summary
            Spacer(minLength: 12)
            if work.changed.files == 0 {
                Button("Done") { works.discard(work) }
            } else {
                Button("Discard", action: discard)
                    .help("Leave your project as it is")
                Button("Keep", action: works.keep)
                    .buttonStyle(.borderedProminent)
                    .help("Put the changes in your project (⌘S)")
            }
        }
    }

    private var summary: Text {
        let (files, change) = work.changed
        let start = Text(work.stopped ? "Stopped. " : "")
        if files == 0 { return start + Text("No files changed") }
        return start + Text("\(files) \(files == 1 ? "file" : "files") changed")
            + Text("  +\(change.added)  −\(change.removed)").foregroundStyle(.secondary)
    }

    private var ask: some View {
        HStack(alignment: .bottom, spacing: 10) {
            VStack(alignment: .leading, spacing: 6) {
                if let about = works.about {
                    Label(about, systemImage: "scope")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.head)
                }
                TextField(prompt, text: Bindable(work).draft, axis: .vertical)
                    .textFieldStyle(.plain)
                    .font(.system(size: 15))
                    .lineLimit(1...12)
                    .focused($writing)
                    .onSubmit(works.ask)
                    .onKeyPress(keys: [.return], phases: .down) { key in
                        guard key.modifiers.contains(.shift) else { return .ignored }
                        NSApp.sendAction(
                            #selector(NSResponder.insertNewlineIgnoringFieldEditor(_:)), to: nil,
                            from: nil)
                        return .handled
                    }
                    .onExitCommand(perform: leave)
                    .onChange(of: work.draft) { works.prepare() }
            }
            .frame(minHeight: 28)
            Button(action: works.ask) {
                Image(systemName: "arrow.up.circle.fill")
                    .resizable()
                    .frame(width: 26, height: 26)
            }
            .buttonStyle(.plain)
            .foregroundStyle(work.canAsk ? Color.accentColor : Color.secondary.opacity(0.5))
            .disabled(!work.canAsk)
            .accessibilityLabel("Send")
        }
        .padding(EdgeInsets(top: 12, leading: 16, bottom: 12, trailing: 12))
        .contentShape(Rectangle())
        .onTapGesture { writing = true }
    }

    private var prompt: String {
        switch work.phase {
        case .none: "What do you want to change or know?"
        case .working: "Write what comes next"
        case .waiting: "Ask for more"
        }
    }
}

/// Text as the agent writes it: Markdown, a line at a time.
private struct Prose: View {
    let text: String

    static func read(_ text: String) -> AttributedString {
        let whole = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let options = AttributedString.MarkdownParsingOptions(
            interpretedSyntax: .inlineOnlyPreservingWhitespace)
        return (try? AttributedString(markdown: whole, options: options)) ?? AttributedString(whole)
    }

    var body: some View {
        Text(Self.read(text))
            .textSelection(.enabled)
            .lineSpacing(2)
    }
}
