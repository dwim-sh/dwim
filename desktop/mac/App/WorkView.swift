import Client
import Code
import SwiftUI
import Theme

/// A work, over all of the window. If it is about a program, that is what
/// the program prints, for the user to change. Else, and behind that, it is
/// what the agent has done in a line each, what it does now in large, and
/// the code it changes under that. Before anything is asked, it is only
/// where to begin.
struct WorkView: View {
    let works: Works
    let card: CodeCard
    let appearance: Appearance
    let discard: () -> Void
    let leave: () -> Void
    /// Whether all of the steps are shown.
    @State private var unfolded = false

    /// Whether to show how the agent does it, in place of the result.
    @State private var how = false
    @State private var previewing = false
    @State private var details = false
    /// The colours change with the Mac's appearance.
    @Environment(\.colorScheme) private var scheme

    private var work: Work { works.shown }
    private var theme: Theme { appearance.current }
    /// How many of the steps before this one are shown.
    private static let few = 3

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if let report = work.report, !how, work.phase != .none {
                example(report).padding(.bottom, 18)
            }
            if work.phase == .none {
                Spacer()
                if let kept = works.reportKept {
                    finished(kept: kept).padding(.bottom, 22)
                }
                trouble.padding(.bottom, 12)
            } else if let result = work.result, !how {
                heading(result).padding(.bottom, 12)
                ResultView(work: work, works: works).layoutPriority(1)
                state(of: result).padding(.vertical, 14)
                Spacer(minLength: 0)
            } else {
                told
            }
            AskBox(works: works, leave: leave)
            if work.phase == .none { Spacer() }
        }
        .frame(maxWidth: work.phase == .none ? 640 : 860)
        .padding(EdgeInsets(top: 20, leading: 28, bottom: 20, trailing: 28))
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .foregroundStyle(
            Color(nsColor: theme.color(.text)), Color(nsColor: theme.color(.quiet)),
            Color(nsColor: theme.color(.quiet)).opacity(0.7)
        )
        .background(Color(nsColor: page).ignoresSafeArea())
        .environment(\.theme, theme)
        .buttonStyle(ThemedButton(theme: theme))
        .onChange(of: ObjectIdentifier(work)) {
            (unfolded, how, previewing, details) = (false, false, false, false)
        }
        .onChange(of: work.phase) { unfolded = false }
    }

    /// The system's own window colour, unless the theme has one.
    private var page: NSColor {
        theme == .system ? .windowBackgroundColor : theme.color(.background)
    }

    // MARK: A program

    private func finished(kept: Bool) -> some View {
        VStack(spacing: 10) {
            Image(systemName: kept ? "checkmark.circle.fill" : "arrow.uturn.backward.circle")
                .font(.system(size: 32)).foregroundStyle(kept ? Color.green : Color.secondary)
            Text(kept ? "Saved to Ridgeline Supply" : "The original orders are unchanged")
                .font(.title2.weight(.semibold))
            HStack {
                Button("Back to Welcome", systemImage: "house") {
                    NSApp.sendAction(#selector(AppDelegate.showWelcome(_:)), to: nil, from: nil)
                }
                if kept, let folder = works.exampleFolder {
                    Button("Show in Finder", systemImage: "folder") {
                        NSWorkspace.shared.open(folder)
                    }
                }
            }
        }
        .frame(maxWidth: .infinity)
    }

    private func example(_ report: SalesReport) -> some View {
        let result = work.result
        let matches = result?.command == "sh report.sh" && result?.ok == true
            && result?.printed == report.output
        let waiting = work.phase == .working || result?.running == true
        return HStack(spacing: 12) {
            Landscape(time: .evening)
                .frame(width: 100, height: 62).clipShape(.rect(cornerRadius: 10))
            VStack(alignment: .leading, spacing: 4) {
                Text(report.title).font(.title3.weight(.semibold)).lineLimit(1)
                if waiting {
                    Text("Expected total: $\(report.revenue) · Working in a copy").foregroundStyle(.secondary)
                } else if work.isEdited {
                    Text("Make It Print This asks Dwim to update the code again.").foregroundStyle(.secondary)
                } else if matches {
                    Label("All totals match the preview. Keep saves the script.", systemImage: "checkmark.circle.fill")
                        .foregroundStyle(.green)
                } else if result?.wanted == true {
                    Text("Original preview · Your latest edits are below.").foregroundStyle(.secondary)
                } else if result?.command == "sh report.sh" {
                    Text("The output differs. Open Preview to compare.").foregroundStyle(.secondary)
                } else {
                    Text("Ask Dwim to show “sh report.sh” to check the totals.").foregroundStyle(.secondary)
                }
            }
            Spacer()
            Button("Preview", systemImage: "chart.bar") { previewing.toggle() }
                .popover(isPresented: $previewing) {
                    VStack(alignment: .leading, spacing: 16) {
                        Text(report.title).font(.headline)
                        ReportBars(report: report, highlighted: .constant(nil))
                        Divider()
                        Text("Total: $\(report.revenue)").font(.headline)
                        if !waiting, result?.command == "sh report.sh", result?.printed != report.output,
                            !work.isEdited
                        {
                            Button("Use Preview as Expected Output") {
                                previewing = false
                                if !work.canEdit { work.again = true }
                                work.edited = report.output
                            }
                            .help("Review the proposed lines before asking Dwim to fix the script.")
                        }
                    }
                    .padding(20).frame(width: 280)
                }
        }
    }

    private func heading(_ result: Client.Result) -> some View {
        HStack(spacing: 10) {
            Text(result.command)
                .font(.system(size: 13, design: .monospaced))
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
                .help(result.command)
            if result.running {
                ProgressView().controlSize(.mini)
            } else if work.phase != .working {
                Button("Run Again", systemImage: "arrow.clockwise") { works.runAgain() }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.plain)
                    .foregroundStyle(.secondary)
                    .help("Run it again")
                    .disabled(work.isEdited)
            }
            Spacer(minLength: 12)
            if !work.steps.isEmpty {
                Button("Show How") { how = true }
                    .help("What the agent did, and the code it changed")
            }
        }
        .frame(height: 24)
    }

    /// Whether it prints what it should, and what can be done about that.
    @ViewBuilder private func state(of result: Client.Result) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            trouble
            if let problem = result.problem {
                Label(problem, systemImage: "exclamationmark.triangle")
                    .symbolRenderingMode(.multicolor)
            }
            if work.phase == .waiting, !work.blocks.isEmpty, !work.isEdited {
                if work.report != nil && work.asked == work.report?.request {
                    DisclosureGroup("Agent notes", isExpanded: $details) {
                        Prose(blocks: work.blocks).frame(maxHeight: 160)
                    }
                } else {
                    Prose(blocks: work.blocks).frame(maxHeight: 200)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            HStack(spacing: 8) {
                if work.phase == .working {
                    ProgressView().controlSize(.small)
                    Text(Prose.line(sentence, theme)).font(.system(size: 15)).lineLimit(2)
                } else {
                    Text(words(for: result)).foregroundStyle(.secondary)
                }
                Spacer(minLength: 12)
                actions(for: result)
            }
            .frame(minHeight: 24)
        }
    }

    @ViewBuilder private func actions(for result: Client.Result) -> some View {
        if work.phase == .working {
            Button("Stop", action: works.stop)
        } else if work.isEdited {
            Button("Undo Edits") { work.edited = nil }
            Button("Make It Print This", action: works.want)
                .buttonStyle(ThemedButton(theme: theme, main: true))
                .help("Have the agent change the code until it does (⌘↩)")
        } else {
            if result.wanted, result.off > 0, !work.again {
                Button("Edit Again") { work.again = true }
            }
            if work.changed.files > 0 {
                Button("Discard", action: discard).help("Leave your project as it is")
                Button("Keep", action: works.keep)
                    .buttonStyle(ThemedButton(theme: theme, main: true))
                    .help("Put the changes in your project (⌘S)")
            } else {
                Button("Done") { works.discard(work) }
            }
        }
    }

    private func words(for result: Client.Result) -> String {
        if work.isEdited { return "" }
        if result.running { return "Running" }
        guard result.wanted, !work.again else {
            return result.rows.isEmpty
                ? "It prints nothing. Write what it should."
                : "Change any line to what it should print."
        }
        let off = result.off == 1 ? "1 line is not right yet." : "\(result.off) lines are not right yet."
        let others =
            result.others == 1
            ? " 1 other line changed with it." : " \(result.others) other lines changed with it."
        return (result.off == 0 ? "It prints this now." : off) + (result.others > 0 ? others : "")
    }

    /// What the agent does now, in its own words if it has said it.
    private var sentence: String {
        if work.lastSaid, !work.saying.isEmpty { return work.saying }
        return work.steps.last?.text ?? work.now
    }

    // MARK: What was asked

    @ViewBuilder private var told: some View {
        if work.result != nil {
            Button("Back to the Result", systemImage: "chevron.left") { how = false }
                .padding(.bottom, 14)
        }
        if !work.asked.isEmpty && (how || work.asked != work.report?.request) { request }
        if work.phase == .working {
            steps(Array(work.steps.dropLast(work.lastSaid ? 0 : 1)))
            now.padding(.vertical, 14)
        } else {
            if !work.steps.isEmpty { done }
            if !work.blocks.isEmpty { answer }
        }
        trouble.padding(.top, 8)
        if let file = work.file {
            files
            CodeView(card: card, file: file, revision: work.revision)
                .frame(minHeight: 120, maxHeight: .infinity)
                .id(ObjectIdentifier(work))
                .layoutPriority(1)
        } else {
            Spacer(minLength: 0)
        }
        outcome.padding(.vertical, 14)
    }

    private var request: some View {
        Text(work.asked)
            .font(.callout)
            .foregroundStyle(.secondary)
            .lineLimit(2)
            .fixedSize(horizontal: false, vertical: true)
            .help(work.asked)
            .padding(.bottom, 20)
    }

    // MARK: Steps

    /// The steps that are over, or the last few of them.
    @ViewBuilder private func steps(_ all: [Taken]) -> some View {
        let shown = unfolded ? all : Array(all.suffix(Self.few))
        VStack(alignment: .leading, spacing: 9) {
            if all.count > Self.few {
                Button(unfolded ? "Show fewer" : "\(all.count - Self.few) earlier") {
                    unfolded.toggle()
                }
                .buttonStyle(.plain)
                .foregroundStyle(.tertiary)
                .padding(.leading, 24)
            }
            if unfolded {
                ScrollView { list(shown) }.defaultScrollAnchor(.bottom)
            } else {
                list(shown)
            }
        }
    }

    private func list(_ steps: [Taken]) -> some View {
        VStack(alignment: .leading, spacing: 9) {
            ForEach(Array(steps.enumerated()), id: \.offset) { _, step in
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Mark(ok: step.ok).frame(width: 16)
                    Text(Prose.line(step.text, theme))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .help(step.text)
                }
                .accessibilityElement(children: .combine)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    /// What the agent does now: its own sentence, and one quiet line of
    /// what goes on meanwhile.
    private var now: some View {
        VStack(alignment: .leading, spacing: 10) {
            if work.lastSaid, sentence.count > 180 {
                Prose(blocks: work.blocks, following: true)
            } else {
                Text(Prose.line(sentence, theme))
                    .font(.system(size: 25, weight: .semibold))
                    .lineLimit(4)
                    .fixedSize(horizontal: false, vertical: true)
            }
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                if !work.lastSaid, work.steps.last?.ok == false {
                    Mark(ok: false)
                    Text("Didn’t work").foregroundStyle(.red)
                } else {
                    ProgressView().controlSize(.mini)
                }
                Text(meanwhile)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.tail)
            }
            .frame(height: 18)
        }
    }

    private var meanwhile: String {
        if !work.printed.isEmpty { return work.printed }
        return work.thought.isEmpty ? work.now : work.thought
    }

    /// What the agent did, once it is over: there to be opened.
    private var done: some View {
        VStack(alignment: .leading, spacing: 9) {
            Button {
                unfolded.toggle()
            } label: {
                Label(
                    work.steps.count == 1 ? "1 step" : "\(work.steps.count) steps",
                    systemImage: unfolded ? "chevron.down" : "chevron.right")
            }
            .buttonStyle(.plain)
            .foregroundStyle(.secondary)
            if unfolded {
                ScrollView { list(work.steps) }
                    .scrollBounceBehavior(.basedOnSize)
                    .frame(maxHeight: 200)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.bottom, 14)
    }

    // MARK: What came of it

    private var answer: some View {
        Prose(blocks: work.blocks)
            .frame(maxHeight: work.file == nil ? .infinity : 240, alignment: .top)
            .fixedSize(horizontal: false, vertical: work.file != nil)
            .layoutPriority(work.file == nil ? 1 : 0)
            .padding(.bottom, 14)
    }

    @ViewBuilder private var trouble: some View {
        if let problem = work.problem {
            Label(problem, systemImage: "exclamationmark.triangle")
                .symbolRenderingMode(.multicolor)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    /// The other files that changed, to go to, if there is more than one.
    @ViewBuilder private var files: some View {
        let paths = work.changes.keys.sorted()
        if paths.count > 1 {
            Picker("File", selection: Binding(get: { work.file ?? "" }, set: { work.chosen = $0 })) {
                ForEach(paths, id: \.self) { Text($0).tag($0) }
            }
            .labelsHidden()
            .fixedSize()
            .padding(.bottom, 8)
        }
    }

    private var outcome: some View {
        HStack(spacing: 8) {
            summary
            Spacer(minLength: 12)
            if work.phase == .working {
                Button("Stop", action: works.stop)
                    .help("Stop. What is done so far stays (⌘.)")
            } else if work.changed.files == 0 {
                Button("Done") { works.discard(work) }
            } else {
                Button("Discard", action: discard)
                    .help("Leave your project as it is")
                Button("Keep", action: works.keep)
                    .buttonStyle(ThemedButton(theme: theme, main: true))
                    .help("Put the changes in your project (⌘S)")
            }
        }
    }

    private var summary: some View {
        let (files, change) = work.changed
        let start = work.stopped ? "Stopped. " : ""
        let words = files == 1 ? "1 file changed" : "\(files) files changed"
        let shared = works.shared
        return VStack(alignment: .leading, spacing: 2) {
            if files == 0 {
                Text(start + (work.phase == .working ? "No files changed yet" : "No files changed"))
            } else {
                // The code has the numbers of a single file over it.
                Text(start + words + (files == 1 ? "" : "  +\(change.added)  −\(change.removed)"))
            }
            if !shared.isEmpty {
                let others = Set(shared.values.joined()).sorted().formatted(.list(type: .and))
                Text("Also changed in “\(others)”")
                    .lineLimit(1)
                    .help(shared.keys.sorted().joined(separator: "\n"))
            }
        }
        .foregroundStyle(.secondary)
    }
}

/// How a step came out: as it should, not so, or that there is nothing to
/// say of it.
private struct Mark: View {
    let ok: Bool?

    var body: some View {
        switch ok {
        case true?:
            Image(systemName: "checkmark").foregroundStyle(.green).accessibilityLabel("Worked")
        case false?:
            Image(systemName: "xmark").foregroundStyle(.red).accessibilityLabel("Failed")
        case nil:
            Image(systemName: "circle.fill").font(.system(size: 5)).foregroundStyle(.tertiary)
                .accessibilityHidden(true)
        }
    }
}

/// What is in a changed file, which is read again as it changes.
private struct CodeView: NSViewRepresentable {
    let card: CodeCard
    let file: String
    let revision: Int

    final class Seen {
        var file = ""
        var revision = -1
    }

    func makeCoordinator() -> Seen { Seen() }
    func makeNSView(context: Context) -> CodeCard { card }

    func updateNSView(_ card: CodeCard, context: Context) {
        let seen = context.coordinator
        guard seen.file != file || seen.revision != revision else { return }
        (seen.file, seen.revision) = (file, revision)
        card.open(file)
    }

    static func dismantleNSView(_ card: CodeCard, coordinator: Seen) {}
}
