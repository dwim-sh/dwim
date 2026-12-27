import Client
import Code
import SwiftUI

/// A work, over all of the window: what the agent has done in a line each,
/// what it does now in large, and the code it changes under that. Before
/// anything is asked, it is only where to ask.
struct WorkView: View {
    let works: Works
    let card: CodeCard
    let discard: () -> Void
    let leave: () -> Void
    /// Whether all of the steps are shown.
    @State private var unfolded = false

    private var work: Work { works.shown }
    /// How many of the steps before this one are shown.
    private static let few = 3

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if work.phase == .none {
                Spacer()
                trouble.padding(.bottom, 12)
            } else {
                told
            }
            AskBox(works: works, leave: leave)
            if work.phase == .none { Spacer() }
        }
        .frame(maxWidth: work.phase == .none ? 640 : 860)
        .padding(EdgeInsets(top: 20, leading: 28, bottom: 20, trailing: 28))
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(nsColor: .windowBackgroundColor).ignoresSafeArea())
        .onChange(of: ObjectIdentifier(work)) { unfolded = false }
        .onChange(of: work.phase) { unfolded = false }
    }

    @ViewBuilder private var told: some View {
        Text(work.asked)
            .font(.callout)
            .foregroundStyle(.secondary)
            .lineLimit(2)
            .fixedSize(horizontal: false, vertical: true)
            .help(work.asked)
            .padding(.bottom, 20)
        if work.phase == .working {
            steps(Array(work.steps.dropLast(work.lastSaid ? 0 : 1)))
            now.padding(.vertical, 14)
        } else {
            if !work.steps.isEmpty { done }
            if !work.said.isEmpty { answer }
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
                    Text(Prose.read(step.text))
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
        let words = work.lastSaid ? work.said : work.steps.last?.text ?? ""
        return VStack(alignment: .leading, spacing: 10) {
            Text(Prose.read(words.isEmpty ? work.now : words))
                .font(.system(size: words.count > 180 ? 16 : 25, weight: .semibold))
                .lineLimit(words.count > 180 ? 12 : 4)
                .truncationMode(.head)
                .fixedSize(horizontal: false, vertical: true)
                .contentTransition(.opacity)
                .animation(.easeOut(duration: 0.2), value: work.steps.count)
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
        ScrollView {
            Prose(text: work.said)
                .font(.system(size: 16))
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .scrollBounceBehavior(.basedOnSize)
        .frame(maxHeight: work.file == nil ? .infinity : 170)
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
                    .buttonStyle(.borderedProminent)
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
