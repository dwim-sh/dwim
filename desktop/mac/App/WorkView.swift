import Client
import Code
import Map
import SwiftUI
import Theme

private struct CanvasView: NSViewRepresentable {
    let map: MapView

    func makeNSView(context: Context) -> MapView { map }
    func updateNSView(_ view: MapView, context: Context) {}
}

/// A work, over all of the window: a single page of what was asked, what
/// the program it is about prints and what the agent said and did. A file
/// that changed is read in place of the page, so that only one thing
/// scrolls at a time. Before anything is asked, it is only where to begin.
struct WorkView: View {
    let works: Works
    let card: CodeCard
    let map: MapView
    let leave: () -> Void
    /// Whether the steps are shown once they are over.
    @State private var unfolded = false
    @Environment(\.theme) private var theme
    @Environment(\.accessibilityReduceMotion) private var still

    private var work: Work { works.shown }
    private var isWorking: Bool { work.phase.isWorking }

    var body: some View {
        ZStack {
            CanvasView(map: map)
                .ignoresSafeArea()
                .opacity(works.mapped ? 1 : 0)
                .allowsHitTesting(works.mapped)
                .accessibilityHidden(!works.mapped)
            requestView
        }
    }

    private var requestView: some View {
        VStack(alignment: .leading, spacing: 0) {
            if work.phase == .blank {
                Spacer(minLength: 0).frame(maxHeight: works.mapped ? .infinity : StartPage.top)
                if !works.mapped {
                    if let overview = work.overview {
                        StartHeading(title: overview.name, detail: overview.summary)
                    }
                    trouble.padding(.bottom, 12)
                }
            } else {
                VStack(spacing: 0) {
                    reading
                    bar.padding(.vertical, 12)
                }
                .opacity(works.mapped ? 0 : 1)
                .allowsHitTesting(!works.mapped)
                .accessibilityHidden(works.mapped)
            }
            AskBox(works: works, leave: leave)
                .onGeometryChange(for: CGFloat.self) {
                    $0.size.height
                } action: { height in
                    map.contentCovered = height + WritingSurface.bottom
                }
                .frame(maxWidth: .infinity)
                .layoutPriority(1)
            if work.phase == .blank && !works.mapped {
                if let overview = work.overview {
                    ProjectStart(overview: overview, works: works).padding(.top, 20)
                }
                Spacer(minLength: 0)
            }
        }
        .frame(maxWidth: work.phase == .blank ? StartPage.width : 860)
        .padding(WritingSurface.pageInsets)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .onChange(of: ObjectIdentifier(work)) { unfolded = false }
        .onChange(of: isWorking) { unfolded = false }
    }

    private var reading: some View {
        ZStack {
            // The page stays under the file, where it was.
            page
                .blur(radius: work.reading == nil || still ? 0 : 6)
                .opacity(work.reading == nil ? 1 : 0)
                .allowsHitTesting(work.reading == nil)
                .accessibilityHidden(work.reading != nil)
            if let file = work.reading {
                reader(file).transition(.opacity)
            }
        }
        .animation(.easeOut(duration: 0.18), value: work.reading)
    }

    // MARK: The page

    /// Stays at its end while the agent works, and starts from the top once
    /// it is done.
    private var page: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                if !work.asked.isEmpty { request }
                if !isWorking, !work.blocks.isEmpty { Prose(content: .blocks(work.blocks)) }
                if let result = work.result, !isWorking || result.wanted {
                    program(result)
                }
                if isWorking {
                    VStack(alignment: .leading, spacing: 12) {
                        steps
                        if work.lastSaid {
                            StepRow(text: work.saying, blocks: work.blocks, ok: nil, current: true)
                        }
                        live
                    }
                } else {
                    trouble
                    if !work.steps.isEmpty { done }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .defaultScrollAnchor(isWorking ? .bottom : .top, for: .initialOffset)
        .defaultScrollAnchor(isWorking ? .bottom : .top, for: .sizeChanges)
        .scrollBounceBehavior(.basedOnSize)
        .id(Shown(work: ObjectIdentifier(work), working: isWorking))
    }

    private struct Shown: Hashable {
        let work: ObjectIdentifier
        let working: Bool
    }

    private var request: some View {
        Prose(content: .asked(work.asked), most: 6)
    }

    @ViewBuilder private var trouble: some View {
        if let problem = work.problem {
            Label(problem, systemImage: "exclamationmark.triangle")
                .symbolRenderingMode(.multicolor)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    // MARK: A program

    /// The command, what it prints, and whether that is what it should.
    private func program(_ result: Client.Result) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                Text(result.command)
                    .font(.system(size: 13, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .help(result.command)
                if result.running {
                    ProgressView().controlSize(.mini)
                } else if !isWorking {
                    Button("Run Again", systemImage: "arrow.clockwise") { works.runAgain() }
                        .labelStyle(.iconOnly)
                        .buttonStyle(.plain)
                        .foregroundStyle(.secondary)
                        .help("Run it again")
                        .disabled(work.isEdited)
                }
                Spacer(minLength: 12)
                if !isWorking, !work.isEdited, !result.running {
                    Text(words(for: result))
                        .font(.system(size: 12))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .layoutPriority(1)
                }
            }
            .frame(height: 18)
            ResultView(work: work, works: works)
            if let problem = result.problem {
                Label(problem, systemImage: "exclamationmark.triangle")
                    .symbolRenderingMode(.multicolor)
            }
        }
    }

    private func words(for result: Client.Result) -> String {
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

    // MARK: Steps

    /// All that the agent has said and done since it was asked, in one size
    /// and to stay there. Only the line after them changes.
    private var steps: some View {
        ForEach(Array(work.steps.enumerated()), id: \.offset) { at, step in
            StepRow(
                text: step.text, blocks: work.prose[at] ?? [], ok: step.ok,
                current: isWorking && !work.lastSaid && at == work.steps.count - 1)
        }
    }

    /// What goes on right now, in one line.
    private var live: some View {
        HStack(spacing: 8) {
            ProgressView().controlSize(.mini).frame(width: StepRow.gutter)
            Text(work.meanwhile).lineLimit(1).truncationMode(.tail)
        }
        .font(.system(size: 13))
        .foregroundStyle(theme.tint(.quiet))
        .frame(height: 20)
    }

    /// What the agent did, once it is over: there to be opened.
    private var done: some View {
        VStack(alignment: .leading, spacing: 12) {
            Button {
                unfolded.toggle()
            } label: {
                Label(
                    work.steps.count == 1 ? "1 step" : "\(work.steps.count) steps",
                    systemImage: unfolded ? "chevron.down" : "chevron.right")
            }
            .buttonStyle(.plain)
            .foregroundStyle(.secondary)
            if unfolded { steps }
        }
    }

    // MARK: A file

    /// What is in a changed file, and the way back.
    private func reader(_ file: String) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Button("Back", systemImage: "chevron.left") { work.reading = nil }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
                .keyboardShortcut(.cancelAction)
                .help("Back to the request (Esc)")
            CodeView(card: card, file: file, revision: work.revision)
        }
    }

    // MARK: The bar

    /// What changed, to be read, and what can be done. It is always in the
    /// same place.
    private var bar: some View {
        HStack(spacing: 8) {
            changed
            Spacer(minLength: 12)
            actions
        }
        .frame(minHeight: 28)
    }

    @ViewBuilder private var changed: some View {
        let files = work.files
        HStack(spacing: 10) {
            if files.isEmpty {
                Text(
                    isWorking
                        ? "No files changed yet" : work.phase.wasStopped ? "Stopped" : "No files changed"
                )
                .foregroundStyle(.secondary)
            } else if files.count == 1 {
                Button {
                    work.reading = work.reading == nil ? files[0].path : nil
                } label: {
                    label(files[0].path, files[0].change)
                }
                .help("Read what changed")
            } else {
                Menu {
                    ForEach(files, id: \.path) { file in
                        Button("\(file.path)   +\(file.change.added) −\(file.change.removed)") {
                            work.reading = file.path
                        }
                    }
                } label: {
                    HStack(spacing: 6) {
                        label("\(files.count) files", work.changed.change)
                        Image(systemName: "chevron.down").font(.system(size: 9, weight: .semibold))
                    }
                }
                .menuStyle(.button)
                .fixedSize()
                .help("Read what changed")
            }
            if !works.shared.isEmpty {
                let others = Set(works.shared.values.joined()).sorted()
                Text(
                    others.count == 1
                        ? "Also changed in another request"
                        : "Also changed in \(others.count) other requests"
                )
                .font(.system(size: 12))
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .help((others + works.shared.keys.sorted()).joined(separator: "\n"))
            }
        }
    }

    private func label(_ name: String, _ change: Change) -> some View {
        Text(
            "\(name)  \(Text("+\(change.added)").foregroundStyle(theme.tint(.added))) \(Text("−\(change.removed)").foregroundStyle(theme.tint(.removed)))"
        )
        .lineLimit(1)
        .truncationMode(.middle)
    }

    /// What can be done with it, once it is for the user to go on.
    @ViewBuilder private var actions: some View {
        if work.phase.isWaiting {
            if work.isEdited {
                Button("Undo Edits") { work.edited = nil }
                Button("Make It Print This", action: works.want)
                    .buttonStyle(ThemedButton(main: true))
                    .help("Have the agent change the code until it does (⌘↩)")
            } else {
                if let result = work.result, result.wanted, result.off > 0, !work.again {
                    Button("Edit Again") { work.again = true }
                }
                if !work.files.isEmpty, !work.landed {
                    Text("Not in your project")
                        .foregroundStyle(.secondary)
                        .help("Changes go in once the agent is done with what you asked.")
                }
            }
        }
    }
}

/// Something the agent said or did, as it was written, and how it came out.
private struct StepRow: View {
    let text: String
    let blocks: [Block]
    let ok: Bool?
    /// Whether the agent is still at it.
    let current: Bool
    static let gutter: CGFloat = 16
    @Environment(\.theme) private var theme

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            mark.frame(width: Self.gutter, height: 20)
            Prose(content: blocks.count > 1 ? .blocks(blocks) : .line(text))
        }
        .opacity(current ? 1 : 0.75)
        .accessibilityElement(children: .combine)
    }

    @ViewBuilder private var mark: some View {
        switch ok {
        case true?:
            Image(systemName: "checkmark").foregroundStyle(theme.tint(.added))
                .accessibilityLabel("Worked")
        case false?:
            Image(systemName: "xmark").foregroundStyle(theme.tint(.removed))
                .accessibilityLabel("Failed")
        case nil:
            Image(systemName: "circle.fill").font(.system(size: 5))
                .foregroundStyle(theme.tint(current ? .selected : .quiet))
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
