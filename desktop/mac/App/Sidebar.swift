import Client
import Observation
import SwiftUI

/// What tells a project from the others on screen.
@MainActor @Observable
final class ProjectLook {
    var name = ""
    /// Its place in `Projects.colors`.
    var color = 0
    var folder: URL?

    func choose(_ color: Int) {
        self.color = color
        if let folder { Projects.setColor(color, of: folder) }
    }
}

/// The project and the works in it, to choose which is shown.
struct Sidebar: View {
    let look: ProjectLook
    @Bindable var works: Works
    let discard: (Work) -> Void
    @State private var renaming: ObjectIdentifier?
    @State private var title = ""
    @FocusState private var typing: Bool

    var body: some View {
        List(selection: chosen) {
            Label {
                Text(look.name).fontWeight(.semibold)
            } icon: {
                Image(systemName: "square.fill").foregroundStyle(look.tint)
            }
            .tag(ObjectIdentifier(works.next))
            .contextMenu { colors }
            ForEach(works.all) { work in
                row(work)
                    .tag(ObjectIdentifier(work))
                    .contextMenu {
                        Button("Rename") { rename(work) }
                        if work.phase == .waiting {
                            Divider()
                            Button("Discard…", role: .destructive) { discard(work) }
                        }
                    }
            }
        }
        .listStyle(.sidebar)
        .animation(.default, value: works.all.map(\.id))
    }

    private var chosen: Binding<ObjectIdentifier?> {
        Binding(
            get: { ObjectIdentifier(works.shown) },
            set: { id in
                guard let id else { return }
                works.show(works.all.first { ObjectIdentifier($0) == id })
            })
    }

    @ViewBuilder private var colors: some View {
        ForEach(Projects.colors.indices, id: \.self) { at in
            Button {
                look.choose(at)
            } label: {
                Label(
                    Projects.colors[at].name,
                    systemImage: at == look.color ? "checkmark.circle.fill" : "circle.fill")
            }
            .tint(Color(nsColor: Projects.colors[at].color))
        }
    }

    private func row(_ work: Work) -> some View {
        Label {
            VStack(alignment: .leading, spacing: 1) {
                if renaming == ObjectIdentifier(work) {
                    TextField("Name", text: $title)
                        .focused($typing)
                        .onSubmit {
                            works.rename(work, title)
                            renaming = nil
                        }
                        .onExitCommand { renaming = nil }
                        .onChange(of: typing) { if !typing { renaming = nil } }
                } else {
                    Text(work.title.split(whereSeparator: \.isNewline).first.map(String.init) ?? "")
                        .lineLimit(1)
                }
                state(work)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
        } icon: {
            icon(work)
        }
        .help(work.title)
        .accessibilityElement(children: .combine)
    }

    @ViewBuilder private func icon(_ work: Work) -> some View {
        if work.phase == .working {
            ProgressView().controlSize(.small)
        } else if work.problem != nil {
            Image(systemName: "exclamationmark.triangle.fill").symbolRenderingMode(.multicolor)
        } else {
            Image(systemName: work.seen ? "circle" : "circle.fill")
                .foregroundStyle(work.seen ? Color.secondary : Color.accentColor)
                .imageScale(.small)
        }
    }

    private func state(_ work: Work) -> Text {
        if work.phase == .working { return Text(work.now) }
        if work.problem != nil { return Text("Needs you") }
        let (files, change) = work.changed
        let start = work.stopped ? "Stopped" : files == 0 ? "Answered" : "Ready to check"
        return files == 0
            ? Text(start) : Text("\(start)  +\(change.added) −\(change.removed)").monospacedDigit()
    }

    private func rename(_ work: Work) {
        title = work.title
        renaming = ObjectIdentifier(work)
        typing = true
    }
}

/// The mark of a project on its tab: its colour, and by its shape whether
/// the agent works there or is done.
struct ProjectMark: View {
    let look: ProjectLook
    let works: Works

    var body: some View {
        Image(systemName: symbol)
            .foregroundStyle(look.tint)
            .symbolEffect(.pulse, isActive: works.isWorking)
            .frame(width: 18, height: 18)
            .help(works.isDone ? "Done" : works.isWorking ? "Working" : look.name)
            .accessibilityLabel(works.isDone ? "Done" : works.isWorking ? "Working" : "")
    }

    private var symbol: String {
        works.isDone ? "checkmark.square.fill" : works.isWorking ? "square.dotted" : "square.fill"
    }
}

extension ProjectLook {
    var tint: Color { Color(nsColor: Projects.colors[color].color) }
}
