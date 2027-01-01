import Client
import Observation
import SwiftUI

/// What tells a project from the others on screen.
@MainActor @Observable
final class ProjectLook {
    let name: String
    /// Its place in `Projects.colors`.
    private(set) var color: Int
    /// Whether its works are listed under it.
    var unfolded = true
    private let folder: URL

    init(_ folder: URL) {
        self.folder = folder
        name = folder.lastPathComponent
        color = Projects.color(of: folder)
    }

    var tint: Color { Color(nsColor: Projects.colors[color].color) }

    func choose(_ color: Int) {
        self.color = color
        Projects.setColor(color, of: folder)
    }
}

/// All the projects that are open, each with its works under it.
struct Sidebar: View {
    @Bindable var projects: OpenProjects
    let newRequest: () -> Void
    let open: () -> Void
    let show: (ProjectPane, Work?) -> Void
    let delete: (Work, ProjectPane) -> Void
    let close: (ProjectPane) -> Void
    /// Told when the projects are in another order.
    let moved: () -> Void
    @State private var renaming: ObjectIdentifier?
    @State private var title = ""
    @FocusState private var typing: Bool

    var body: some View {
        VStack(spacing: 0) {
            actions
            Divider().padding(.horizontal, 12)
            List(selection: chosen) {
                ForEach(projects.all) { pane in
                    project(pane)
                    if pane.look.unfolded {
                        ForEach(pane.works.all) { row($0, in: pane) }
                    }
                }
            }
            .listStyle(.sidebar)
        }
    }

    private var actions: some View {
        VStack(alignment: .leading, spacing: 12) {
            Button(action: open) {
                Label("Open Project…", systemImage: "folder.badge.plus")
            }
            .help("Open Project (⌘O)")
            Button(action: newRequest) {
                Label("New Request", systemImage: "square.and.pencil")
            }
            .help("New Request (⌘N)")
        }
        .buttonStyle(.plain)
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 22)
        .padding(.vertical, 14)
    }

    /// The row that is chosen: that of a work, or of a project.
    private var chosen: Binding<ObjectIdentifier?> {
        Binding(
            get: { projects.shown.map { ObjectIdentifier($0.works.shown) } },
            set: { id in
                for pane in projects.all {
                    if id == ObjectIdentifier(pane.works.next) { return show(pane, nil) }
                    if let work = pane.works.all.first(where: { ObjectIdentifier($0) == id }) {
                        return show(pane, work)
                    }
                }
            })
    }

    private func project(_ pane: ProjectPane) -> some View {
        Label {
            HStack(spacing: 4) {
                Text(pane.look.name)
                    .fontWeight(.semibold)
                    .foregroundStyle(.primary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer(minLength: 0)
                // Its works say it themselves where they are listed.
                if !pane.look.unfolded { state(of: pane.works) }
                if !pane.works.all.isEmpty {
                    Button {
                        withAnimation { pane.look.unfolded.toggle() }
                    } label: {
                        Image(systemName: "chevron.right")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.secondary)
                            .rotationEffect(.degrees(pane.look.unfolded ? 90 : 0))
                            .frame(width: 16, height: 16)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(pane.look.unfolded ? "Hide Requests" : "Show Requests")
                }
            }
        } icon: {
            Image(systemName: "folder.fill").foregroundStyle(pane.look.tint)
        }
        .tag(ObjectIdentifier(pane.works.next))
        .help(pane.folder.path(percentEncoded: false))
        .contextMenu {
            Button("New Request", action: newRequest)
            Divider()
            Menu("Color") { colors(pane.look) }
            Button("Show in Finder") {
                NSWorkspace.shared.activateFileViewerSelecting([pane.folder])
            }
            Divider()
            Button("Move Up") { move(pane, -1) }.disabled(projects.all.first === pane)
            Button("Move Down") { move(pane, 1) }.disabled(projects.all.last === pane)
            Divider()
            Button("Close Project") { close(pane) }
        }
    }

    private func move(_ pane: ProjectPane, _ by: Int) {
        guard let at = projects.all.firstIndex(where: { $0 === pane }) else { return }
        withAnimation { projects.all.swapAt(at, at + by) }
        moved()
    }

    @ViewBuilder private func state(of works: Works) -> some View {
        if works.isWorking {
            ProgressView().controlSize(.mini).accessibilityLabel("Working")
        } else if works.isDone {
            Circle().fill(.tint).frame(width: 8, height: 8).accessibilityLabel("Done")
        }
    }

    private func colors(_ look: ProjectLook) -> some View {
        ForEach(Projects.colors.indices, id: \.self) { at in
            Toggle(
                Projects.colors[at].name,
                isOn: Binding(get: { look.color == at }, set: { _ in look.choose(at) }))
        }
    }

    private func row(_ work: Work, in pane: ProjectPane) -> some View {
        Label {
            if renaming == ObjectIdentifier(work) {
                TextField("Name", text: $title)
                    .focused($typing)
                    .onSubmit {
                        pane.works.rename(work, title)
                        renaming = nil
                    }
                    .onExitCommand { renaming = nil }
                    .onChange(of: typing) { if !typing { renaming = nil } }
            } else {
                Text(work.title.split(whereSeparator: \.isNewline).first.map(String.init) ?? "")
                    .foregroundStyle(.primary)
                    .lineLimit(2)
            }
        } icon: {
            icon(work)
        }
        .tag(ObjectIdentifier(work))
        .help("\(work.title)\n\(state(work))")
        .accessibilityElement(children: .combine)
        .accessibilityValue(state(work))
        .contextMenu {
            Button("Rename") {
                title = work.title
                renaming = ObjectIdentifier(work)
                typing = true
            }
            if work.canDelete {
                Divider()
                Button("Delete Request", role: .destructive) { delete(work, pane) }
            }
        }
    }

    @ViewBuilder private func icon(_ work: Work) -> some View {
        if work.phase.isWorking {
            ProgressView().controlSize(.mini)
        } else if work.problem != nil {
            Image(systemName: "exclamationmark.triangle.fill").symbolRenderingMode(.multicolor)
        } else if !work.seen {
            Image(systemName: "circle.fill").foregroundStyle(.tint).imageScale(.small)
        } else {
            Image(systemName: work.changes.isEmpty ? "text.bubble" : "doc.badge.plus")
                .foregroundStyle(.secondary)
                .symbolRenderingMode(.hierarchical)
        }
    }

    private func state(_ work: Work) -> String {
        if work.phase.isWorking { return work.now }
        if work.problem != nil { return "Needs you" }
        let (files, change) = work.changed
        let start =
            work.phase.wasStopped
            ? "Stopped" : files == 0 ? "Answered" : work.landed ? "Done" : "Not in your project"
        return files == 0 ? start : "\(start)  +\(change.added) −\(change.removed)"
    }
}
