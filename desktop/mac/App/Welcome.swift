import SwiftUI

/// What is written on Welcome and the project it is for. A draft stays
/// here until that project opens.
@MainActor @Observable
final class StartingPoint {
    var text = ""
    /// The projects to choose from, the last used first.
    private(set) var projects: [URL] = []
    /// Only a project the user has chosen can receive a request.
    private(set) var folder: URL?
    var calls = 0
    var written: String { text.trimmingCharacters(in: .whitespacesAndNewlines) }

    /// As many as can be seen at once.
    private static let most = 5

    /// Has `folders` to choose from, each once.
    func offer(_ folders: [URL]) {
        var seen = Set<String>()
        let new = folders.filter { seen.insert(Projects.path($0)).inserted }
        projects = Array(new.prefix(Self.most))
        guard let folder else { return }
        self.folder = nil
        // One that a draft is for stays, wherever it is in the list.
        if !written.isEmpty { pick(folder) }
    }

    func newRequest() {
        folder = nil
        calls += 1
    }

    func pick(_ folder: URL) {
        let path = Projects.path(folder)
        if let known = projects.first(where: { Projects.path($0) == path }) {
            self.folder = known
        } else {
            projects = [folder] + projects.prefix(Self.most - 1)
            self.folder = folder
        }
    }

    /// Goes to the project under the one that is picked, or over it.
    func step(_ by: Int) {
        guard let at = projects.firstIndex(where: { $0 == folder }) else {
            folder = projects.first
            return
        }
        folder = projects[min(max(at + by, 0), projects.count - 1)]
    }

    /// `sent` was asked for. What was written since then stays.
    func clear(_ sent: String) {
        if written == sent { (text, folder) = ("", nil) }
    }
}

/// Where to begin: write what is wanted, or go to a project. The project
/// that is highlighted is the one that either is for.
struct Welcome: View {
    let setup: ModelSetup
    @Bindable var start: StartingPoint
    let open: (URL) -> Void
    let send: (URL, String) -> Void
    @State private var targeted = false
    @State private var invalidDrop = false

    var body: some View {
        GeometryReader { bounds in
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    Spacer(minLength: 0).frame(maxHeight: StartPage.top)
                    StartHeading(
                        title: "What do you want to work on?",
                        detail: "Changes go into your project once they’re done.")
                    composer.padding(.bottom, 20)
                    projects
                    if invalidDrop {
                        Label("Drop a single folder, not a file.", systemImage: "exclamationmark.triangle")
                            .symbolRenderingMode(.multicolor)
                            .padding(StartPage.inset)
                    }
                    Spacer(minLength: 0)
                }
                .frame(maxWidth: StartPage.width)
                .padding(WritingSurface.pageInsets)
                .frame(maxWidth: .infinity, minHeight: bounds.size.height)
            }
            .scrollBounceBehavior(.basedOnSize)
        }
        .overlay {
            if targeted {
                RoundedRectangle(cornerRadius: 18).strokeBorder(.tint, lineWidth: 3).padding(10)
            }
        }
        .contentShape(Rectangle())
        .dropDestination(for: URL.self) { urls, _ in
            guard urls.count == 1, let folder = urls.first, folder.isFileURL,
                (try? folder.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
            else {
                invalidDrop = true
                return false
            }
            choose(folder)
            return true
        } isTargeted: {
            targeted = $0
        }
    }

    // MARK: Writing

    private var composer: some View {
        VStack(alignment: .leading, spacing: 12) {
            WritingField(
                prompt: "Describe a change or an idea, or paste an error", text: $start.text,
                calls: start.calls, send: advance, step: start.step
            )
            .onAppear { start.calls += 1 }
            HStack(spacing: 12) {
                model
                Spacer(minLength: 0)
                Button(action: advance) {
                    Text(actionTitle).lineLimit(1).truncationMode(.middle)
                }
                .buttonStyle(ThemedButton(main: true))
                .frame(maxWidth: 300, alignment: .trailing)
                .layoutPriority(1)
                .disabled(!start.written.isEmpty && setup.busy)
            }
        }
        .modifier(WritingSurface())
        .onTapGesture { start.calls += 1 }
    }

    private var model: some View {
        Button(action: NSApp.showSettings) {
            HStack(spacing: 6) {
                if setup.busy {
                    ProgressView().controlSize(.mini)
                } else {
                    Image(systemName: "cpu")
                }
                Text(setup.busy ? setup.progress : setup.summary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
            .font(.callout)
            .foregroundStyle(.secondary)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help("Model settings (⌘,)")
    }

    /// What Return does now.
    private var actionTitle: String {
        guard let name = start.folder?.lastPathComponent else {
            return start.written.isEmpty ? "Open a Folder…" : "Choose a Folder…"
        }
        if start.written.isEmpty { return "Open \(name)" }
        return setup.isReady ? "Start in \(name)" : "Set Up a Model…"
    }

    private func advance() {
        guard let folder = start.folder else { return chooseFolder() }
        if start.written.isEmpty { return open(folder) }
        guard !setup.busy else { return }
        guard setup.isReady else { return NSApp.showSettings() }
        send(folder, start.written)
    }

    // MARK: Projects

    private var projects: some View {
        VStack(spacing: 2) {
            ForEach(start.projects, id: \.self) { folder in
                StartRow(
                    icon: "folder.fill",
                    tint: Color(nsColor: Projects.colors[Projects.color(of: folder)].color),
                    title: folder.lastPathComponent, detail: Self.place(of: folder),
                    chosen: folder == start.folder
                ) { choose(folder) }
                .help(folder.path(percentEncoded: false))
            }
            StartRow(
                icon: "folder.badge.plus",
                title: start.projects.isEmpty ? "Open a Folder…" : "Another Folder…",
                detail: "or drop one anywhere here",
                hint: start.folder == nil ? "↩" : "⌘O",
                action: chooseFolder)
        }
    }

    /// The folder a project is in, from the user's own.
    private static func place(of folder: URL) -> String {
        (folder.deletingLastPathComponent().path(percentEncoded: false) as NSString)
            .abbreviatingWithTildeInPath
    }

    /// Goes to a project, or has what is written be for it.
    private func choose(_ folder: URL) {
        invalidDrop = false
        if start.written.isEmpty { return open(folder) }
        start.pick(folder)
        start.calls += 1
    }

    private func chooseFolder() {
        if let folder = Projects.choose() { choose(folder) }
    }
}
