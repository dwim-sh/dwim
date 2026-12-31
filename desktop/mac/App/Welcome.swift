import SwiftUI
import UniformTypeIdentifiers

/// A draft stays here until a project opens successfully.
@MainActor @Observable
final class StartingPoint {
    var idea = false
    var text = ""
    var folder: URL?
}

struct Welcome: View {
    let setup: ModelSetup
    @Bindable var start: StartingPoint
    let open: (URL) -> Void
    let send: (URL, String) -> Void
    @State private var targeted = false
    @State private var invalidDrop = false
    @FocusState private var writing: Bool

    var body: some View {
        GeometryReader { bounds in
            ScrollView {
                VStack(spacing: 18) {
                    Picker("Start with", selection: $start.idea) {
                        Text("Project").tag(false)
                        Text("Idea or error").tag(true)
                    }
                    .labelsHidden().pickerStyle(.segmented).fixedSize()
                    .onChange(of: start.idea) { invalidDrop = false }
                    if start.idea { canvas } else { project }
                    if invalidDrop {
                        Text("Choose a single folder, not a file.").foregroundStyle(.orange)
                    }
                    Divider().frame(maxWidth: 320)
                    Button(action: settings) {
                        HStack(spacing: 6) {
                            if setup.busy { ProgressView().controlSize(.small) }
                            else { Image(systemName: "cpu") }
                            Text(setup.busy ? setup.progress : setup.summary)
                                .lineLimit(1).truncationMode(.middle)
                            Image(systemName: "chevron.right").font(.caption)
                        }
                        .frame(maxWidth: 380)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.borderless)
                    .help("Model settings (⌘,)")
                }
                .frame(maxWidth: 560)
                .padding(24)
                .frame(maxWidth: .infinity, minHeight: bounds.size.height)
                .contentShape(Rectangle())
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
        .overlay {
            if targeted {
                RoundedRectangle(cornerRadius: 18).strokeBorder(.tint, lineWidth: 3).padding(10)
            }
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard urls.count == 1, let folder = urls.first, folder.isFileURL,
                (try? folder.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
            else {
                invalidDrop = true
                return false
            }
            invalidDrop = false
            if start.idea { start.folder = folder } else { open(folder) }
            return true
        } isTargeted: { targeted = $0 }
    }

    private var project: some View {
        VStack(spacing: 14) {
            Image(nsImage: NSWorkspace.shared.icon(for: .folder))
                .resizable().frame(width: 72, height: 72)
                .accessibilityHidden(true)
            Text("Open your project").font(.system(size: 28, weight: .semibold))
            Text("Drop a folder here to explore the code, run it or ask for a change.")
                .font(.title3).foregroundStyle(.secondary)
                .multilineTextAlignment(.center).frame(maxWidth: 360)
                .fixedSize(horizontal: false, vertical: true)
            Button("Open Project…") {
                NSApp.sendAction(#selector(AppDelegate.openProject(_:)), to: nil, from: nil)
            }
            .controlSize(.large).buttonStyle(.borderedProminent)
            .help("Choose a project folder (⌘O)")
        }
    }

    private var canvas: some View {
        VStack(spacing: 16) {
            Text("What are we making?").font(.system(size: 28, weight: .semibold))
            VStack(alignment: .leading, spacing: 12) {
                TextField("Describe an idea or paste an error…", text: $start.text, axis: .vertical)
                    .font(.system(size: 17)).textFieldStyle(.plain)
                    .lineLimit(3...7).focused($writing)
                    .onAppear { writing = true }
                    .onSubmit(advance)
                    .onKeyPress(keys: [.return], phases: .down) { key in
                        guard key.modifiers.contains(.shift) else { return .ignored }
                        NSApp.sendAction(#selector(NSResponder.insertNewlineIgnoringFieldEditor(_:)),
                                         to: nil, from: nil)
                        return .handled
                    }
                HStack {
                    Button {
                        chooseFolder()
                    } label: {
                        Label(start.folder?.lastPathComponent ?? "Add folder…", systemImage: "folder")
                            .lineLimit(1).truncationMode(.middle)
                    }
                    .help(start.folder?.path(percentEncoded: false) ?? "Choose an existing folder or create one")
                    Spacer()
                    Button(actionTitle, action: advance)
                        .buttonStyle(.borderedProminent)
                        .disabled(text.isEmpty || setup.busy)
                }
            }
            .padding(16)
            .background(.background, in: .rect(cornerRadius: 16))
            .overlay(RoundedRectangle(cornerRadius: 16).strokeBorder(.primary.opacity(0.12)))
            .shadow(color: .black.opacity(0.07), radius: 9, y: 3)
            Text(start.folder == nil
                ? "Drop a folder here or choose where to start. You can create a new folder."
                : "Dwim works in a copy. You decide which changes to keep.")
                .foregroundStyle(.secondary).multilineTextAlignment(.center)
        }
    }

    private var text: String { start.text.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var actionTitle: String {
        if start.folder == nil { return "Continue…" }
        return setup.status?.first == false ? "Start" : "Set Up a Model…"
    }

    private func advance() {
        guard !text.isEmpty, !setup.busy else { return }
        guard let folder = start.folder else { return chooseFolder() }
        guard setup.status?.first == false else { return settings() }
        send(folder, text)
    }

    private func chooseFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.message = "Choose the project to work in, or create a new folder."
        panel.prompt = "Choose Folder"
        panel.directoryURL = start.folder
        if panel.runModal() == .OK { start.folder = panel.url; invalidDrop = false }
        writing = true
    }

    private func settings() {
        NSApp.sendAction(#selector(AppDelegate.showSettings(_:)), to: nil, from: nil)
    }
}
