import SwiftUI
import UniformTypeIdentifiers

struct Welcome: View {
    let setup: ModelSetup
    let open: (URL) -> Void
    @State private var targeted = false
    @State private var invalidDrop = false

    var body: some View {
        VStack(spacing: 14) {
            Image(nsImage: NSWorkspace.shared.icon(for: .folder))
                .resizable().frame(width: 80, height: 80)
                .accessibilityHidden(true)
            Text("Welcome to Dwim")
                .font(.system(size: 28, weight: .semibold))
            Text("Open a folder to ask questions about your code or make a change you can review.")
                .font(.title3).foregroundStyle(.secondary)
                .multilineTextAlignment(.center).frame(maxWidth: 360)
                .fixedSize(horizontal: false, vertical: true)
            Button("Open Project…") {
                NSApp.sendAction(#selector(AppDelegate.openProject(_:)), to: nil, from: nil)
            }
            .controlSize(.large).buttonStyle(.borderedProminent)
            .help("Choose a project folder (⌘O)")
            Text(invalidDrop ? "Choose a single folder, not a file." : "Or drop a folder here")
                .foregroundStyle(invalidDrop ? Color.orange : Color.secondary)
            Divider().frame(maxWidth: 320).padding(.vertical, 4)
            Button {
                NSApp.sendAction(#selector(AppDelegate.showSettings(_:)), to: nil, from: nil)
            } label: {
                HStack(spacing: 6) {
                    if setup.busy { ProgressView().controlSize(.small) }
                    else { Image(systemName: "cpu") }
                    Text(setup.busy ? setup.progress : setup.summary).lineLimit(1).truncationMode(.middle)
                    Image(systemName: "chevron.right").font(.caption)
                }
                .frame(maxWidth: 340)
                .contentShape(Rectangle())
            }
            .buttonStyle(.borderless)
            .help("Model settings (⌘,)")
        }
        .padding(16)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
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
            open(folder)
            return true
        } isTargeted: { targeted = $0 }
    }

}
