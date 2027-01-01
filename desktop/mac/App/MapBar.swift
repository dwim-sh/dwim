import Map
import SwiftUI
import Theme

/// Paths stay within reach even when the code covers the map.
struct MapBar: View {
    @Environment(\.theme) private var theme
    @State private var finding = false
    private weak var map: MapView?
    private let back: Bool
    private let forward: Bool
    private let path: String?
    private let uses: [String]
    private let usedBy: [String]

    init(_ map: MapView) {
        self.map = map
        back = map.canGoBack
        forward = map.canGoForward
        let id = map.id(of: map.selected)
        path = id
        uses = id.flatMap { map.links?.uses($0) } ?? []
        usedBy = id.flatMap { map.links?.usedBy($0) } ?? []
    }

    var body: some View {
        HStack(spacing: 10) {
            Button("Back", systemImage: "chevron.left") { map?.goBack() }
                .disabled(!back).help("Back (⌥⌘←)")
            Button("Forward", systemImage: "chevron.right") { map?.goForward() }
                .disabled(!forward).help("Forward (⌥⌘→)")
            Button("Show All", systemImage: "viewfinder") { map?.showAll(nil) }
                .help("Show All (⌘0)")
            Divider().frame(height: 16)
            Button {
                finding = true
            } label: {
                HStack {
                    Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                    Text(path.map(name) ?? "Find a file or folder")
                        .lineLimit(1).truncationMode(.middle)
                    Spacer(minLength: 0)
                }
                .contentShape(Rectangle())
            }
            .help(path.map(name) ?? "Find a file or folder (⌘P)")
            .keyboardShortcut("p")
            .popover(isPresented: $finding) {
                MapSearch(paths: map?.project?.parts.flatMap { [$0.id] + $0.files.map(\.id) } ?? []) {
                    finding = false
                    map?.go(to: $0)
                }
            }
            if path != nil {
                connections("Uses", "arrow.up.right", theme.tint(.uses), uses)
                connections("Used by", "arrow.down.left", theme.tint(.usedBy), usedBy)
            }
        }
        .buttonStyle(.borderless)
        .labelStyle(.iconOnly)
        .padding(.horizontal, 16)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(theme.tint(.background))
        .overlay(alignment: .bottom) { Divider() }
    }

    private func connections(_ title: String, _ icon: String, _ color: Color, _ ids: [String]) -> some View {
        Menu {
            ForEach(ids, id: \.self) { id in
                Button(name(id)) { map?.go(to: id) }
            }
        } label: {
            HStack(spacing: 4) {
                Image(systemName: icon).foregroundStyle(color)
                Text("\(title) \(ids.count)").monospacedDigit()
            }
        }
        .menuStyle(.borderlessButton)
        .tint(color)
        .fixedSize()
        .disabled(ids.isEmpty)
    }

    private func name(_ id: String) -> String { id.isEmpty ? "Top level" : id }
}

private struct MapSearch: View {
    let paths: [String]
    let choose: (String) -> Void
    @State private var query = ""
    @FocusState private var typing: Bool

    var body: some View {
        let matches = paths.filter { query.isEmpty || $0.localizedCaseInsensitiveContains(query) }
        VStack(spacing: 8) {
            TextField("Find a file or folder", text: $query)
                .textFieldStyle(.roundedBorder)
                .focused($typing)
                .onSubmit { if let first = matches.first { choose(first) } }
            List(matches, id: \.self) { path in
                Button {
                    choose(path)
                } label: {
                    Text(path.isEmpty ? "Top level" : path)
                        .lineLimit(1).truncationMode(.middle)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(path)
            }
            .listStyle(.plain)
            .overlay { if matches.isEmpty { Text("No matches").foregroundStyle(.secondary) } }
        }
        .padding(12)
        .frame(width: 410, height: 300)
        .onAppear { typing = true }
    }
}
